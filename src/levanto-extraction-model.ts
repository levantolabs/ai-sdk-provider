import {
  InvalidArgumentError,
  InvalidResponseDataError,
  UnsupportedFunctionalityError,
  type Experimental_ExtractionModelV4 as ExtractionModelV4,
  type Experimental_ExtractionModelV4Answer as ExtractionModelV4Answer,
  type Experimental_ExtractionModelV4Field as ExtractionModelV4Field,
  type Experimental_ExtractionModelV4Source as ExtractionModelV4Source,
  type JSONObject,
  type JSONValue,
  type SharedV4Warning,
} from '@ai-sdk/provider';
import {
  combineHeaders,
  createJsonResponseHandler,
  postJsonToApi,
  resolve,
  withUserAgentSuffix,
  zodSchema,
} from '@ai-sdk/provider-utils';
import { USER_AGENT } from './version';
import { extractionsResponseSchema, levantoFailedResponseHandler } from './levanto-api';
import type { LevantoModelConfig } from './levanto-decision-model';

export type LevantoExtractionModelId = 'sage-latest' | 'levanto-sage-2' | (string & {});

type ExtractOptions = Parameters<ExtractionModelV4['doExtract']>[0];
type ExtractResultV4 = Awaited<ReturnType<ExtractionModelV4['doExtract']>>;

/** Separator between state parts in the text Sage reads. */
export const PART_SEPARATOR = '\n\n';
const MAX_FIELDS = 256;

/** The keys each field type sends; anything else is dropped with a warning. */
const FIELD_KEYS: Record<string, readonly string[]> = {
  text: [],
  date: [],
  time: [],
  datetime: [],
  number: ['unit', 'integer', 'decimals'],
  duration: ['unit', 'integer', 'decimals'],
  list: ['items', 'integer', 'decimals'],
};

export class LevantoExtractionModel implements ExtractionModelV4 {
  readonly specificationVersion = 'v4';
  readonly supportedFieldTypes = ['text', 'number', 'date', 'time', 'datetime', 'duration', 'list'] as const;

  constructor(
    readonly modelId: LevantoExtractionModelId,
    private readonly config: LevantoModelConfig,
  ) {}

  get provider() {
    return this.config.provider;
  }

  async doExtract({
    state,
    fields,
    referenceDate,
    maxOutputTokens,
    reasoning,
    headers,
    abortSignal,
    providerOptions,
  }: ExtractOptions): Promise<ExtractResultV4> {
    const ids = Object.keys(fields);
    if (ids.length > MAX_FIELDS) {
      throw new InvalidArgumentError({ argument: 'fields', message: `Levanto extracts up to ${MAX_FIELDS} fields per call.` });
    }

    const warnings: SharedV4Warning[] = [];
    if (maxOutputTokens != null) warnings.push({ type: 'unsupported', feature: 'maxOutputTokens' });
    if (reasoning != null && reasoning !== 'provider-default') warnings.push({ type: 'unsupported', feature: 'reasoning' });
    for (const key of Object.keys(providerOptions?.levanto ?? {})) {
      warnings.push({ type: 'unsupported', feature: `providerOptions.levanto.${key}` });
    }

    const { content, parts } = joinState(state);
    const body: JSONObject = {
      model: this.modelId,
      state: content,
      fields: Object.fromEntries(ids.map(id => [id, toFieldSpec(id, fields[id], warnings)])),
    };
    if (referenceDate != null) body.reference_date = referenceDate;

    const { value: response, rawValue, responseHeaders } = await postJsonToApi({
      url: `${this.config.baseURL}/api/alpha/extractions`,
      headers: withUserAgentSuffix(combineHeaders(await resolve(this.config.headers), headers), USER_AGENT),
      body,
      failedResponseHandler: levantoFailedResponseHandler,
      successfulResponseHandler: createJsonResponseHandler(zodSchema(extractionsResponseSchema)),
      abortSignal,
      fetch: this.config.fetch,
    });

    const answers: Record<string, ExtractionModelV4Answer> = {};
    const currency: JSONObject = {};
    for (const id of ids) {
      const raw = response.answers[id];
      if (raw === undefined) {
        throw new InvalidResponseDataError({ data: rawValue, message: `Levanto returned no answer for field "${id}".` });
      }
      answers[id] = toAnswer(fields[id], raw as RawAnswer, parts);
      if ('currency' in raw && typeof raw.currency === 'string') currency[id] = raw.currency;
    }

    const levanto: JSONObject = {};
    if (Object.keys(currency).length > 0) levanto.currency = currency;

    return {
      answers,
      usage: {
        inputTokens: response.usage?.input_tokens ?? undefined,
        outputTokens: response.usage?.output_tokens ?? undefined,
      },
      warnings,
      providerMetadata: Object.keys(levanto).length > 0 ? { levanto } : undefined,
      response: {
        modelId: response.model ?? this.modelId,
        headers: responseHeaders,
        body: rawValue,
      },
    };
  }
}

// --- request -------------------------------------------------------------

type PartSpan = { index: number; text: string; start: number; length: number; isText: boolean };

/** Joins the state into the one text Sage reads, remembering where each part starts (in code points). */
export function joinState(state: ExtractOptions['state']): { content: string; parts: PartSpan[] } {
  const parts: PartSpan[] = [];
  let content = '';
  let offset = 0;
  state.forEach((part, index) => {
    if (part.type === 'file') {
      throw new UnsupportedFunctionalityError({ functionality: 'Levanto extraction from files or images (send text)' });
    }
    const text = part.type === 'text' ? part.text : typeof part.value === 'string' ? part.value : JSON.stringify(part.value);
    if (parts.length > 0) {
      content += PART_SEPARATOR;
      offset += codePointLength(PART_SEPARATOR);
    }
    const length = codePointLength(text);
    parts.push({ index, text, start: offset, length, isText: part.type === 'text' });
    content += text;
    offset += length;
  });
  return { content, parts };
}

/** The AI SDK field as Levanto's field spec: the same shape, with only the keys Levanto reads. */
export function toFieldSpec(id: string, field: ExtractionModelV4Field, warnings: SharedV4Warning[]): JSONObject {
  const keys = FIELD_KEYS[field.type];
  if (keys === undefined) {
    throw new UnsupportedFunctionalityError({ functionality: `Levanto extraction field type: ${field.type}` });
  }
  const spec: JSONObject = { type: field.type };
  const { instructions } = field;
  if (instructions != null) spec.instructions = typeof instructions === 'string' ? instructions : JSON.stringify(instructions);
  const source = field as unknown as Record<string, JSONValue | undefined>;
  for (const key of keys) if (source[key] !== undefined) spec[key] = source[key] as JSONValue;
  // The AI SDK returns durations as a number of seconds when no unit is given.
  if (field.type === 'duration' && spec.unit === undefined) spec.unit = 'seconds';
  for (const key of Object.keys(source)) {
    if (key !== 'type' && key !== 'instructions' && !keys.includes(key) && source[key] !== undefined) {
      warnings.push({ type: 'unsupported', feature: `fields.${id}.${key}` });
    }
  }
  return spec;
}

// --- response ------------------------------------------------------------

type Span = readonly (number | null)[] | null | undefined;
type RawAnswer = {
  type: string;
  value?: unknown;
  guess?: unknown;
  p_null?: number | null;
  confidence?: number | null;
  span?: Span;
  spans?: Span[] | null;
  confidences?: (number | null)[] | null;
};

function toAnswer(field: ExtractionModelV4Field, raw: RawAnswer, parts: PartSpan[]): ExtractionModelV4Answer {
  if (raw.type === 'refusal') return { type: 'refusal' };

  if (field.type === 'list') {
    const item = (field.items === 'number' ? { type: 'number', integer: field.integer, decimals: field.decimals } : { type: field.items }) as ExtractionModelV4Field;
    const values: (string | number)[] = [];
    const items: { confidence?: number; source?: ExtractionModelV4Source }[] = [];
    (Array.isArray(raw.value) ? raw.value : []).forEach((value, i) => {
      if (!isValue(item, value)) return;
      values.push(value as string | number);
      items.push({ confidence: probability(raw.confidences?.[i]), source: sourceOf(raw.spans?.[i], parts) });
    });
    return values.length > 0
      ? { type: 'list', value: values as string[] | number[], items }
      : { type: 'list', value: null };
  }

  const value = isValue(field, raw.value) ? raw.value : null;
  const guess = isValue(field, raw.guess) ? raw.guess : (value ?? undefined);
  return {
    type: field.type,
    value,
    guess,
    pNull: probability(raw.p_null),
    confidence: value === null ? undefined : probability(raw.confidence),
    source: guess === undefined ? undefined : sourceOf(raw.span, parts),
  } as ExtractionModelV4Answer;
}

/** Whether `value` is a valid answer value for `field`, as the AI SDK checks it. */
function isValue(field: ExtractionModelV4Field, value: unknown): boolean {
  switch (field.type) {
    case 'text':
      return typeof value === 'string';
    case 'number':
    case 'duration':
      return (
        typeof value === 'number' &&
        Number.isFinite(value) &&
        (!field.integer || Number.isInteger(value)) &&
        (field.decimals === undefined || Number(value.toFixed(field.decimals)) === value) &&
        (field.type === 'number' || value >= 0)
      );
    case 'date':
      return isDate(value);
    case 'time':
      return typeof value === 'string' && /^([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?$/.test(value);
    case 'datetime':
      return (
        typeof value === 'string' &&
        /^\d{4}-\d{2}-\d{2}T([01]\d|2[0-3]):[0-5]\d(:[0-5]\d(\.\d{1,9})?)?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)?$/.test(value) &&
        isDate(value.slice(0, 10))
      );
    default:
      return false;
  }
}

function isDate(value: unknown): boolean {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const date = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(date.getTime()) && date.toISOString().slice(0, 10) === value;
}

function probability(value: number | null | undefined): number | undefined {
  return typeof value === 'number' && value >= 0 && value <= 1 ? value : undefined;
}

/** A `[start, end)` code-point span into the joined state, as a UTF-16 range inside one text part. */
export function sourceOf(span: Span, parts: PartSpan[]): ExtractionModelV4Source | undefined {
  const start = span?.[0];
  const end = span?.[1];
  if (start == null || end == null || end <= start) return undefined;
  const part = parts.find(p => start >= p.start && end <= p.start + p.length);
  if (!part || !part.isText) return undefined;
  return {
    type: 'text',
    part: part.index,
    start: utf16Offset(part.text, start - part.start),
    end: utf16Offset(part.text, end - part.start),
  };
}

// --- helpers -------------------------------------------------------------

export function codePointLength(text: string): number {
  let n = 0;
  for (const _ of text) n++;
  return n;
}

/** UTF-16 offset of the code point at `codePoints` in `text`. */
export function utf16Offset(text: string, codePoints: number): number {
  let units = 0;
  let seen = 0;
  for (const ch of text) {
    if (seen === codePoints) break;
    units += ch.length;
    seen++;
  }
  return units;
}
