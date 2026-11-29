import {
  InvalidArgumentError,
  InvalidResponseDataError,
  UnsupportedFunctionalityError,
  type Experimental_DecisionModelV4 as DecisionModelV4,
  type Experimental_DecisionModelV4Answer as DecisionModelV4Answer,
  type JSONObject,
  type JSONValue,
  type SharedV4Warning,
} from '@ai-sdk/provider';
import {
  combineHeaders,
  convertUint8ArrayToBase64,
  createJsonResponseHandler,
  detectMediaType,
  isFullMediaType,
  lazySchema,
  parseProviderOptions,
  postJsonToApi,
  resolve,
  withUserAgentSuffix,
  zodSchema,
  type FetchFunction,
  type InferSchema,
} from '@ai-sdk/provider-utils';
import { USER_AGENT } from './version';
import * as z from 'zod/v4';
import {
  decisionsResponseSchema,
  levantoFailedResponseHandler,
  systemOneResponseSchema,
  type DecisionsResponse,
} from './levanto-api';

export type LevantoDecisionModelId = 'sage-latest' | 'levanto-sage-2' | (string & {});

export const levantoDecisionOptions = lazySchema(() =>
  zodSchema(
    z.object({
      /** `off` (default), `auto` or `on`. Overrides the call's `reasoning`. */
      reasoning: z.enum(['off', 'auto', 'on']).optional(),
      /** Search the web before answering: one config, or `{ questionId: config }`. */
      grounding: z.record(z.string(), z.unknown()).optional(),
      /** Answer several boolean questions as one tag set: `{ name: { questions, instructions } }`. */
      tags: z.record(z.string(), z.unknown()).optional(),
      /** Sort a list from the state: `{ name: { items, instructions } }`. */
      sort: z.record(z.string(), z.unknown()).optional(),
    }),
  ),
);

export type LevantoDecisionOptions = InferSchema<typeof levantoDecisionOptions>;

export type LevantoModelConfig = {
  provider: string;
  baseURL: string;
  headers: () => Promise<Record<string, string | undefined>> | Record<string, string | undefined>;
  fetch?: FetchFunction;
};

const MAX_QUESTIONS = 64;
/** With an image, calls go to `POST /v1/decisions`, which has tighter limits. */
const IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/webp'];
const IMAGE_MAX_CHOICES = 20;
const IMAGE_MAX_LEVELS = 10;

type DecideOptions = Parameters<DecisionModelV4['doDecide']>[0];
type DecideResult = Awaited<ReturnType<DecisionModelV4['doDecide']>>;

export class LevantoDecisionModel implements DecisionModelV4 {
  readonly specificationVersion = 'v4';
  readonly supportedQuestionTypes = ['boolean', 'choice', 'score'] as const;

  constructor(
    readonly modelId: LevantoDecisionModelId,
    private readonly config: LevantoModelConfig,
  ) {}

  get provider() {
    return this.config.provider;
  }

  async doDecide({
    state,
    questions,
    maxOutputTokens,
    reasoning,
    headers,
    abortSignal,
    providerOptions,
  }: DecideOptions): Promise<DecideResult> {
    const ids = Object.keys(questions);
    if (ids.length > MAX_QUESTIONS) {
      throw new InvalidArgumentError({
        argument: 'questions',
        message: `Levanto takes up to ${MAX_QUESTIONS} questions per call.`,
      });
    }

    const warnings: SharedV4Warning[] = [];
    if (maxOutputTokens != null) warnings.push({ type: 'unsupported', feature: 'maxOutputTokens' });

    const levantoOptions =
      (await parseProviderOptions({ provider: 'levanto', providerOptions, schema: levantoDecisionOptions })) ?? {};
    const options: Record<string, JSONValue> = {};
    const reasoningMode = levantoOptions.reasoning ?? mapReasoning(reasoning);
    if (reasoningMode) options.reasoning = reasoningMode;
    for (const key of ['grounding', 'tags', 'sort'] as const) {
      if (levantoOptions[key] !== undefined) options[key] = levantoOptions[key] as JSONValue;
    }

    if (state.some(part => part.type === 'file')) {
      return this.decideWithImage({ state, questions, ids, options, warnings, headers, abortSignal });
    }

    const body: Record<string, unknown> = {
      model: this.modelId,
      state: toSystemOneState(state),
      questions: Object.fromEntries(ids.map(id => [id, toSystemOneQuestion(id, questions[id])])),
    };
    if (Object.keys(options).length > 0) body.provider = { options: { levanto: options } };

    const { value: response, rawValue, responseHeaders } = await postJsonToApi({
      url: `${this.config.baseURL}/v1/systemone`,
      headers: withUserAgentSuffix(combineHeaders(await resolve(this.config.headers), headers), USER_AGENT),
      body,
      failedResponseHandler: levantoFailedResponseHandler,
      successfulResponseHandler: createJsonResponseHandler(zodSchema(systemOneResponseSchema)),
      abortSignal,
      fetch: this.config.fetch,
    });

    const answers: Record<string, DecisionModelV4Answer> = {};
    const confidence: JSONObject = {};
    for (const id of ids) {
      const raw = response.answers[id];
      if (raw === undefined) {
        throw new InvalidResponseDataError({ data: rawValue, message: `Levanto returned no answer for question "${id}".` });
      }
      answers[id] = toAnswer(id, questions[id].type, raw, rawValue);
      if (typeof raw.confidence === 'number') confidence[id] = raw.confidence;
    }

    const extra: JSONObject = {};
    for (const [id, raw] of Object.entries(response.answers)) {
      if (!(id in questions)) extra[id] = raw as JSONValue;
    }

    const levanto: JSONObject = { confidence };
    if (Object.keys(extra).length > 0) levanto.answers = extra;
    if (response.annotations && response.annotations.length > 0) levanto.annotations = response.annotations as JSONValue;

    return {
      answers,
      usage: {
        inputTokens: response.usage?.input_tokens ?? undefined,
        outputTokens: response.usage?.output_tokens ?? undefined,
      },
      warnings,
      providerMetadata: { levanto },
      response: {
        modelId: response.model ?? this.modelId,
        headers: responseHeaders,
        body: rawValue,
      },
    };
  }

  /** A state with an image goes to `POST /v1/decisions` (OpenAI's Decisions shape). */
  private async decideWithImage({
    state,
    questions,
    ids,
    options,
    warnings,
    headers,
    abortSignal,
  }: {
    state: DecideOptions['state'];
    questions: DecideOptions['questions'];
    ids: string[];
    options: Record<string, JSONValue>;
    warnings: SharedV4Warning[];
    headers: DecideOptions['headers'];
    abortSignal: DecideOptions['abortSignal'];
  }): Promise<DecideResult> {
    const unsupported = (['grounding', 'tags', 'sort'] as const).filter(key => options[key] !== undefined);
    if (unsupported.length > 0) {
      throw new UnsupportedFunctionalityError({
        functionality: `Levanto ${unsupported.join(', ')} with an image through the AI SDK (use POST /decide)`,
      });
    }
    if (options.reasoning !== undefined && options.reasoning !== 'off') {
      warnings.push({ type: 'unsupported', feature: 'reasoning', details: 'Not available on calls with an image.' });
    }

    const { value: response, rawValue, responseHeaders } = await postJsonToApi({
      url: `${this.config.baseURL}/v1/decisions`,
      headers: withUserAgentSuffix(combineHeaders(await resolve(this.config.headers), headers), USER_AGENT),
      body: {
        model: this.modelId,
        input: [{ role: 'user', content: toDecisionsContent(state) }],
        questions: ids.map(id => toDecisionsQuestion(id, questions[id])),
      },
      failedResponseHandler: levantoFailedResponseHandler,
      successfulResponseHandler: createJsonResponseHandler(zodSchema(decisionsResponseSchema)),
      abortSignal,
      fetch: this.config.fetch,
    });

    const byName = new Map(response.answers.map(answer => [answer.name, answer]));
    const answers: Record<string, DecisionModelV4Answer> = {};
    const confidence: JSONObject = {};
    for (const id of ids) {
      const raw = byName.get(id);
      if (raw === undefined) {
        throw new InvalidResponseDataError({ data: rawValue, message: `Levanto returned no answer for question "${id}".` });
      }
      answers[id] = fromDecisionsAnswer(id, questions[id].type, raw, rawValue);
      if (typeof raw.confidence === 'number') confidence[id] = raw.confidence;
    }

    return {
      answers,
      usage: {
        inputTokens: response.usage?.input_tokens ?? undefined,
        outputTokens: response.usage?.output_tokens ?? undefined,
      },
      warnings,
      providerMetadata: { levanto: { confidence } },
      response: {
        modelId: response.model ?? this.modelId,
        headers: responseHeaders,
        body: rawValue,
      },
    };
  }
}

function toText(input: JSONValue): string {
  return typeof input === 'string' ? input : JSON.stringify(input);
}

/** The state as one user message: text, JSON and a single image as a `data:` URI. */
export function toDecisionsContent(state: DecideOptions['state']): JSONObject[] {
  let images = 0;
  return state.map(part => {
    if (part.type === 'text') return { type: 'input_text', text: part.text };
    if (part.type === 'json') {
      const v = part.value;
      const objects = Array.isArray(v) ? v.length > 0 && v.every(isObject) : isObject(v);
      return objects ? { type: 'input_json', data: v as JSONObject } : { type: 'input_text', text: JSON.stringify(v) };
    }
    if (++images > 1) {
      throw new InvalidArgumentError({ argument: 'state', message: 'Levanto decisions take one image per call.' });
    }
    if (part.data.type !== 'data') {
      throw new UnsupportedFunctionalityError({ functionality: `Levanto decision file input: ${part.mediaType} (${part.data.type})` });
    }
    const data = part.data.data;
    const mediaType = isFullMediaType(part.mediaType) ? part.mediaType : detectMediaType({ data, topLevelType: 'image' });
    if (!IMAGE_TYPES.includes(mediaType ?? '')) {
      throw new UnsupportedFunctionalityError({
        functionality: `Levanto decision file type ${part.mediaType} (send a PNG, JPEG or WebP image)`,
      });
    }
    const base64 = typeof data === 'string' ? data : convertUint8ArrayToBase64(data);
    return { type: 'input_image', image_url: `data:${mediaType};base64,${base64}` };
  });
}

function isObject(value: unknown): boolean {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function toDecisionsQuestion(id: string, question: DecideOptions['questions'][string]): JSONObject {
  const instructions = question.instructions == null ? '' : toText(question.instructions as JSONValue);
  switch (question.type) {
    case 'boolean': {
      const text = [
        instructions || undefined,
        question.criteria?.true == null ? undefined : `True when: ${toText(question.criteria.true as JSONValue)}`,
        question.criteria?.false == null ? undefined : `False when: ${toText(question.criteria.false as JSONValue)}`,
      ].filter(t => t !== undefined);
      return { type: 'predicate', name: id, instructions: text.join('\n') };
    }
    case 'choice': {
      const entries = Object.entries(question.criteria);
      if (entries.length < 2 || entries.length > IMAGE_MAX_CHOICES) {
        throw new InvalidArgumentError({
          argument: `questions.${id}.criteria`,
          message: `Levanto choice questions with an image take 2 to ${IMAGE_MAX_CHOICES} options.`,
        });
      }
      return {
        type: 'choice',
        name: id,
        instructions,
        choices: entries.map(([value, description]) =>
          description == null ? { value } : { value, description: toText(description as JSONValue) },
        ),
      };
    }
    case 'score': {
      const levels = question.criteria;
      if (levels.length < 2 || levels.length > IMAGE_MAX_LEVELS || levels.some(level => level == null)) {
        throw new InvalidArgumentError({
          argument: `questions.${id}.criteria`,
          message: `Levanto score questions with an image take 2 to ${IMAGE_MAX_LEVELS} levels, none of them null.`,
        });
      }
      return {
        type: 'score',
        name: id,
        instructions,
        levels: levels.map((description, index) => ({ label: String(index), description: toText(description as JSONValue) })),
      };
    }
    default:
      throw new UnsupportedFunctionalityError({ functionality: `Levanto decision question type: ${question.type}` });
  }
}

function fromDecisionsAnswer(
  id: string,
  type: 'boolean' | 'choice' | 'score' | 'box',
  raw: DecisionsResponse['answers'][number],
  body: unknown,
): DecisionModelV4Answer {
  const bad = () =>
    new InvalidResponseDataError({ data: body, message: `Levanto returned an unexpected answer for question "${id}".` });
  if (raw.type === 'refusal') return { type: 'refusal' };
  const probabilities = raw.probabilities
    ? Object.fromEntries(raw.probabilities.map(p => [String(p.value), p.probability]))
    : undefined;
  switch (type) {
    case 'boolean':
      if (raw.type !== 'predicate' || typeof raw.probability !== 'number') throw bad();
      return { type: 'boolean', probability: raw.probability };
    case 'choice':
      if (raw.type !== 'choice' || raw.choice == null) throw bad();
      return { type: 'choice', choice: String(raw.choice), probabilities };
    case 'score':
      if (raw.type !== 'score' || typeof raw.score !== 'number') throw bad();
      return { type: 'score', score: raw.score, probabilities };
    default:
      throw bad();
  }
}

/** The AI SDK's reasoning effort, as Levanto's reasoning mode. */
export function mapReasoning(reasoning: DecideOptions['reasoning']): 'off' | 'on' | undefined {
  if (reasoning == null || reasoning === 'provider-default') return undefined;
  return reasoning === 'none' ? 'off' : 'on';
}

export function toSystemOneState(state: DecideOptions['state']): JSONValue {
  if (state.length === 1 && state[0].type === 'json') {
    const value = state[0].value;
    if (typeof value === 'string' || (value !== null && typeof value === 'object')) return value;
    return JSON.stringify(value);
  }
  return state
    .map(part => (part.type === 'text' ? part.text : part.type === 'json' ? JSON.stringify(part.value) : ''))
    .join('\n');
}

export function toSystemOneQuestion(id: string, question: DecideOptions['questions'][string]): JSONObject {
  const out: JSONObject = {};
  if (question.instructions != null) out.instructions = question.instructions as JSONValue;
  switch (question.type) {
    case 'boolean': {
      out.type = 'noul';
      const criteria: JSONObject = {};
      if (question.criteria?.true != null) criteria.true = question.criteria.true as JSONValue;
      if (question.criteria?.false != null) criteria.false = question.criteria.false as JSONValue;
      if (Object.keys(criteria).length > 0) out.criteria = criteria;
      return out;
    }
    case 'choice': {
      const n = Object.keys(question.criteria).length;
      if (n < 2 || n > 256) {
        throw new InvalidArgumentError({
          argument: `questions.${id}.criteria`,
          message: 'Levanto choice questions take 2 to 256 options.',
        });
      }
      out.type = 'choice';
      out.criteria = question.criteria as JSONObject;
      return out;
    }
    case 'score': {
      const n = question.criteria.length;
      if (n < 2 || n > 26 || question.criteria.some(level => level == null)) {
        throw new InvalidArgumentError({
          argument: `questions.${id}.criteria`,
          message: 'Levanto score questions take 2 to 26 levels, none of them null.',
        });
      }
      out.type = 'score';
      out.criteria = question.criteria as JSONValue[];
      return out;
    }
    default:
      throw new UnsupportedFunctionalityError({ functionality: `Levanto decision question type: ${question.type}` });
  }
}

function toAnswer(
  id: string,
  type: 'boolean' | 'choice' | 'score' | 'box',
  raw: Record<string, unknown>,
  body: unknown,
): DecisionModelV4Answer {
  const bad = () =>
    new InvalidResponseDataError({ data: body, message: `Levanto returned an unexpected answer for question "${id}".` });
  switch (type) {
    case 'boolean':
      if (raw.type !== 'noul' || typeof raw.noul !== 'number') throw bad();
      return { type: 'boolean', probability: raw.noul };
    case 'choice':
      if (raw.type !== 'choice' || typeof raw.choice !== 'string') throw bad();
      return { type: 'choice', choice: raw.choice, probabilities: numberRecord(raw.probabilities) };
    case 'score':
      if (raw.type !== 'score' || typeof raw.score !== 'number') throw bad();
      return { type: 'score', score: raw.score, probabilities: numberRecord(raw.probabilities) };
    default:
      throw bad();
  }
}

function numberRecord(value: unknown): Record<string, number> | undefined {
  if (value === null || typeof value !== 'object') return undefined;
  const entries = Object.entries(value as Record<string, unknown>).filter(
    (e): e is [string, number] => typeof e[1] === 'number',
  );
  return Object.fromEntries(entries);
}
