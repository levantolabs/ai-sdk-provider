import { experimental_extract as extract } from 'ai';
import { describe, expect, it } from 'vitest';
import { createLevanto } from '../src';
import { codePointLength, utf16Offset } from '../src/levanto-extraction-model';
import { KEY, mockFetch } from './helpers';

// A real /api/alpha/extractions answer shape (2026-11-29): spans in code points.
const TEXT = '😀 Acme Corp. signed a three (3) year lease with Beacon Realty on 2 May. Rent 1.930,78 € per month. Contacts: Dana 🎉 Ruiz, Priya Shah.';
const span = (text: string, within = TEXT) => {
  const start = codePointLength(within.slice(0, within.indexOf(text)));
  return [start, start + codePointLength(text)];
};
const one = (type: string, value: unknown, text: string, confidence: number, extra = {}) => ({
  type,
  value,
  guess: value,
  p_null: Math.round((1 - confidence) * 1e4) / 1e4,
  confidence,
  span: span(text),
  text,
  ...extra,
});

const responseBody = {
  answers: {
    tenant: one('text', 'Acme Corp.', 'Acme Corp.', 0.99),
    term: one('duration', 36, 'three (3) year', 0.81, { unit: 'months' }),
    signed: one('date', '2026-05-02', '2 May', 0.77),
    rent: one('number', 1930.78, '1.930,78 €', 0.86, { currency: 'EUR' }),
    rentUsd: { type: 'number', value: null, guess: 1930.78, p_null: 0.14, span: span('1.930,78 €'), text: '1.930,78 €', currency: 'EUR' },
    spaces: { type: 'number', value: null, p_null: 1.0 },
    close: { type: 'text', value: null, guess: 'Beacon Realty', p_null: 0.55, span: span('Beacon Realty'), text: 'Beacon Realty' },
    contacts: {
      type: 'list',
      value: ['Dana 🎉 Ruiz', 'Priya Shah'],
      spans: [span('Dana 🎉 Ruiz'), span('Priya Shah')],
      confidences: [0.8, 0.88],
      texts: ['Dana 🎉 Ruiz', 'Priya Shah'],
    },
    amounts: { type: 'list', value: [], spans: [], confidences: [], texts: [] },
  },
  model: 'levanto-sage-2',
  truncated: false,
  usage: { input_tokens: 261, output_tokens: 324, passes: 1 },
};

describe('extractionModel', () => {
  it('sends the AI SDK fields to /api/alpha/extractions and maps the answers', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: responseBody }));
    const levanto = createLevanto({ apiKey: KEY, fetch });
    const result = await extract({
      model: levanto.extractionModel('sage-latest'),
      state: TEXT,
      referenceDate: '2026-11-29',
      fields: {
        tenant: { type: 'text', instructions: 'The company renting' },
        term: { type: 'duration', unit: 'months', integer: true },
        signed: { type: 'date' },
        rent: { type: 'number', unit: 'euros', decimals: 2 },
        rentUsd: { type: 'number', unit: 'USD' },
        spaces: { type: 'number', integer: true, instructions: { question: 'Parking spaces' } },
        close: { type: 'text', instructions: 'The landlord' },
        contacts: { type: 'list', items: 'text', instructions: 'A contact person' },
        amounts: { type: 'list', items: 'number', decimals: 2 },
      },
    });

    expect(calls[0].url).toBe('https://api.levanto.ai/api/alpha/extractions');
    expect(calls[0].body).toEqual({
      model: 'sage-latest',
      state: TEXT,
      reference_date: '2026-11-29',
      fields: {
        tenant: { type: 'text', instructions: 'The company renting' },
        term: { type: 'duration', unit: 'months', integer: true },
        signed: { type: 'date' },
        rent: { type: 'number', unit: 'euros', decimals: 2 },
        rentUsd: { type: 'number', unit: 'USD' },
        spaces: { type: 'number', integer: true, instructions: '{"question":"Parking spaces"}' },
        close: { type: 'text', instructions: 'The landlord' },
        contacts: { type: 'list', items: 'text', instructions: 'A contact person' },
        amounts: { type: 'list', items: 'number', decimals: 2 },
      },
    });

    const a = result.answers as Record<string, any>;
    expect(a.tenant).toMatchObject({ value: 'Acme Corp.', guess: 'Acme Corp.', confidence: 0.99, pNull: 0.01 });
    // Sources are UTF-16 offsets, so they slice the original string, even after an emoji.
    expect(a.tenant.source).toMatchObject({ type: 'text', part: 0 });
    expect(TEXT.slice(a.tenant.source.start, a.tenant.source.end)).toBe('Acme Corp.');

    expect(a.term.value).toBe(36);
    expect(a.signed.value).toBe('2026-05-02');
    expect(a.rent.value).toBe(1930.78);
    // Stated in EUR, asked in USD: no value, the amount as a guess.
    expect(a.rentUsd).toMatchObject({ value: null, guess: 1930.78, pNull: 0.14 });
    expect(a.rentUsd.confidence).toBeUndefined();
    expect(TEXT.slice(a.rentUsd.source.start, a.rentUsd.source.end)).toBe('1.930,78 €');
    expect(result.providerMetadata?.levanto?.currency).toEqual({ rent: 'EUR', rentUsd: 'EUR' });
    expect(a.spaces).toEqual({ type: 'number', value: null, pNull: 1.0 });
    expect(a.close).toMatchObject({ value: null, guess: 'Beacon Realty', pNull: 0.55 });

    expect(a.contacts.value).toEqual(['Dana 🎉 Ruiz', 'Priya Shah']);
    expect(a.contacts.items.map((i: any) => i.confidence)).toEqual([0.8, 0.88]);
    expect(a.contacts.items.map((i: any) => TEXT.slice(i.source.start, i.source.end))).toEqual(['Dana 🎉 Ruiz', 'Priya Shah']);
    expect(a.amounts).toEqual({ type: 'list', value: null });
    expect(result.usage).toMatchObject({ inputTokens: 261, outputTokens: 324 });
    expect(result.response.modelId).toBe('levanto-sage-2');
    expect(result.warnings).toEqual([]);
  });

  it('points sources at the right part of a multi-part state', async () => {
    const parts = ['First note 🎉 nothing here.', 'Second note: invoice INV-7 due.'];
    const joined = parts.join('\n\n');
    const { fetch, calls } = mockFetch(() => ({
      body: { answers: { inv: { type: 'text', value: 'INV-7', guess: 'INV-7', p_null: 0.1, confidence: 0.9, span: span('INV-7', joined) } } },
    }));
    const result = await extract({
      model: createLevanto({ apiKey: KEY, fetch }).extractionModel('sage-latest'),
      state: [
        { type: 'text', text: parts[0] },
        { type: 'text', text: parts[1] },
      ],
      fields: { inv: { type: 'text' } },
    });
    expect(calls[0].body.state).toBe(joined);
    const src = (result.answers as any).inv.source;
    expect(src.part).toBe(1);
    expect(parts[1].slice(src.start, src.end)).toBe('INV-7');
  });

  it('returns a duration in seconds when no unit is given', async () => {
    const { fetch, calls } = mockFetch(() => ({
      body: { answers: { notice: { type: 'duration', value: 7776000, guess: 7776000, p_null: 0.1, confidence: 0.9, unit: 'seconds' } } },
    }));
    const result = await extract({
      model: createLevanto({ apiKey: KEY, fetch }).extractionModel('sage-latest'),
      state: 'Notice: 90 days.',
      fields: { notice: { type: 'duration' } },
    });
    expect(calls[0].body.fields.notice).toEqual({ type: 'duration', unit: 'seconds' });
    expect((result.answers as any).notice.value).toBe(7776000);
  });

  it('drops values the AI SDK would reject instead of failing the call', async () => {
    const { fetch } = mockFetch(() => ({
      body: {
        answers: {
          n: { type: 'number', value: 2.5, guess: 2.5, p_null: 0.2, confidence: 0.8 },
          d: { type: 'date', value: '2026-02-30', guess: '2026-02-30', p_null: 0.2, confidence: 0.8 },
          l: { type: 'list', value: [1, 'two', 3], spans: [null, null, null], confidences: [0.9, 0.8, 0.7], texts: [] },
        },
      },
    }));
    const result = await extract({
      model: createLevanto({ apiKey: KEY, fetch }).extractionModel('sage-latest'),
      state: 'x',
      fields: { n: { type: 'number', integer: true }, d: { type: 'date' }, l: { type: 'list', items: 'number' } },
    });
    const a = result.answers as Record<string, any>;
    expect(a.n).toMatchObject({ value: null, pNull: 0.2 });
    expect(a.n.guess).toBeUndefined();
    expect(a.d.value).toBeNull();
    expect(a.l.value).toEqual([1, 3]);
    expect(a.l.items.map((i: any) => i.confidence)).toEqual([0.9, 0.7]);
  });

  it('warns about what Levanto ignores and drops unknown keys', async () => {
    const { fetch, calls } = mockFetch(() => ({
      body: { answers: { w: { type: 'number', value: 70, guess: 70, p_null: 0.1, confidence: 0.9 } } },
    }));
    const result = await extract({
      model: createLevanto({ apiKey: KEY, fetch }).extractionModel('sage-latest'),
      state: '70 kg',
      maxOutputTokens: 10,
      fields: { w: { type: 'number', unit: 'kg', estimate: true } as any },
    });
    expect(calls[0].body.fields.w).toEqual({ type: 'number', unit: 'kg' });
    const features = result.warnings.map(w => ('feature' in w ? w.feature : ''));
    expect(features).toEqual(['maxOutputTokens', 'fields.w.estimate']);
  });

  it('rejects files and too many fields before any request', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: {} }));
    const model = createLevanto({ apiKey: KEY, fetch }).extractionModel('sage-latest');
    await expect(
      extract({ model, state: [{ type: 'file', mediaType: 'image/png', data: new Uint8Array([1]) }], fields: { a: { type: 'text' } } }),
    ).rejects.toThrow(/files or images/);
    const many = Object.fromEntries(Array.from({ length: 257 }, (_, i) => [`f${i}`, { type: 'text' as const }]));
    await expect(extract({ model, state: 'x', fields: many })).rejects.toThrow(/256 fields/);
    expect(calls).toHaveLength(0);
  });

  it('reads the error message from the OpenRouter-shaped error body', async () => {
    const { fetch } = mockFetch(() => ({
      status: 400,
      body: { error: { code: 400, message: "fields['t']: type 'estimate' is not supported by this model" } },
    }));
    await expect(
      extract({
        model: createLevanto({ apiKey: KEY, fetch }).extractionModel('sage-latest'),
        state: 'x',
        fields: { t: { type: 'text' } },
        maxRetries: 0,
      }),
    ).rejects.toThrow("type 'estimate' is not supported");
  });
});

describe('helpers', () => {
  it('converts code points to UTF-16 offsets', () => {
    expect(utf16Offset('😀 a', 2)).toBe(3);
    expect(utf16Offset('abc', 2)).toBe(2);
  });
});
