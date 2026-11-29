import { experimental_decide as decide } from 'ai';
import { describe, expect, it } from 'vitest';
import { createLevanto } from '../src';
import { KEY, mockFetch } from './helpers';

const okBody = {
  model: 'levanto-sage-2',
  answers: {
    refund: { type: 'noul', noul: 0.97, confidence: 0.97 },
    team: { type: 'choice', choice: 'billing', confidence: 0.9, probabilities: { billing: 0.9, technical: 0.1 } },
    urgency: {
      type: 'score',
      score: 1.6,
      confidence: 0.66,
      legend: { '0': 'Can wait', '1': 'This week', '2': 'Today' },
      probabilities: { '0': 0.06, '1': 0.28, '2': 0.66 },
    },
  },
  usage: { input_tokens: 202, output_tokens: 0 },
};

const questions = {
  refund: { type: 'boolean', instructions: 'Is the customer asking for money back?' },
  team: { type: 'choice', criteria: { billing: 'Charges and refunds', technical: null } },
  urgency: { type: 'score', instructions: 'How urgent?', criteria: ['Can wait', 'This week', 'Today'] },
} as const;

describe('decisionModel', () => {
  it('sends SystemOne and maps the answers', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: okBody }));
    const levanto = createLevanto({ apiKey: KEY, fetch });
    const result = await decide({
      model: levanto.decisionModel('sage-latest'),
      state: 'I was charged twice. Please refund the duplicate.',
      questions,
    });

    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe('https://api.levanto.ai/v1/systemone');
    expect(calls[0].headers.get('authorization')).toBe(`Bearer ${KEY}`);
    expect(calls[0].headers.get('user-agent')).toMatch(/ai-sdk\/levanto\//);
    expect(calls[0].body).toEqual({
      model: 'sage-latest',
      state: 'I was charged twice. Please refund the duplicate.',
      questions: {
        refund: { type: 'noul', instructions: 'Is the customer asking for money back?' },
        team: { type: 'choice', criteria: { billing: 'Charges and refunds', technical: null } },
        urgency: { type: 'score', instructions: 'How urgent?', criteria: ['Can wait', 'This week', 'Today'] },
      },
    });

    expect(result.answers.refund).toMatchObject({ probability: 0.97 });
    expect(result.answers.team).toMatchObject({ choice: 'billing' });
    expect(result.answers.urgency).toMatchObject({ score: 1.6 });
    expect(result.usage).toMatchObject({ inputTokens: 202, outputTokens: 0 });
    expect(result.providerMetadata?.levanto?.confidence).toEqual({ refund: 0.97, team: 0.9, urgency: 0.66 });
  });

  it('sends a JSON object state as is, and boolean criteria', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: { answers: { spam: { type: 'noul', noul: 0.1 } } } }));
    const levanto = createLevanto({ apiKey: KEY, fetch });
    await decide({
      model: levanto.decisionModel('sage-latest'),
      state: { subject: 'Hello', body: 'Win a prize' },
      questions: { spam: { type: 'boolean', criteria: { true: 'Unsolicited bulk mail' } } },
    });
    expect(calls[0].body.state).toEqual({ subject: 'Hello', body: 'Win a prize' });
    expect(calls[0].body.questions.spam).toEqual({ type: 'noul', criteria: { true: 'Unsolicited bulk mail' } });
  });

  it('maps reasoning and passes Levanto options; extra answers go to metadata', async () => {
    const { fetch, calls } = mockFetch(() => ({
      body: {
        answers: {
          refund: { type: 'noul', noul: 0.9 },
          priority: { type: 'sort', sorted: ['t2', 't1'], confidence: 0.7 },
        },
        annotations: [{ type: 'url_citation', url: 'https://example.com' }],
      },
    }));
    const levanto = createLevanto({ apiKey: KEY, fetch });
    const model = levanto.decisionModel('sage-latest');

    await decide({ model, state: 'x', questions: { refund: questions.refund }, reasoning: 'none' });
    expect(calls[0].body.provider).toEqual({ options: { levanto: { reasoning: 'off' } } });

    const result = await decide({
      model,
      state: 'x',
      questions: { refund: questions.refund },
      reasoning: 'high',
      providerOptions: {
        levanto: {
          reasoning: 'auto',
          grounding: { refund: { trigger: 'always', max_results: 3 } },
          sort: { priority: { items: 'tickets', instructions: 'Most urgent first' } },
        },
      },
    });
    expect(calls[1].body.provider.options.levanto).toEqual({
      reasoning: 'auto',
      grounding: { refund: { trigger: 'always', max_results: 3 } },
      sort: { priority: { items: 'tickets', instructions: 'Most urgent first' } },
    });
    expect(Object.keys(result.answers)).toEqual(['refund']);
    expect(result.providerMetadata?.levanto?.answers).toEqual({
      priority: { type: 'sort', sorted: ['t2', 't1'], confidence: 0.7 },
    });
    expect(result.providerMetadata?.levanto?.annotations).toHaveLength(1);
  });

  it('rejects what Levanto cannot take, before any request', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: okBody }));
    const model = createLevanto({ apiKey: KEY, fetch }).decisionModel('sage-latest');
    await expect(
      decide({ model, state: 'x', questions: { q: { type: 'score', criteria: ['low', null, 'high'] } } }),
    ).rejects.toThrow(/2 to 26 levels/);
    await expect(decide({ model, state: 'x', questions: { q: { type: 'box', instructions: 'Where?' } } })).rejects.toThrow();
    expect(calls).toHaveLength(0);
  });

  it('sends a state with an image to /v1/decisions and maps the answers', async () => {
    const { fetch, calls } = mockFetch(() => ({
      body: {
        model: 'levanto-sage-2',
        answers: [
          { type: 'predicate', name: 'refund', probability: 0.97 },
          {
            type: 'choice',
            name: 'team',
            choice: 'billing',
            confidence: 0.9,
            probabilities: [
              { value: 'billing', probability: 0.9 },
              { value: 'technical', probability: 0.1 },
            ],
          },
          {
            type: 'score',
            name: 'urgency',
            score: 1.6,
            confidence: 0.66,
            probabilities: [
              { value: 0, label: '0', probability: 0.06 },
              { value: 1, label: '1', probability: 0.28 },
              { value: 2, label: '2', probability: 0.66 },
            ],
          },
        ],
        usage: { input_tokens: 285, output_tokens: 0 },
      },
    }));
    const result = await decide({
      model: createLevanto({ apiKey: KEY, fetch }).decisionModel('sage-latest'),
      state: [
        { type: 'text', text: 'See the screenshot.' },
        { type: 'file', mediaType: 'image/png', data: new Uint8Array([137, 80, 78, 71]) },
        { type: 'json', value: { order: 42 } },
      ],
      questions,
    });

    expect(calls[0].url).toBe('https://api.levanto.ai/v1/decisions');
    expect(calls[0].body).toEqual({
      model: 'sage-latest',
      input: [
        {
          role: 'user',
          content: [
            { type: 'input_text', text: 'See the screenshot.' },
            { type: 'input_image', image_url: 'data:image/png;base64,iVBORw==' },
            { type: 'input_json', data: { order: 42 } },
          ],
        },
      ],
      questions: [
        { type: 'predicate', name: 'refund', instructions: 'Is the customer asking for money back?' },
        {
          type: 'choice',
          name: 'team',
          instructions: '',
          choices: [{ value: 'billing', description: 'Charges and refunds' }, { value: 'technical' }],
        },
        {
          type: 'score',
          name: 'urgency',
          instructions: 'How urgent?',
          levels: [
            { label: '0', description: 'Can wait' },
            { label: '1', description: 'This week' },
            { label: '2', description: 'Today' },
          ],
        },
      ],
    });
    expect(result.answers.refund).toEqual({ type: 'boolean', probability: 0.97 });
    expect(result.answers.team).toEqual({ type: 'choice', choice: 'billing', probabilities: { billing: 0.9, technical: 0.1 } });
    expect(result.answers.urgency).toEqual({ type: 'score', score: 1.6, probabilities: { '0': 0.06, '1': 0.28, '2': 0.66 } });
    expect(result.providerMetadata?.levanto?.confidence).toEqual({ team: 0.9, urgency: 0.66 });
    expect(result.usage).toMatchObject({ inputTokens: 285, outputTokens: 0 });
  });

  it('folds boolean criteria into the instructions with an image', async () => {
    const { fetch, calls } = mockFetch(() => ({
      body: { answers: [{ type: 'predicate', name: 'spam', probability: 0.1 }] },
    }));
    await decide({
      model: createLevanto({ apiKey: KEY, fetch }).decisionModel('sage-latest'),
      state: [{ type: 'file', mediaType: 'image/jpeg', data: '/9j/4AAQ' }],
      questions: { spam: { type: 'boolean', criteria: { true: 'Unsolicited bulk mail' } } },
    });
    expect(calls[0].body.questions[0]).toEqual({ type: 'predicate', name: 'spam', instructions: 'True when: Unsolicited bulk mail' });
    expect(calls[0].body.input[0].content[0].image_url).toBe('data:image/jpeg;base64,/9j/4AAQ');
  });

  it('rejects what /v1/decisions cannot take, before any request', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: {} }));
    const model = createLevanto({ apiKey: KEY, fetch }).decisionModel('sage-latest');
    const png = { type: 'file' as const, mediaType: 'image/png', data: new Uint8Array([1]) };
    const choices = Object.fromEntries(Array.from({ length: 21 }, (_, i) => [`o${i}`, null]));
    const levels = Array.from({ length: 11 }, (_, i) => `level ${i}`);
    await expect(decide({ model, state: [png, png], questions: { refund: questions.refund } })).rejects.toThrow(
      /one image per call/,
    );
    await expect(decide({ model, state: [png], questions: { c: { type: 'choice', criteria: choices } } })).rejects.toThrow(
      /2 to 20 options/,
    );
    await expect(decide({ model, state: [png], questions: { s: { type: 'score', criteria: levels } } })).rejects.toThrow(
      /2 to 10 levels/,
    );
    await expect(
      decide({
        model,
        state: [{ type: 'file', mediaType: 'application/pdf', data: new Uint8Array([1]) }],
        questions: { refund: questions.refund },
      }),
    ).rejects.toThrow(/PNG, JPEG or WebP/);
    await expect(
      decide({
        model,
        state: [png],
        questions: { refund: questions.refund },
        providerOptions: { levanto: { tags: { t: { questions: { a: 'A?' } } } } },
      }),
    ).rejects.toThrow(/tags with an image/);
    expect(calls).toHaveLength(0);
  });

  it('turns Levanto error bodies into readable messages', async () => {
    const levanto = (status: number, body: unknown) =>
      createLevanto({ apiKey: KEY, fetch: mockFetch(() => ({ status, body })).fetch }).decisionModel('sage-latest');
    const call = (status: number, body: unknown) =>
      decide({ model: levanto(status, body), state: 'x', questions: { refund: questions.refund }, maxRetries: 0 });

    await expect(call(401, { title: 'Unauthorized', detail: 'Invalid API key', code: 'invalid_api_key' })).rejects.toThrow(
      'Invalid API key (invalid_api_key)',
    );
    await expect(
      call(422, { detail: [{ loc: ['body', 'model'], msg: "unknown model 'nope'", type: 'value_error' }] }),
    ).rejects.toThrow("unknown model 'nope'");
    await expect(
      call(400, { error: { message: 'this model reads one image per request', type: 'invalid_request_error' } }),
    ).rejects.toThrow('this model reads one image per request');
  });

  it('reads the key from LEVANTO_API_KEY at call time', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: okBody }));
    const model = createLevanto({ fetch }).decisionModel('sage-latest');
    const before = process.env.LEVANTO_API_KEY;
    delete process.env.LEVANTO_API_KEY;
    await expect(decide({ model, state: 'x', questions, maxRetries: 0 })).rejects.toThrow(/LEVANTO_API_KEY/);
    process.env.LEVANTO_API_KEY = KEY;
    try {
      await decide({ model, state: 'x', questions });
      expect(calls[0].headers.get('authorization')).toBe(`Bearer ${KEY}`);
    } finally {
      if (before === undefined) delete process.env.LEVANTO_API_KEY;
      else process.env.LEVANTO_API_KEY = before;
    }
  });
});
