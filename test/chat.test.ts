import { generateText, Output, streamText } from 'ai';
import { z } from 'zod';
import { describe, expect, it } from 'vitest';
import { createLevanto } from '../src';
import { KEY, mockFetch } from './helpers';

const completion = {
  id: 'c1',
  object: 'chat.completion',
  created: 1764000000,
  model: 'deepseek/deepseek-v4-flash',
  choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
  usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 },
};

describe('language model', () => {
  it('calls /v1/chat/completions with the key and router options', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: completion }));
    const levanto = createLevanto({ apiKey: KEY, fetch });
    const result = await generateText({
      model: levanto('auto'),
      prompt: 'Reply with the word ok.',
      providerOptions: { levanto: { target: 'economy' } },
    });
    expect(calls[0].url).toBe('https://api.levanto.ai/v1/chat/completions');
    expect(calls[0].headers.get('authorization')).toBe(`Bearer ${KEY}`);
    expect(calls[0].headers.get('user-agent')).toMatch(/ai-sdk\/levanto\//);
    expect(calls[0].body).toMatchObject({ model: 'auto', target: 'economy' });
    expect(result.text).toBe('ok');
    expect(result.response.modelId).toBe('deepseek/deepseek-v4-flash');
  });

  it('sends the JSON schema for structured output', async () => {
    const { fetch, calls } = mockFetch(() => ({
      body: { ...completion, choices: [{ ...completion.choices[0], message: { role: 'assistant', content: '{"name":"Rome"}' } }] },
    }));
    const result = await generateText({
      model: createLevanto({ apiKey: KEY, fetch })('auto'),
      prompt: 'A city.',
      output: Output.object({ schema: z.object({ name: z.string() }) }),
    });
    expect(calls[0].body.response_format).toMatchObject({ type: 'json_schema', json_schema: { schema: { type: 'object' } } });
    expect(result.output).toEqual({ name: 'Rome' });
  });

  it('puts usage.cost in providerMetadata.levanto.cost', async () => {
    const { fetch } = mockFetch(() => ({ body: { ...completion, usage: { ...completion.usage, cost: 0.000012 } } }));
    const result = await generateText({ model: createLevanto({ apiKey: KEY, fetch })('auto'), prompt: 'x' });
    expect(result.providerMetadata?.levanto?.cost).toBe(0.000012);
  });

  it('puts usage.cost in providerMetadata when streaming', async () => {
    const chunks = [
      { id: 'c1', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: { role: 'assistant', content: 'ok' } }] },
      { id: 'c1', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
      { id: 'c1', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [], usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4, cost: 0.00002 } },
    ];
    const sse = chunks.map(c => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n';
    const fetch = (async () => new Response(sse, { headers: { 'content-type': 'text/event-stream' } })) as typeof globalThis.fetch;
    const result = streamText({ model: createLevanto({ apiKey: KEY, fetch })('auto'), prompt: 'x' });
    expect(await result.text).toBe('ok');
    expect((await result.providerMetadata)?.levanto?.cost).toBe(0.00002);
  });

  it('honours LEVANTO_BASE_URL', async () => {
    const { fetch, calls } = mockFetch(() => ({ body: completion }));
    process.env.LEVANTO_BASE_URL = 'https://example.test/';
    try {
      await generateText({ model: createLevanto({ apiKey: KEY, fetch }).chatModel('auto'), prompt: 'x' });
    } finally {
      delete process.env.LEVANTO_BASE_URL;
    }
    expect(calls[0].url).toBe('https://example.test/v1/chat/completions');
  });
});
