import { createJsonErrorResponseHandler } from '@ai-sdk/provider-utils';
import * as z from 'zod/v4';

/**
 * Levanto errors are `application/problem+json` (`title`, `detail`, `code`),
 * a validation body whose `detail` is a list of `{ msg }`, or, on the
 * OpenAI- and OpenRouter-shaped routes, `{ error: { message } }`.
 */
const levantoErrorSchema = z.looseObject({
  title: z.string().nullish(),
  detail: z.unknown().nullish(),
  code: z.union([z.string(), z.number()]).nullish(),
  message: z.string().nullish(),
  error: z.looseObject({ message: z.string().nullish() }).nullish(),
});

export type LevantoErrorData = z.infer<typeof levantoErrorSchema>;

export function levantoErrorMessage(error: LevantoErrorData): string {
  const { detail } = error;
  let text: string | undefined;
  if (typeof detail === 'string') {
    text = detail;
  } else if (Array.isArray(detail)) {
    const parts = detail
      .map(d => (d && typeof d === 'object' && 'msg' in d ? String((d as { msg: unknown }).msg) : undefined))
      .filter((m): m is string => !!m);
    if (parts.length > 0) text = parts.join('; ');
  }
  text ??= error.error?.message ?? error.message ?? error.title ?? undefined;
  const code = typeof error.code === 'string' ? error.code : undefined;
  if (text && code) return `${text} (${code})`;
  return text ?? code ?? 'Levanto request failed';
}

export const levantoFailedResponseHandler = createJsonErrorResponseHandler({
  errorSchema: levantoErrorSchema,
  errorToMessage: levantoErrorMessage,
});

const anyAnswer = z.looseObject({ type: z.string() });

export const systemOneResponseSchema = z.looseObject({
  model: z.string().nullish(),
  answers: z.record(z.string(), anyAnswer),
  annotations: z.array(z.unknown()).nullish(),
  usage: z
    .looseObject({
      input_tokens: z.number().nullish(),
      output_tokens: z.number().nullish(),
    })
    .nullish(),
});

export type SystemOneResponse = z.infer<typeof systemOneResponseSchema>;

const usageSchema = z
  .looseObject({
    input_tokens: z.number().nullish(),
    output_tokens: z.number().nullish(),
  })
  .nullish();

const span = z.array(z.number().nullable()).nullish();

/** `POST /api/alpha/extractions`: offsets are `[start, end)` in Unicode code points. */
export const extractionsResponseSchema = z.looseObject({
  model: z.string().nullish(),
  answers: z.record(
    z.string(),
    z.union([
      z.looseObject({
        type: z.literal('list'),
        value: z.array(z.unknown()).nullish(),
        spans: z.array(span).nullish(),
        confidences: z.array(z.number().nullable()).nullish(),
      }),
      z.looseObject({
        type: z.string(),
        value: z.unknown().optional(),
        guess: z.unknown().optional(),
        p_null: z.number().nullish(),
        confidence: z.number().nullish(),
        span,
        currency: z.string().nullish(),
      }),
    ]),
  ),
  usage: usageSchema,
});

export type ExtractionsResponse = z.infer<typeof extractionsResponseSchema>;

/** `POST /v1/decisions`, OpenAI's Decisions shape. */
export const decisionsResponseSchema = z.looseObject({
  model: z.string().nullish(),
  answers: z.array(
    z.looseObject({
      type: z.string(),
      name: z.string().nullish(),
      probability: z.number().nullish(),
      choice: z.union([z.string(), z.boolean()]).nullish(),
      score: z.number().nullish(),
      confidence: z.number().nullish(),
      probabilities: z
        .array(z.looseObject({ value: z.union([z.string(), z.number(), z.boolean()]), probability: z.number() }))
        .nullish(),
    }),
  ),
  usage: usageSchema,
});

export type DecisionsResponse = z.infer<typeof decisionsResponseSchema>;
