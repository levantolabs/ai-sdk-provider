# Changelog

## 0.2.0 (unreleased)

- Decisions take an image: a state with one PNG, JPEG or WebP image is answered instead of throwing.
- Extraction sends the AI SDK's fields as they are: `referenceDate` now works, up to 256 fields per call, currency units such as `usd` or `euros` are read as money, and the model id is sent.
- Chat calls put their cost in dollars in `providerMetadata.levanto.cost`.

## 0.1.1 (2026-11-26)

- Structured output (`Output.object`, `generateObject`) now sends the JSON schema to Levanto, so the answer matches it.

## 0.1.0 (2026-11-25)

First release.

- `levanto(modelId)`: Levanto's LLMs for `generateText`, `streamText` and the rest. `auto` lets the router pick.
- `levanto.decisionModel('sage-latest')`: Sage for `experimental_decide` (boolean, choice, score).
- `levanto.extractionModel('sage-latest')`: Sage for `experimental_extract` (text, number, date, time, datetime, duration, list).
