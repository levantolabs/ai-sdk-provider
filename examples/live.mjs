// Live check against the Levanto API. Needs LEVANTO_API_KEY. Run after `npm run build`.
// Pass the path of a PNG to also check a decision with an image: node examples/live.mjs receipt.png
import { readFileSync } from 'node:fs';
import { experimental_decide as decide, experimental_extract as extract, generateText } from 'ai';
import { levanto } from '../dist/index.js';

const d = await decide({
  model: levanto.decisionModel('sage-latest'),
  state: 'I was charged twice for my order. Please refund the duplicate today.',
  questions: {
    refund: { type: 'boolean', instructions: 'Is the customer asking for money back?' },
    team: { type: 'choice', criteria: { billing: 'Charges and refunds', technical: 'Bugs and outages', other: null } },
    urgency: { type: 'score', criteria: ['Can wait', 'This week', 'Today'] },
  },
});
console.log('decide', JSON.stringify({ answers: d.answers, usage: d.usage, meta: d.providerMetadata }));

if (process.argv[2]) {
  const i = await decide({
    model: levanto.decisionModel('sage-latest'),
    state: [
      { type: 'text', text: 'Customer message with a screenshot attached.' },
      { type: 'file', mediaType: 'image/png', data: readFileSync(process.argv[2]) },
    ],
    questions: {
      refund: { type: 'boolean', instructions: 'Does the image ask for a refund?' },
      team: { type: 'choice', criteria: { billing: 'Charges and refunds', technical: 'Bugs and outages' } },
      urgency: { type: 'score', criteria: ['Can wait', 'This week', 'Today'] },
    },
  });
  console.log('decide image', JSON.stringify({ answers: i.answers, usage: i.usage, meta: i.providerMetadata }));
}

const text = '😀 Acme Corp. signed a three (3) year lease with Beacon Realty on 2 May. Rent 1.930,78 € per month, deposit $500. Contacts: Dana 🎉 Ruiz, Priya Shah.';
const e = await extract({
  model: levanto.extractionModel('sage-latest'),
  state: text,
  referenceDate: '2026-06-15',
  fields: {
    tenant: { type: 'text', instructions: 'The company renting' },
    term: { type: 'duration', unit: 'months', integer: true },
    signed: { type: 'date' },
    rent: { type: 'number', unit: 'euros' },
    rentUsd: { type: 'number', unit: 'usd', instructions: 'The monthly rent' },
    deposit: { type: 'number', unit: 'usd' },
    spaces: { type: 'number', integer: true, instructions: 'Number of parking spaces' },
    contacts: { type: 'list', items: 'text', instructions: 'A contact person' },
  },
});
for (const [k, a] of Object.entries(e.answers)) {
  const src = a.source ? text.slice(a.source.start, a.source.end) : a.items?.map(i => text.slice(i.source.start, i.source.end));
  console.log('extract', k, JSON.stringify({ value: a.value, guess: a.guess, pNull: a.pNull, confidence: a.confidence, src }));
}
console.log('extract meta', JSON.stringify(e.providerMetadata), JSON.stringify(e.usage), e.warnings.length);

const g = await generateText({ model: levanto('auto'), prompt: 'Reply with the single word ok.', providerOptions: { levanto: { target: 'economy' } } });
console.log('chat', JSON.stringify(g.text), g.response.modelId, JSON.stringify(g.usage), JSON.stringify(g.providerMetadata));
