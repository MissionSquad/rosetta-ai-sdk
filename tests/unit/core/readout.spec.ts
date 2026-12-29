import { createHash, webcrypto } from 'node:crypto'
import { DecisionInput, DecisionRegistry, loadDecisionBundle } from '../../../src'

if (!globalThis.crypto?.subtle) Object.defineProperty(globalThis, 'crypto', { value: webcrypto })
const encode = (s: string): number[] =>
  s.split(/(<pick>)/).flatMap(x => (x === '<pick>' ? [500] : Array.from(x, c => c.codePointAt(0)!)))
const asset = new TextEncoder().encode('{}')
const hash = (s: Uint8Array) =>
  createHash('sha256')
    .update(s)
    .digest('hex')
const rule = (symbols = 'XY') => ({
  parts: ['START', '|', '|', '|', '|', '|', 'END'],
  fields: ['state', 'instructions', 'instruction', 'options', 'instruction', 'options'],
  symbols,
  weights: [] as number[],
  clamp: [] as number[]
})
const branch = () => ({
  mode: 'branches',
  choice: rule(),
  boolean: rule('ft'),
  score: rule('01'),
  longScore: rule('ABCD')
})
const markers = () => ({
  mode: 'markers',
  marker: '<pick>',
  symbols: 'XY01',
  prefix: 'START',
  middle: 'MIDDLE',
  suffix: 'END',
  binary: ['False', 'True'],
  heading: '\nCUSTOM\n',
  question: '{instruction}: {id}',
  option: '{description}/{key}/{symbol}'
})
function manifest(readout: unknown) {
  return {
    version: 2,
    model: 'fixture',
    assets: { 'tokenizer.json': hash(asset), 'tokenizer_config.json': hash(asset) },
    maxLength: 8192,
    temperature: 1,
    readout
  }
}
async function load(spec: unknown, factory = () => encode) {
  const bytes = new TextEncoder().encode(JSON.stringify(spec))
  return loadDecisionBundle(
    { 'decision.json': bytes, 'tokenizer.json': asset, 'tokenizer_config.json': asset },
    hash(bytes),
    factory
  )
}
const request: DecisionInput = {
  provider: 'fixture',
  model: 'fixture',
  state: { z: 1, a: 'x' },
  questions: { q: { type: 'choice', instructions: 'Choose {id}', criteria: { b: 'Beta', a: 'Alpha' } } }
}
test('custom branches preserve field repetitions, option order and canonical state', async () => {
  const { strategy } = await load(manifest(branch()))
  const plan = new DecisionRegistry().register('fixture', strategy).prepare(request)
  const prompt = (plan.calls[0]!.body.prompt as number[][])[0]!
  const text = String.fromCodePoint(...prompt)
  expect(text).toBe(
    'START{"a":"x","z":1}|["Choose {id}"]|Choose {id}|[{"answer":"b","description":"Beta","label":"X"},{"answer":"a","description":"Alpha","label":"Y"}]|Choose {id}|[{"answer":"b","description":"Beta","label":"X"},{"answer":"a","description":"Alpha","label":"Y"}]END'
  )
  const scored = plan.score([
    {
      choices: [
        { prompt_token_ids: prompt, logprobs: { top_logprobs: [{ 'token_id:88': 0, 'token_id:89': Math.log(3) }] } }
      ]
    }
  ])
  expect(scored.answers.q).toMatchObject({
    choice: 'a',
    probabilities: { b: expect.closeTo(0.25, 12), a: expect.closeTo(0.75, 12) }
  })
})
test('weighted custom boolean uses supplied weights, clamp and temperature', async () => {
  const readout = branch()
  readout.boolean = { ...rule('uvw'), weights: [0.1, 0.4, 0.8], clamp: [0.2, 0.7] }
  const { strategy } = await load({ ...manifest(readout), temperature: 2 })
  const plan = new DecisionRegistry()
    .register('fixture', strategy)
    .prepare({ ...request, questions: { q: { type: 'boolean', instructions: 'Test' } } })
  const prompt = (plan.calls[0]!.body.prompt as number[][])[0]!
  const { answers } = plan.score([
    {
      choices: [
        {
          prompt_token_ids: prompt,
          logprobs: { top_logprobs: [{ 'token_id:117': -100, 'token_id:118': -100, 'token_id:119': 0 }] }
        }
      ]
    }
  ])
  expect(answers.q).toMatchObject({
    probability: expect.closeTo(Math.sqrt(0.7) / (Math.sqrt(0.3) + Math.sqrt(0.7)), 12)
  })
})
test('custom marker, symbols and one pass templates build joint readout', async () => {
  const { strategy } = await load(manifest(markers()))
  const plan = new DecisionRegistry().register('fixture', strategy).prepare(request)
  const body = plan.calls[0]!.body as any
  const text = body.token_ids.map((id: number) => (id === 500 ? '<pick>' : String.fromCodePoint(id))).join('')
  expect(text).toBe(
    'START{\n  "z": 1,\n  "a": "x"\n}\nCUSTOM\nChoose {id}: q\nBeta/b/X\nAlpha/a/YMIDDLE{\n    "q": "<pick>"\n}END'
  )
  const position = body.token_ids.indexOf(500) - 1
  expect(body.sampling_params.prompt_logprob_start).toBe(position)
  expect(body.sampling_params.prompt_logprob_token_ids[0]).toEqual([88, 89])
  expect(() => strategy.prepare({ ...request, state: '<pick>' })).toThrow()
  expect(() =>
    strategy.prepare({
      ...request,
      questions: Object.fromEntries(Array.from({ length: 17 }, (_, i) => ['q' + i, request.questions.q!]))
    })
  ).toThrow()
})
test('long score switches codebook, boolean is false then true, and option cap rejects', async () => {
  const { strategy } = await load(manifest(branch()))
  const plan = strategy.prepare({
    ...request,
    questions: { q: { type: 'score', criteria: ['a', 'b', 'c'] }, bool: { type: 'boolean', instructions: 'Bool' } }
  })
  expect(plan.calls[0]!.body.logprob_token_ids).toEqual([65, 66, 67, 102, 116])
  expect(() =>
    strategy.prepare({
      ...request,
      questions: { q: { type: 'choice', criteria: Object.fromEntries(Array.from({ length: 51 }, (_, i) => [i, 'x'])) } }
    })
  ).toThrow()
})
test.each([
  (s: any) => {
    s.extra = 1
  },
  (s: any) => {
    s.model = ' bad'
  },
  (s: any) => {
    s.assets.extra = hash(asset)
  },
  (s: any) => {
    s.assets['tokenizer.json'] = 'A'.repeat(64)
  },
  (s: any) => {
    s.temperature = 0
  },
  (s: any) => {
    s.readout.choice.extra = true
  },
  (s: any) => {
    s.readout.choice.fields[0] = 'eval'
  },
  (s: any) => {
    s.readout.choice.parts.pop()
  },
  (s: any) => {
    s.readout.choice.symbols = 'XX'
  },
  (s: any) => {
    s.readout.choice.weights = [0, 1]
  },
  (s: any) => {
    s.readout.boolean.weights = [0, 1]
    s.readout.boolean.clamp = [1, 0]
  },
  (s: any) => {
    s.readout.boolean.weights = [-1, 1]
    s.readout.boolean.clamp = [0.1, 0.9]
  },
  (s: any) => {
    s.readout.boolean.symbols = 'XYZ'
  }
])('rejects malformed branch manifest eagerly before tokenizer construction', async mutate => {
  const spec = manifest(branch())
  mutate(spec)
  const factory = jest.fn(() => encode)
  await expect(load(spec, factory)).rejects.toThrow()
  expect(factory).not.toHaveBeenCalled()
})
test.each(['{id}', '{id}: {instruction} {unknown}', '{id}: {instruction} {', '{id}: {instruction}}'])(
  'rejects malformed marker template %s',
  async question => {
    await expect(load(manifest({ ...markers(), question }))).rejects.toThrow()
  }
)
test('rejects tokenizer ambiguity and overlong prompts without truncation', async () => {
  await expect(load(manifest(markers()), () => () => [1])).rejects.toThrow()
  const { strategy } = await load({ ...manifest(branch()), maxLength: 2 })
  expect(() => strategy.prepare(request)).toThrow()
  const bad = await load(manifest(branch()), () => () => [1])
  expect(() => bad.strategy.prepare(request)).toThrow()
})

test('rejects unsupported request manipulation and invalid standard questions', async () => {
  const { strategy } = await load(manifest(branch()))
  expect(() => strategy.prepare({ ...request, prompt: 'override' } as any)).toThrow()
  expect(() => strategy.prepare({ ...request, state: null })).toThrow()
  expect(() => strategy.prepare({ ...request, questions: { q: { type: 'boolean', instructions: 'Bool', criteria: ['no', 'yes'] } } } as any)).toThrow()
  expect(() => strategy.prepare({ ...request, questions: { q: { type: 'choice', criteria: { only: 'one' } } } })).toThrow()
})

test('branch boolean options use No/Yes and both modes reject more than 16 questions', async () => {
  const { strategy } = await load(manifest(branch()))
  const bool = { type: 'boolean' as const, instructions: 'Bool' }
  const plan = strategy.prepare({ ...request, questions: { q: bool } })
  const prompt = (plan.calls[0]!.body.prompt as number[][])[0]!
  expect(String.fromCodePoint(...prompt)).toContain('[{"answer":"no","description":"No","label":"f"},{"answer":"yes","description":"Yes","label":"t"}]')
  expect(() => strategy.prepare({ ...request, questions: Object.fromEntries(Array.from({ length: 17 }, (_, i) => ['q' + i, bool])) })).toThrow()
})
test('v2 rejects duplicate JSON keys including escaped spellings before tokenizer construction', async () => {
  const raw = JSON.stringify(manifest(branch())).replace('"version":2', '"version":2,"vers\\u0069on":2')
  const bytes = new TextEncoder().encode(raw)
  const factory = jest.fn(() => encode)
  await expect(loadDecisionBundle({ 'decision.json': bytes }, hash(bytes), factory)).rejects.toThrow('Duplicate')
  expect(factory).not.toHaveBeenCalled()
})
