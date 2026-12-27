import { createHash, webcrypto } from 'node:crypto'
import { DecisionInput, DecisionRegistry, loadDecisionBundle, nextTokenStrategy, RosettaAI } from '../../../src'
import { denseStrategy } from '../../../src/decisions/tokens'

if (!globalThis.crypto?.subtle) Object.defineProperty(globalThis, 'crypto', { value: webcrypto })
const encode = (s: string) => Array.from(s, (c) => c.codePointAt(0)!)
const request: DecisionInput = {
  model: 'fixture',
  provider: 'test-strategy',
  instructions: 'Assess',
  state: { b: 0.000001, a: 2 },
  questions: {
    ok: { type: 'boolean', instructions: 'OK?' },
    kind: { type: 'choice', criteria: { z: 'first', a: 'second' } },
    level: { type: 'score', criteria: ['low', 'high'] }
  }
}
const config = { temperature: 1, maxLength: 8192 }
const registry = () => new DecisionRegistry().register('fixture', nextTokenStrategy(encode))
function result(body: any) {
  return {
    model: 'fixture',
    choices: body.prompt.map((tokens: number[]) => ({
      prompt_token_ids: tokens,
      logprobs: { top_logprobs: [{ 'token_id:65': 0, 'token_id:66': Math.log(3) }] }
    }))
  }
}
test('generic fixture scores all types through decide using only injected transport', async () => {
  const transport = jest.fn(async ({ body }) => result(body))
  const api = new RosettaAI({
    customProviders: [
      {
        providerKey: 'test-strategy',
        mapper: registry().mapper(transport),
        supportedFeatures: ['decide'],
        apiKey: 'fixture',
        baseURL: 'https://example.invalid'
      }
    ]
  })
  const output = await api.decide(request)
  expect(output.answers.ok).toMatchObject({
    type: 'boolean',
    probability: expect.closeTo(0.75, 12),
    confidence: expect.closeTo(0.75, 12)
  })
  expect(output.answers.kind).toMatchObject({
    type: 'choice',
    choice: 'a',
    probabilities: { z: expect.closeTo(0.25, 12), a: expect.closeTo(0.75, 12) }
  })
  expect(output.answers.level).toMatchObject({ score: expect.closeTo(0.75, 12) })
  expect(transport).toHaveBeenCalledTimes(1)
  expect(String.fromCharCode(...transport.mock.calls[0]![0].body.prompt[0])).toContain('Assess\n\nOK?')
  expect(request.questions.ok!.instructions).toBe('OK?')
})
test('custom builder and dispatch grouping, duplicate and missing models', () => {
  const r = new DecisionRegistry().register(
    'fixture',
    nextTokenStrategy(encode, (_, id) => ({ text: id, symbols: ['A', 'B'] }))
  )
  const plan = r.prepare({
    ...request,
    questions: Object.fromEntries(Array.from({ length: 9 }, (_, i) => ['q' + i, request.questions.ok!]))
  })
  expect(plan.calls.map((c) => (c.body.prompt as number[][]).length)).toEqual([8, 1])
  expect(plan.calls[0]!.body).toMatchObject({ logprob_token_ids: [65, 66] })
  expect(Object.keys(plan.score(plan.calls.map((c) => result(c.body))).answers)).toHaveLength(9)
  expect(() => r.register('fixture', nextTokenStrategy(encode))).toThrow()
  expect(() => r.prepare({ ...request, model: 'unknown' })).toThrow()
  expect(() => registry().prepare({ ...request, signal: AbortSignal.abort() })).toThrow()
})
test('rejects rewritten prompts, missing candidates, wrong model, ambiguous labels or excessive length', () => {
  const plan = registry().prepare(request)
  const raw = result(plan.calls[0]!.body)
  expect(() => plan.score([{ ...raw, model: 'other' }])).toThrow()
  raw.choices[0].logprobs.top_logprobs = [{}]
  expect(() => plan.score([raw])).toThrow()
  const wrong = result(plan.calls[0]!.body)
  wrong.choices[1].prompt_token_ids = []
  expect(() => plan.score([wrong])).toThrow()
  expect(() => nextTokenStrategy(encode, () => ({ text: 'a', symbols: ['A', 'A'] })).prepare(request)).toThrow()
  expect(() => nextTokenStrategy(encode, undefined, { maxLength: 4 }).prepare(request)).toThrow()
})
test('LG inserts sorted JSON, repeats question and scores nine bins', () => {
  const strategy = denseStrategy({ ...config, strategy: 'lg', frames: { boolean: ['', '', '', '', ''] } }, encode)
  const plan = strategy.prepare({ ...request, questions: { ok: request.questions.ok! } })
  const prompt = (plan.calls[0]!.body.prompt as number[][])[0]!
  expect(String.fromCharCode(...prompt)).toBe('["OK?"]{"a":2,"b":1e-06}OK?OK?')
  const row = Object.fromEntries(encode('123456789').map((i) => ['token_id:' + i, i === 57 ? 0 : -100]))
  expect(
    plan.score([{ choices: [{ prompt_token_ids: prompt, logprobs: { top_logprobs: [row] } }] }]).answers.ok
  ).toMatchObject({ probability: 0.99 })
})
test('Intern reads little-endian matrix at marker positions and rejects malformed payload', () => {
  const strategy = denseStrategy(
    { ...config, strategy: 'intern', frames: { marker: ['<decision>'], binary: ['no', 'yes'], joint: ['', '', ''] } },
    (s) => s.split(/(<decision>)/).flatMap((x) => (x === '<decision>' ? [248077] : encode(x)))
  )
  const plan = strategy.prepare(request)
  const { token_ids, sampling_params } = plan.calls[0]!.body as any
  const rows = sampling_params.prompt_logprob_token_ids
  const header = Buffer.from("{'descr': '<f4', 'fortran_order': False, 'shape': (" + rows.length + ', 2), }\n')
  const prefix = Buffer.from('934e554d505901000000', 'hex')
  prefix.writeUInt16LE(header.length, 8)
  const raw = Buffer.alloc(rows.length * 8)
  const positions = rows.flatMap((x: number[], i: number) => (x.length ? [i] : []))
  expect(positions).toHaveLength(3)
  raw.writeFloatLE(3, positions[1] * 8 + 4)
  const data = {
    prompt_token_ids: token_ids,
    prompt_token_id_logprobs: Buffer.concat([prefix, header, raw]).toString('base64')
  }
  const answers = plan.score([data]).answers
  expect(answers.kind).toMatchObject({ choice: 'a' })
  expect(answers.ok).toMatchObject({ probability: 0.5 })
  expect(() => plan.score([{ ...data, prompt_token_id_logprobs: 'AAAA' }])).toThrow()
  expect(() => strategy.prepare({ ...request, state: '<decision>' })).toThrow()
})
test('validates manifest and asset digests before instantiating a tokenizer', async () => {
  const hash = (s: Uint8Array) => createHash('sha256').update(s).digest('hex')
  const asset = new TextEncoder().encode('{}')
  const spec = (strategy: string) =>
    new TextEncoder().encode(
      JSON.stringify({
        ...config,
        version: 1,
        model: 'fixture',
        strategy,
        assets: { 'tokenizer.json': hash(asset), 'tokenizer_config.json': hash(asset) },
        frames: {}
      })
    )
  const factory = jest.fn(() => encode)
  const raw = spec('generic')
  const bundle = { 'decision.json': raw, 'tokenizer.json': asset, 'tokenizer_config.json': asset }
  await expect(loadDecisionBundle(bundle, hash(asset), factory)).rejects.toThrow()
  await expect(loadDecisionBundle({ ...bundle, 'tokenizer.json': raw }, hash(raw), factory)).rejects.toThrow()
  expect(factory).not.toHaveBeenCalled()
  expect((await loadDecisionBundle(bundle, hash(raw), factory)).model).toBe('fixture')
  const bad = spec('unknown')
  await expect(loadDecisionBundle({ 'decision.json': bad }, hash(bad), factory)).rejects.toThrow()
  const clef = spec('clef')
  const { strategy } = await loadDecisionBundle({ 'decision.json': clef }, hash(clef))
  const plan = new DecisionRegistry().register('fixture', strategy).prepare(request)
  expect(plan.calls[0]).toMatchObject({
    path: '/v1/systemone',
    body: { questions: { ok: { type: 'noul', instructions: 'Assess\n\nOK?' } } }
  })
  expect(plan.calls[0]!.body).not.toHaveProperty('instructions')
  expect(() => plan.score([{ usage: { output_tokens: 1 }, answers: {} }])).toThrow()
})

test('reports provider usage even on invalid answers, and never dispatches cancelled work', async () => {
  const finish = jest.fn(async () => undefined)
  const transport = jest.fn(async () => ({
    usage: { prompt_tokens: 12, completion_tokens: 1, total_tokens: 13 },
    choices: []
  }))
  const api = new RosettaAI({
    inferenceLifecycle: { admit: async () => ({ finish }) },
    customProviders: [
      {
        providerKey: 'test-strategy',
        mapper: registry().mapper(transport),
        supportedFeatures: ['decide'],
        apiKey: 'fixture',
        baseURL: 'https://example.invalid'
      }
    ]
  })
  await expect(api.decide(request)).rejects.toThrow()
  expect(finish).toHaveBeenCalledWith(
    expect.objectContaining({
      status: 'failed',
      usageComplete: true,
      usage: { promptTokens: 12, completionTokens: 1, totalTokens: 13 }
    })
  )
  await expect(api.decide({ ...request, signal: AbortSignal.abort() })).rejects.toThrow()
  expect(transport).toHaveBeenCalledTimes(1)
})
test('a registered application strategy owns its scoring logic and receives an isolated request', () => {
  const questions = { ...request.questions }
  const input = { ...request, questions }
  const strategy = { prepare: jest.fn(() => ({ calls: [], score: () => ({ answers: {} }) })) }
  const r = new DecisionRegistry().register('fixture', strategy)
  r.prepare(input)
  expect(strategy.prepare).toHaveBeenCalledWith(
    expect.objectContaining({
      questions: expect.objectContaining({ ok: { type: 'boolean', instructions: 'Assess\n\nOK?' } })
    })
  )
  expect(questions.ok!.instructions).toBe('OK?')
  expect(() => r.prepare({ ...input, state: { value: NaN } })).toThrow()
})

test.each(['failure', 'abort', 'partial'] as const)('keeps observed usage on %s across dispatches', async (mode) => {
  const finish = jest.fn(async () => undefined)
  const controller = new AbortController()
  let count = 0
  const mapper = registry().mapper(async ({ body }) => {
    count++
    if (count === 2 && mode === 'failure') throw Error('worker unavailable')
    if (mode === 'abort') controller.abort()
    return { ...result(body), usage: count === 1 ? { prompt_tokens: 7, completion_tokens: 1 } : { prompt_tokens: 5 } }
  })
  const api = new RosettaAI({
    inferenceLifecycle: { admit: async () => ({ finish }) },
    customProviders: [
      {
        providerKey: 'test-strategy',
        mapper,
        supportedFeatures: ['decide'],
        apiKey: 'fixture',
        baseURL: 'https://example.invalid'
      }
    ]
  })
  const run = api.decide({
    ...request,
    signal: controller.signal,
    questions: Object.fromEntries(Array.from({ length: 9 }, (_, i) => ['k' + i, request.questions.ok!]))
  })
  if (mode === 'partial') await run
  else await expect(run).rejects.toThrow()
  expect(finish).toHaveBeenCalledWith(
    expect.objectContaining({
      usageComplete: false,
      usage: expect.objectContaining({ promptTokens: mode === 'partial' ? 12 : 7, completionTokens: 1 })
    })
  )
  expect(count).toBe(mode === 'abort' ? 1 : 2)
})
test('canonical state preserves empty array slots as null', () => {
  const strategy = denseStrategy({ ...config, strategy: 'lg', frames: { boolean: ['', '', '', '', ''] } }, encode)
  const state = [1, 2, 3]
  delete state[1]
  const { calls } = strategy.prepare({ ...request, questions: { ok: request.questions.ok! }, state })
  const prompt = (calls[0]!.body.prompt as number[][])[0]!
  expect(String.fromCharCode(...prompt)).toContain('[1,null,3]')
})
