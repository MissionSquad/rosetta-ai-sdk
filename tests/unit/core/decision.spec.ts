import { createServer } from 'http'
import { AddressInfo } from 'net'
import {
  RosettaAI,
  SystemOneMapper,
  CloudflareDecisionMapper,
  DecisionParams,
  ConfigurationError,
  MappingError,
  UnsupportedFeatureError,
  ProviderAPIError,
  CustomProviderConfig
} from '../../../src'

const request: DecisionParams = {
  provider: 'test-decision',
  state: { ticket: 'Server down' },
  instructions: 'Triage',
  questions: {
    urgent: { type: 'boolean', instructions: 'Is it urgent?' },
    team: { type: 'choice', instructions: 'Which team?', criteria: { dev: 'Bugs', sales: 'Sales' } },
    impact: { type: 'score', instructions: 'Rate impact.', criteria: ['Low', 'High'] }
  }
}
const answers = {
  urgent: { type: 'noul', noul: 0.97 },
  team: { type: 'choice', choice: 'dev', probabilities: { dev: 0.9, sales: 0.1 }, confidence: 0.55 },
  impact: { type: 'score', score: 0.8, probabilities: { '0': 0.2, '1': 0.8 }, legend: { '0': 'Low', '1': 'High' } }
}
const success = { answers, usage: { input_tokens: 37, output_tokens: 0 } }
const finish = jest.fn(async () => undefined)
const admit = jest.fn(async () => ({ finish }))
const received = jest.fn()
let reply: unknown
let status: number
let baseURL: string
const server = createServer(async (req, res) => {
  let body = ''
  for await (const chunk of req) body += chunk
  received(req.url, req.headers.authorization, JSON.parse(body))
  res.writeHead(status, { 'x-request-id': 'req-1', location: baseURL + '/elsewhere' })
  res.end(JSON.stringify(reply))
})
beforeAll(async () => {
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  baseURL = 'http://127.0.0.1:' + (server.address() as AddressInfo).port
})
afterAll(async () => {
  await new Promise<void>(resolve => server.close(() => resolve()))
})
beforeEach(() => {
  jest.clearAllMocks()
  reply = success
  status = 200
})

function client(overrides: Partial<CustomProviderConfig> = {}) {
  return new RosettaAI({
    inferenceLifecycle: { admit },
    customProviders: [
      {
        providerKey: request.provider,
        baseURL: baseURL + '/v1/',
        apiKey: 'fixture',
        defaultModel: 'test',
        mapper: SystemOneMapper,
        supportedFeatures: ['decide'],
        ...overrides
      }
    ]
  })
}

it.each(['nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4', 'Cloudflare/clef-flash', 'Cloudflare/clef-2'])(
  'executes all three questions in one SystemOne request for %s',
  async model => {
    const result = await client().decide({ ...request, model })
    expect(received).toHaveBeenCalledWith('/v1/systemone', 'Bearer fixture', {
      state: request.state,
      instructions: 'Triage',
      model,
      questions: { ...request.questions, urgent: { type: 'noul', instructions: 'Is it urgent?' } }
    })
    expect(result.answers).toEqual({ ...answers, urgent: { type: 'boolean', probability: 0.97 } })
    expect(admit).toHaveBeenCalledWith({ provider: request.provider, operation: 'decide', model })
    expect(finish).toHaveBeenCalledWith({
      status: 'completed',
      dispatched: true,
      usageComplete: true,
      providerRequestId: 'req-1',
      usage: { promptTokens: 37, completionTokens: 0, totalTokens: 37 }
    })
  }
)

it.each(['clef-flash', 'clef-2'])('uses the Workers AI route and short selector for %s', async name => {
  reply = { success: true, result: { answers } }
  const model = '@cf/cloudflare/' + name
  const result = await client({
    mapper: CloudflareDecisionMapper,
    baseURL: baseURL + '/accounts/123',
    defaultModel: model
  }).decide({ ...request, state: 'Server down' })
  expect(received).toHaveBeenCalledWith(
    '/accounts/123/ai/run/' + model,
    'Bearer fixture',
    expect.objectContaining({ model: name, state: 'Server down' })
  )
  expect(result.model).toBe(model)
  expect(result.usage).toBeUndefined()
  expect(finish).toHaveBeenCalledWith(expect.objectContaining({ usageComplete: false }))
})

it('accepts independent four-decimal rounding across 512 options but rejects excess drift', async () => {
  const keys = Array.from({ length: 512 }, (_, i) => String(i))
  const criteria = Object.fromEntries(keys.map(key => [key, 'Option ' + key]))
  const questions = { team: { type: 'choice' as const, criteria } }
  // A uniform 1/512 rounds to 0.002 per option, summing to 1.024.
  const probabilities = Object.fromEntries(keys.map(key => [key, 0.002]))
  reply = { answers: { team: { choice: '0', probabilities } } }
  const sdk = client()
  await expect(sdk.decide({ ...request, questions })).resolves.toMatchObject({ answers: { team: { choice: '0' } } })
  probabilities['0'] = 0.004
  await expect(sdk.decide({ ...request, questions })).rejects.toThrow(MappingError)
})

it('reports uncloneable questions as configuration errors before admission', async () => {
  const sdk = client()
  for (const value of [Symbol('bad'), () => 'bad']) {
    const questions = { urgent: { type: 'boolean' as const, instructions: (value as unknown) as string } }
    await expect(sdk.decide({ ...request, questions })).rejects.toThrow(ConfigurationError)
  }
  expect(admit).not.toHaveBeenCalled()
  expect(received).not.toHaveBeenCalled()
})

it('rejects invalid questions and unsupported features before admission', async () => {
  await expect(client().decide({ ...request, questions: {} })).rejects.toThrow(ConfigurationError)
  await expect(
    client().decide({ ...request, questions: { a: { type: 'score', criteria: ['only'] } } })
  ).rejects.toThrow(ConfigurationError)
  await expect(client({ supportedFeatures: [] }).decide(request)).rejects.toThrow(UnsupportedFeatureError)
  expect(admit).not.toHaveBeenCalled()
  expect(received).not.toHaveBeenCalled()
})

it.each([
  { urgent: { noul: 2 } },
  { team: { ...answers.team, choice: 'unknown' } },
  { team: { ...answers.team, probabilities: { dev: 0, sales: 0 } } },
  { impact: { ...answers.impact, score: 2 } },
  { impact: undefined }
])('retains usage on invalid answers %#', async change => {
  reply = { ...success, answers: { ...answers, ...change } }
  await expect(client().decide(request)).rejects.toThrow(MappingError)
  expect(finish).toHaveBeenCalledWith(expect.objectContaining({ status: 'failed', usageComplete: true }))
})

it.each([307, 401, 500])('rejects HTTP %s without following redirects or exposing state', async code => {
  status = code
  reply = { error: 'private' }
  const error = await client()
    .decide(request)
    .catch(e => e)
  expect(error).toBeInstanceOf(ProviderAPIError)
  expect(error.message).not.toContain('private')
  expect(received).toHaveBeenCalledTimes(1)
})

it('honors cancellation during admission', async () => {
  const controller = new AbortController()
  admit.mockImplementationOnce(async () => {
    controller.abort()
    return { finish }
  })
  await expect(client().decide({ ...request, signal: controller.signal })).rejects.toMatchObject({ name: 'AbortError' })
  expect(received).not.toHaveBeenCalled()
  expect(finish).toHaveBeenCalledWith(expect.objectContaining({ status: 'cancelled', dispatched: false }))
})

it('does not settle inconsistent counts as final usage', async () => {
  reply = { answers, usage: { prompt_tokens: 5, completion_tokens: 0, total_tokens: 6 } }
  const result = await client().decide(request)
  expect(result.usage).toMatchObject({ promptTokens: 5, completionTokens: 0, incomplete: true })
  expect(finish).toHaveBeenCalledWith(expect.objectContaining({ usageComplete: false }))
})

it('rejects invalid state before dispatch and honors denied admission', async () => {
  const sdk = client()
  await expect(sdk.decide({ ...request, state: { invalid: NaN } })).rejects.toThrow(ConfigurationError)
  expect(admit).not.toHaveBeenCalled()
  const denied = new Error('limit reached')
  admit.mockRejectedValueOnce(denied)
  await expect(sdk.decide(request)).rejects.toBe(denied)
  expect(received).not.toHaveBeenCalled()
  expect(finish).not.toHaveBeenCalled()
})

it('rejects Workers AI errors even on HTTP success', async () => {
  reply = { success: false, result: success }
  const sdk = client({ mapper: CloudflareDecisionMapper, defaultModel: '@cf/cloudflare/clef-2' })
  await expect(sdk.decide(request)).rejects.toThrow(ProviderAPIError)
})

it.each(['team', 'impact'])('requires Workers AI instructions for %s before admission', async id => {
  const questions = structuredClone(request.questions)
  delete questions[id]!.instructions
  const sdk = client({ mapper: CloudflareDecisionMapper, defaultModel: '@cf/cloudflare/clef-2' })
  await expect(sdk.decide({ ...request, questions })).rejects.toThrow(ConfigurationError)
  expect(admit).not.toHaveBeenCalled()
  expect(received).not.toHaveBeenCalled()
  await expect(client().decide({ ...request, questions })).resolves.toHaveProperty('answers')
})

it('releases the caller signal after a successful decision', async () => {
  const { signal } = new AbortController()
  const remove = jest.spyOn(signal, 'removeEventListener')
  await expect(client().decide({ ...request, signal })).resolves.toHaveProperty('answers')
  expect(remove).toHaveBeenCalledWith('abort', expect.any(Function))
})

it('propagates caller cancellation after dispatch and removes its listener', async () => {
  const controller = new AbortController()
  const remove = jest.spyOn(controller.signal, 'removeEventListener')
  received.mockImplementationOnce(() => controller.abort())
  await expect(client().decide({ ...request, signal: controller.signal })).rejects.toMatchObject({ name: 'AbortError' })
  expect(finish).toHaveBeenCalledWith(expect.objectContaining({ status: 'cancelled', dispatched: true }))
  expect(remove).toHaveBeenCalledWith('abort', expect.any(Function))
})

describe('Google Gemini Decisions API', () => {
  const google = 'google'
  const endpoint = 'https://generativelanguage.googleapis.com/v1beta/decisions'
  function gemini() {
    return new RosettaAI({
      googleApiKey: 'fixture-only',
      defaultModels: { google: 'gemini-decision-2' },
      inferenceLifecycle: { admit }
    })
  }

  function redirectFixture() {
    const transport = globalThis.fetch
    return jest.spyOn(globalThis, 'fetch').mockImplementation((url, init) => {
      if (url !== endpoint) throw new Error('Unexpected endpoint')
      return transport(baseURL + '/v1beta/decisions', init)
    })
  }
  afterEach(() => jest.restoreAllMocks())

  it.each(['gemini-decision-1', 'gemini-decision-2'])(
    'maps %s text, shared instructions, all three answers and usage',
    async model => {
      const fetchSpy = redirectFixture()
      reply = {
        answers: {
          urgent: { type: 'noul', noul: 0.99, confidence: 0.99 },
          team: answers.team,
          impact: { type: 'score', score: 1.12, confidence: 0.73, probabilities: { 0: 0.03, 1: 0.83, 2: 0.15 } }
        },
        usage: { total_input_tokens: 37, total_output_tokens: 0, total_tokens: 37 }
      }
      const result = await gemini().decide({
        ...request,
        provider: google,
        model,
        state: 'Service unavailable',
        questions: {
          ...request.questions,
          impact: { type: 'score', instructions: 'Rate severity.', criteria: ['Low', 'Medium', 'High'] }
        }
      })
      expect(fetchSpy).toHaveBeenCalledWith(
        endpoint,
        expect.objectContaining({
          method: 'POST',
          redirect: 'error',
          headers: { 'Content-Type': 'application/json', 'x-goog-api-key': 'fixture-only' }
        })
      )
      expect(received).toHaveBeenCalledWith('/v1beta/decisions', undefined, {
        input: 'Service unavailable',
        model,
        questions: {
          urgent: { type: 'noul', instructions: 'Triage\n\nIs it urgent?' },
          team: { ...request.questions.team, instructions: 'Triage\n\nWhich team?' },
          impact: { type: 'score', instructions: 'Triage\n\nRate severity.', criteria: ['Low', 'Medium', 'High'] }
        }
      })
      expect(result.answers.urgent).toEqual({ type: 'boolean', probability: 0.99, confidence: 0.99 })
      expect(result.answers.impact).toMatchObject({
        score: 1.12,
        confidence: 0.73,
        legend: { 0: 'Low', 1: 'Medium', 2: 'High' }
      })
      expect(result.answers.team).toEqual(answers.team)
      expect(admit).toHaveBeenCalledWith({ operation: 'decide', provider: google, model })
      expect(finish).toHaveBeenCalledWith(
        expect.objectContaining({
          usageComplete: true,
          usage: { promptTokens: 37, completionTokens: 0, totalTokens: 37 }
        })
      )
    }
  )

  it('allows empty descriptions for self-explanatory choices only on Google', async () => {
    redirectFixture()
    const criteria = { dev: '', sales: '' }
    const questions: DecisionParams['questions'] = {
      team: { type: 'choice', instructions: 'Which team?', criteria }
    }
    reply = { answers: { team: answers.team } }
    await expect(gemini().decide({ provider: google, state: 'Help', questions })).resolves.toMatchObject(reply)
    expect(received).toHaveBeenCalledWith('/v1beta/decisions', undefined, expect.objectContaining({ questions }))
    await expect(client().decide({ ...request, questions })).rejects.toThrow(ConfigurationError)
    await expect(
      client({ mapper: CloudflareDecisionMapper, defaultModel: '@cf/cloudflare/clef-2' }).decide({
        ...request,
        questions
      })
    ).rejects.toThrow(ConfigurationError)
    expect(admit).toHaveBeenCalledTimes(1)
  })

  it('allows rounded boundary values only in the direction of missing probability mass', async () => {
    redirectFixture()
    const sdk = gemini()
    const run = (values: number[]) => {
      const probabilities = Object.fromEntries(values.entries())
      const criteria = Object.fromEntries(values.map((_, i) => [i, 'Option ' + i]))
      reply = { answers: { team: { type: 'choice', choice: '0', probabilities } } }
      return sdk.decide({
        provider: google,
        state: 'Help',
        questions: { team: { type: 'choice', instructions: 'Which team?', criteria } }
      })
    }
    await expect(run([0.99, 0, 0])).resolves.toHaveProperty('answers.team.choice', '0')
    await expect(run([1, 0, 0])).resolves.toHaveProperty('answers.team.choice', '0')
    await expect(run([1, 0.02, 0, 0, 0])).rejects.toThrow(MappingError)
    await expect(run(Array(255).fill(0))).rejects.toThrow(MappingError)
  })

  it.each([0, 1])('accepts probability %s on Decision 2 and keeps JSON as text', async value => {
    redirectFixture()
    const state = [{ type: 'video', uri: 'https://example.invalid/video' }]
    reply = { answers: { ...answers, urgent: { type: 'noul', noul: value } } }
    const result = await gemini().decide({ ...request, provider: google, state, instructions: undefined })
    expect(received).toHaveBeenCalledWith(
      '/v1beta/decisions',
      undefined,
      expect.objectContaining({
        input: JSON.stringify(state),
        model: 'gemini-decision-2'
      })
    )
    expect(result.answers.urgent).toEqual({ type: 'boolean', probability: value })
    expect(result.usage).toBeUndefined()
    expect(finish).toHaveBeenCalledWith(expect.objectContaining({ usageComplete: false }))
  })

  it('rejects incompatible models, missing instructions, and out-of-range schemas before admission', async () => {
    const spy = redirectFixture()
    const sdk = gemini()
    const params = { ...request, provider: google }
    await expect(sdk.decide({ ...params, model: 'gemini-2.5-flash' })).rejects.toThrow(ConfigurationError)
    for (const questions of [
      { ['x'.repeat(65)]: request.questions.urgent! },
      { key: { type: 'score', criteria: ['low', 'high'] } },
      { key: { type: 'choice', instructions: 'Which?', criteria: { 'bad ': 'Bad', good: 'Good' } } },
      { key: { type: 'score', instructions: 'Rate', criteria: Array(256).fill('level') } },
      Object.fromEntries(Array.from({ length: 1001 }, (_, i) => [String(i), request.questions.urgent]))
    ]) {
      await expect(sdk.decide({ ...params, questions: questions as DecisionParams['questions'] })).rejects.toThrow(
        ConfigurationError
      )
    }
    expect(spy).not.toHaveBeenCalled()
    expect(admit).not.toHaveBeenCalled()
  })

  it('does not send Vertex workloads to the Developer API', async () => {
    const spy = redirectFixture()
    const sdk = new RosettaAI({
      googleApiKey: 'fixture-only',
      providerOptions: {
        google: {
          googleVertexAI: true,
          googleVertexAIProject: 'fixture',
          googleVertexAILocation: 'us-central1'
        }
      }
    })
    await expect(sdk.decide({ ...request, provider: google, model: 'gemini-decision-2' })).rejects.toThrow(
      UnsupportedFeatureError
    )
    expect(spy).not.toHaveBeenCalled()
  })

  it('normalizes model-list names, rejects invalid answers and preserves contradictory usage as incomplete', async () => {
    redirectFixture()
    reply = {
      answers: { ...answers, team: { ...answers.team, probabilities: { dev: 0.3, sales: 0.2 } } },
      usage: { total_input_tokens: 11, total_output_tokens: 0, total_tokens: 10 }
    }
    await expect(gemini().decide({ ...request, provider: google, model: 'models/gemini-decision-2' })).rejects.toThrow(
      MappingError
    )
    expect(received).toHaveBeenCalledWith(
      '/v1beta/decisions',
      undefined,
      expect.objectContaining({ model: 'gemini-decision-2' })
    )
    expect(finish).toHaveBeenCalledWith(expect.objectContaining({ status: 'failed', usageComplete: false }))
  })
})
