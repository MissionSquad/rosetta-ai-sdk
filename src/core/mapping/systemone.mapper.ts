import { ConfigurationError, MappingError, ProviderAPIError } from '../../errors'
import {
  CustomProviderConfig,
  DecisionAnswer,
  DecisionParams,
  DecisionQuestion,
  DecisionResult,
  ProviderUsageObserver
} from '../../types'
import { IProviderMapper } from './base.mapper'
import { mapReportedModel, mapTokenUsage } from './common.utils'

type Request = DecisionParams & { model: string }
type Fields = Record<string, unknown>

function record(value: unknown): value is Fields {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function text(value: unknown): value is string {
  return typeof value === 'string' && !!value.trim()
}

function serializeQuestions(questions: Request['questions'], requireInstructions: boolean) {
  if (!record(questions) || !Object.keys(questions).length)
    throw new ConfigurationError('Decision questions are required.')
  return Object.fromEntries(
    Object.entries(questions).map(([id, question]) => {
      if (!text(id) || !record(question) || (question.instructions !== undefined && !text(question.instructions))) {
        throw new ConfigurationError('Invalid question ID or instructions.')
      }
      const { type, instructions } = question
      if (requireInstructions && !text(instructions)) {
        throw new ConfigurationError('Workers AI requires instructions for every decision question.')
      }
      if (type === 'boolean' && text(instructions)) return [id, { type: 'noul', instructions }]
      if (
        type === 'choice' &&
        record(question.criteria) &&
        Object.keys(question.criteria).length >= 2 &&
        Object.entries(question.criteria).every(([key, value]) => text(key) && text(value))
      ) {
        return [id, { type, ...(instructions && { instructions }), criteria: question.criteria }]
      }
      if (
        type === 'score' &&
        Array.isArray(question.criteria) &&
        question.criteria.length >= 2 &&
        Array.from(question.criteria).every(text)
      ) {
        return [id, { type, ...(instructions && { instructions }), criteria: question.criteria }]
      }
      throw new ConfigurationError(
        'Expected a boolean question with instructions or at least two choice or score criteria.'
      )
    })
  )
}

function probability(value: unknown): value is number {
  return typeof value === 'number' && value >= 0 && value <= 1
}

function answerFor(question: DecisionQuestion, answer: unknown): DecisionAnswer {
  const invalid = new MappingError('Invalid SystemOne decision answer.')
  if (!record(answer)) throw invalid
  const expected = question.type === 'boolean' ? 'noul' : question.type
  if (answer.type !== undefined && answer.type !== expected) throw invalid
  if (question.type === 'boolean') {
    if (!probability(answer.noul)) throw invalid
    return { type: 'boolean', probability: answer.noul }
  }
  const { confidence, probabilities } = answer
  if (confidence !== undefined && !probability(confidence)) throw invalid
  const keys = Object.keys(question.criteria)
  if (
    !record(probabilities) ||
    Object.keys(probabilities).length !== keys.length ||
    !keys.every(key => Object.hasOwn(probabilities, key) && probability(probabilities[key]))
  )
    throw invalid
  const distribution = probabilities as Record<string, number>
  // Clef rounds each option to four decimal places independently.
  const total = Object.values(distribution).reduce((sum, value) => sum + value, 0)
  const roundingTolerance = keys.length * (0.00005 + Number.EPSILON)
  if (Math.abs(total - 1) > roundingTolerance) throw invalid
  if (question.type === 'choice') {
    if (!text(answer.choice) || !keys.includes(answer.choice)) throw invalid
    return { type: 'choice', choice: answer.choice, confidence, probabilities: distribution }
  }
  const { score } = answer
  if (typeof score !== 'number' || !Number.isFinite(score) || score < 0 || score > keys.length - 1) throw invalid
  return {
    type: 'score',
    score,
    confidence,
    probabilities: distribution,
    legend: Object.fromEntries(question.criteria.entries())
  }
}

abstract class DecisionMapper implements IProviderMapper {
  readonly provider: string
  readonly supportsInferenceLifecycle = true

  constructor(config: CustomProviderConfig) {
    this.provider = config.providerKey
  }

  protected abstract readonly requireInstructions: boolean
  protected abstract endpoint(base: string, model: string, apiKey?: string): { url: string; model: string }
  protected abstract unwrap(body: unknown): unknown

  async executeDecision(
    params: Request,
    apiKey: string | undefined,
    config: CustomProviderConfig,
    observer?: ProviderUsageObserver
  ): Promise<DecisionResult> {
    const { state, instructions, model, signal } = params
    if (!config.baseURL) throw new ConfigurationError('A decision provider base URL is required.')
    const endpoint = this.endpoint(config.baseURL.replace(/\/+$/, ''), model, apiKey)
    if (state === undefined || (instructions !== undefined && !text(instructions))) {
      throw new ConfigurationError('Invalid decision state or instructions.')
    }
    let questions: Request['questions']
    try {
      questions = structuredClone(params.questions)
    } catch {
      throw new ConfigurationError('Decision questions must contain only JSON-compatible values.')
    }
    const payload = {
      model: endpoint.model,
      state,
      ...(instructions && { instructions }),
      questions: serializeQuestions(questions, this.requireInstructions)
    }
    let body: string
    try {
      body = JSON.stringify(payload, (_, value) => {
        if (
          value === undefined ||
          typeof value === 'function' ||
          typeof value === 'symbol' ||
          (typeof value === 'number' && !Number.isFinite(value))
        )
          throw new Error()
        return value
      })
    } catch {
      throw new ConfigurationError('Decision state must be JSON serializable.')
    }
    await observer?.beforeDispatch()
    signal?.throwIfAborted()
    const timeout = AbortSignal.timeout(config.defaultTimeoutMs ?? 60000)
    // Node 20.0–20.2 lack AbortSignal.any. Keep cancellation active through body consumption.
    const controller = new AbortController()
    const cancel = () => controller.abort(signal?.reason)
    const expire = () => controller.abort(timeout.reason)
    signal?.addEventListener('abort', cancel, { once: true })
    timeout.addEventListener('abort', expire, { once: true })
    let data: unknown
    let providerRequestId: string | undefined
    try {
      observer?.markDispatched()
      const response = await fetch(endpoint.url, {
        method: 'POST',
        redirect: 'error',
        body,
        signal: controller.signal,
        headers: { 'Content-Type': 'application/json', ...(apiKey ? { Authorization: 'Bearer ' + apiKey } : {}) }
      })
      providerRequestId = response.headers.get('x-request-id') ?? response.headers.get('cf-ray') ?? undefined
      observer?.observeRequestId(providerRequestId)
      if (!response.ok) {
        await response.body?.cancel()
        throw new ProviderAPIError('Decision request failed.', this.provider, response.status)
      }
      data = this.unwrap(await response.json())
    } finally {
      signal?.removeEventListener('abort', cancel)
      timeout.removeEventListener('abort', expire)
    }
    observer?.transportComplete()
    if (!record(data)) throw new MappingError('Invalid decision response.', this.provider)
    const usage = mapTokenUsage(data.usage, 'systemone')
    observer?.observeUsage(usage, true)
    const answers = data.answers
    if (!record(answers) || Object.keys(answers).length !== Object.keys(questions).length) {
      throw new MappingError('Expected an answer for each decision question.', this.provider)
    }
    return {
      provider: this.provider,
      model: mapReportedModel(data.model) ?? model,
      usage,
      providerRequestId,
      answers: Object.fromEntries(
        Object.entries(questions).map(([id, question]) => [
          id,
          answerFor(question, Object.hasOwn(answers, id) ? answers[id] : undefined)
        ])
      )
    }
  }

  wrapProviderError(error: unknown) {
    const timedOut = error instanceof Error && error.name === 'TimeoutError'
    return new ProviderAPIError(timedOut ? 'Decision request timed out.' : 'Decision request failed.', this.provider)
  }
}

export class SystemOneMapper extends DecisionMapper {
  protected readonly requireInstructions = false

  protected endpoint(base: string, model: string) {
    return { url: base + '/systemone', model }
  }

  protected unwrap(body: unknown): unknown {
    return body
  }
}

/** Workers AI uses an account-scoped URL and wraps successful answers in result. */
export class CloudflareDecisionMapper extends DecisionMapper {
  protected readonly requireInstructions = true

  protected endpoint(base: string, model: string, apiKey?: string) {
    if (!apiKey) throw new ConfigurationError('A Workers AI token is required.')
    if (!/^@cf\/cloudflare\/[a-z0-9_-]+$/.test(model)) throw new ConfigurationError('Expected a Workers AI model ID.')
    return { url: base + '/ai/run/' + model, model: model.slice('@cf/cloudflare/'.length) }
  }

  protected unwrap(body: unknown): unknown {
    if (!record(body) || body.success !== true) throw new ProviderAPIError('Workers AI decision failed.', this.provider)
    return body.result
  }
}
