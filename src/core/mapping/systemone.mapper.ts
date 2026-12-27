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
import { geminiDecisionModelId } from '../listing/decision.models'
import { mapReportedModel, mapTokenUsage } from './common.utils'

type Request = DecisionParams & { model: string }
type Fields = Record<string, unknown>

function record(value: unknown): value is Fields {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function text(value: unknown): value is string {
  return typeof value === 'string' && !!value.trim()
}

type Protocol = 'systemone' | 'workers' | 'gemini'

export function serializeQuestions(questions: Request['questions'], protocol: Protocol, shared?: string) {
  if (!record(questions) || !Object.keys(questions).length)
    throw new ConfigurationError('Decision questions are required.')
  if (protocol === 'gemini' && Object.keys(questions).length > 1000) {
    throw new ConfigurationError('Gemini accepts up to 1000 decision questions.')
  }
  return Object.fromEntries(
    Object.entries(questions).map(([id, question]) => {
      if (!text(id) || !record(question) || (question.instructions !== undefined && !text(question.instructions))) {
        throw new ConfigurationError('Invalid question ID or instructions.')
      }
      const { type } = question
      if (protocol !== 'systemone' && !text(question.instructions)) {
        throw new ConfigurationError('This provider requires instructions for every decision question.')
      }
      if (protocol === 'gemini') {
        if (!/^[a-zA-Z0-9_-]{1,64}$/.test(id)) throw new ConfigurationError('Invalid Gemini question ID.')
        if (type === 'score' && Array.isArray(question.criteria) && question.criteria.length > 255) {
          throw new ConfigurationError('Gemini accepts up to 255 score levels.')
        }
        if (type === 'choice' && record(question.criteria)) {
          const keys = Object.keys(question.criteria)
          if (
            keys.length > 255 ||
            keys.some(k => k.trim() !== k || Array.from(k).length > 128 || /[\p{Cc}\s]/u.test(k.replace(/ /g, '')))
          ) {
            throw new ConfigurationError('Invalid Gemini choice keys or too many choices.')
          }
        }
      }
      // Gemini has only per-question instructions. Keep shared instructions out of untrusted input.
      const instructions =
        protocol === 'gemini' && shared ? shared + '\n\n' + question.instructions : question.instructions
      if (type === 'boolean' && text(instructions)) return [id, { type: 'noul', instructions }]
      if (
        type === 'choice' &&
        record(question.criteria) &&
        Object.keys(question.criteria).length >= 2 &&
        Object.entries(question.criteria).every(
          ([key, value]) => text(key) && (text(value) || (protocol === 'gemini' && value === ''))
        )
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

export function answerFor(question: DecisionQuestion, answer: unknown, protocol: Protocol): DecisionAnswer {
  const invalid = new MappingError('Invalid decision answer.')
  if (!record(answer)) throw invalid
  const expected = question.type === 'boolean' ? 'noul' : question.type
  if (answer.type !== undefined && answer.type !== expected) throw invalid
  const { confidence, probabilities } = answer
  if (confidence !== undefined && !probability(confidence)) throw invalid
  if (question.type === 'boolean') {
    if (!probability(answer.noul)) throw invalid
    return { type: 'boolean', probability: answer.noul, ...(confidence !== undefined && { confidence }) }
  }
  const keys = Object.keys(question.criteria)
  if (
    !record(probabilities) ||
    Object.keys(probabilities).length !== keys.length ||
    !keys.every(key => Object.hasOwn(probabilities, key) && probability(probabilities[key]))
  )
    throw invalid
  const distribution = probabilities as Record<string, number>
  // Google documents rounded score distributions such as [0.03, 0.83, 0.15]. Clef uses four decimals.
  const total = Object.values(distribution).reduce((sum, value) => sum + value, 0)
  if (protocol === 'gemini' && total === 0) throw invalid
  const roundingTolerance =
    protocol === 'gemini'
      ? keys.reduce((sum, key) => {
          const p = distribution[key]!
          // A rounded zero can hide positive mass, and a rounded one can hide a deficit.
          const [mantissa, exponent = '0'] = String(p).split('e')
          const places = Math.max(2, (mantissa!.split('.')[1] || '').length - Number(exponent))
          const room = total < 1 ? 1 - p : p
          return sum + Math.min(room, 0.5 * Math.pow(10, -places)) + Number.EPSILON
        }, 0)
      : keys.length * (0.00005 + Number.EPSILON)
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

  protected abstract readonly protocol: Protocol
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
    const wireQuestions = serializeQuestions(questions, this.protocol, instructions)
    const gemini = this.protocol === 'gemini'
    const headers: Record<string, string> = { 'Content-Type': 'application/json' }
    if (apiKey) {
      if (gemini) headers['x-goog-api-key'] = apiKey
      else headers.Authorization = 'Bearer ' + apiKey
    }
    let body: string
    try {
      const serialize = (input: unknown) =>
        JSON.stringify(input, (_, value) => {
          if (
            value === undefined ||
            typeof value === 'function' ||
            typeof value === 'symbol' ||
            (typeof value === 'number' && !Number.isFinite(value))
          )
            throw new Error()
          return value
        })
      // Never treat JSON state as Google media parts or fetch arbitrary URIs from it.
      const content = gemini
        ? { input: typeof state === 'string' ? state : serialize(state) }
        : { state, ...(instructions && { instructions }) }
      body = serialize({ model: endpoint.model, ...content, questions: wireQuestions })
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
        headers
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
          answerFor(question, Object.hasOwn(answers, id) ? answers[id] : undefined, this.protocol)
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
  protected readonly protocol = 'systemone' as const

  protected endpoint(base: string, model: string) {
    return { url: base + '/systemone', model }
  }

  protected unwrap(body: unknown): unknown {
    return body
  }
}

/** Workers AI uses an account-scoped URL and wraps successful answers in result. */
export class CloudflareDecisionMapper extends DecisionMapper {
  protected readonly protocol = 'workers' as const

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

/** Internal transport for the built-in Google provider. */
export class GeminiDecisionMapper extends DecisionMapper {
  protected readonly protocol = 'gemini' as const

  protected endpoint(base: string, model: string, apiKey?: string) {
    if (!apiKey?.trim()) throw new ConfigurationError('A Google API key is required for decisions.')
    const id = geminiDecisionModelId(model)
    if (!id) {
      throw new ConfigurationError('Expected gemini-decision-1 or gemini-decision-2.')
    }
    return { url: base + '/decisions', model: id }
  }

  protected unwrap(body: unknown): unknown {
    if (!record(body) || !record(body.usage)) return body
    const { total_input_tokens, total_output_tokens, total_tokens } = body.usage
    return { ...body, usage: { input_tokens: total_input_tokens, output_tokens: total_output_tokens, total_tokens } }
  }
}
