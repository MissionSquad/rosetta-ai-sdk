import { ConfigurationError, MappingError, ProviderAPIError } from '../errors'
import type { CustomProviderConfig, DecisionParams, DecisionResult, TokenUsage, ProviderUsageObserver } from '../types'
import { serializeQuestions, answerFor } from '../core/mapping/systemone.mapper'
import { mapTokenUsage } from '../core/mapping/common.utils'
import { denseStrategy } from './tokens'
import { validateReadout, readoutStrategy } from './readout'

export type DecisionInput = DecisionParams & { model: string }
export type ScoringCall = {
  path: '/v1/completions' | '/inference/v1/generate' | '/v1/systemone'
  body: Record<string, unknown>
}
export type DecisionTransport = (call: ScoringCall, signal?: AbortSignal) => Promise<unknown>
export interface DecisionPlan {
  calls: ScoringCall[]
  score(responses: unknown[]): Pick<DecisionResult, 'answers' | 'usage'>
}
export interface DecisionStrategy {
  prepare(input: DecisionInput): DecisionPlan
}
export type TokenEncoder = (text: string) => number[]
export type TokenizerFactory = (json: Record<string, unknown>, config: Record<string, unknown>) => TokenEncoder
export type DecisionAssets = Record<string, Uint8Array>
export type { PromptBuilder } from './tokens'
export { nextTokenStrategy } from './tokens'

function nativeStrategy(): DecisionStrategy {
  return {
    prepare({ model, state, questions }) {
      const wire = serializeQuestions(questions, 'systemone')
      return {
        calls: [{ path: '/v1/systemone', body: { model, state, questions: wire } }],
        score(responses) {
          const [raw] = responses
          const data = raw as any
          if (
            responses.length !== 1 ||
            !data?.answers ||
            data.error !== undefined ||
            (data.model !== undefined && data.model !== model) ||
            data.usage?.output_tokens !== 0 ||
            Object.keys(data.answers).length !== Object.keys(questions).length
          )
            throw new MappingError('Invalid Clef response.')
          return {
            usage: mapTokenUsage(data.usage, 'systemone'),
            answers: Object.fromEntries(
              Object.entries(questions).map(([id, q]) => [
                id,
                answerFor(q, Object.hasOwn(data.answers, id) ? data.answers[id] : undefined, 'systemone')
              ])
            )
          }
        }
      }
    }
  }
}

function uniqueManifestKeys(text: string) {
  const stack: (Set<string> | null)[] = []
  // JSON.parse already checked syntax. Quoted strings consume escaped delimiters.
  const tokens = /"(?:\\.|[^"\\])*"|[{}\[\]]/g
  for (const match of text.matchAll(tokens)) {
    const token = match[0]
    if (token === '{') stack.push(new Set())
    else if (token === '[') stack.push(null)
    else if (token === '}' || token === ']') stack.pop()
    else if (/^\s*:/.test(text.slice(match.index! + token.length))) {
      const key = JSON.parse(token) as string
      const keys = stack.at(-1)!
      if (!keys || keys.has(key)) throw new ConfigurationError('Duplicate decision specification key.')
      keys.add(key)
    }
  }
}

async function verify(bytes: Uint8Array, expected: string, manifest = false) {
  if (
    !(bytes instanceof Uint8Array) ||
    bytes.length > 64000000 ||
    typeof expected !== 'string' ||
    !/^[a-f0-9]{64}$/.test(expected)
  )
    throw new ConfigurationError('Invalid decision asset.')
  const copy = new Uint8Array(bytes)
  const digest = Array.from(new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', copy)), (n) =>
    n.toString(16).padStart(2, '0')
  ).join('')
  if (digest !== expected) throw new ConfigurationError('Decision asset checksum mismatch.')
  const text = new TextDecoder('utf-8', { fatal: true }).decode(copy)
  const parsed = JSON.parse(text)
  if (manifest && parsed?.version === 2) {
    if (bytes.length > 1048576) throw new ConfigurationError('Decision specification exceeds 1 MiB.')
    uniqueManifestKeys(text)
  }
  return parsed
}

/** The expected digest comes from trusted deployment configuration, never from the bundle. */
export async function loadDecisionBundle(files: DecisionAssets, expected: string, factory?: TokenizerFactory) {
  const spec = await verify(files['decision.json']!, expected, true)
  if (spec?.version === 2) {
    const validated = validateReadout(spec)
    if (!factory) throw new ConfigurationError('A local tokenizer factory is required.')
    const encode = factory(
      await verify(files['tokenizer.json']!, validated.assets['tokenizer.json']!),
      await verify(files['tokenizer_config.json']!, validated.assets['tokenizer_config.json']!)
    )
    return { model: validated.model, strategy: readoutStrategy(validated, encode) }
  }
  if (
    spec?.version !== 1 ||
    typeof spec.model !== 'string' ||
    !spec.model.trim() ||
    !['lg', 'intern', 'generic', 'clef'].includes(spec.strategy) ||
    !Number.isInteger(spec.maxLength) ||
    spec.maxLength < 2 ||
    spec.maxLength > 1048576 ||
    typeof spec.temperature !== 'number' ||
    !(spec.temperature > 0 && spec.temperature <= 100)
  )
    throw new ConfigurationError('Invalid decision specification.')
  if (spec.strategy === 'clef') {
    if (spec.temperature !== 1) throw new ConfigurationError('Clef uses native scoring.')
    return { model: spec.model as string, strategy: nativeStrategy() }
  }
  if (!factory) throw new ConfigurationError('A local tokenizer factory is required.')
  const frameSizes: Record<string, number> =
    spec.strategy === 'lg'
      ? { choice: 7, score: 7, longScore: 7, boolean: 5 }
      : spec.strategy === 'intern'
        ? { joint: 3, binary: 2, marker: 1 }
        : {}
  for (const [key, size] of Object.entries(frameSizes)) {
    const frame = spec.frames?.[key]
    if (!Array.isArray(frame) || frame.length !== size || frame.some((s) => typeof s !== 'string'))
      throw new ConfigurationError('Invalid prompt frame.')
  }
  const read = (name: string) => verify(files[name]!, spec.assets?.[name])
  const encode = factory(await read('tokenizer.json'), await read('tokenizer_config.json'))
  return { model: spec.model as string, strategy: denseStrategy(spec, encode) }
}

/** One registry per provider. No process-global model or credential state. */
export class DecisionRegistry {
  private readonly models = new Map<string, DecisionStrategy>()
  register(model: string, strategy: DecisionStrategy) {
    if (!model.trim() || this.models.has(model)) throw new ConfigurationError('Missing or duplicate strategy binding.')
    this.models.set(model, strategy)
    return this
  }
  prepare(params: DecisionInput) {
    const strategy = this.models.get(params.model)
    if (!strategy) throw new ConfigurationError('No strategy for decision model.')
    const { signal, ...input } = params
    signal?.throwIfAborted()
    const request = structuredClone(input)
    const state = request.state
    if (typeof state !== 'object' && typeof state !== 'string')
      throw new ConfigurationError('Expected text or structured state.')
    const serialized = JSON.stringify(request, (_key, value) => {
      if (
        typeof value === 'number' &&
        (!Number.isFinite(value) || (Number.isInteger(value) && !Number.isSafeInteger(value)))
      )
        throw new ConfigurationError('Unsafe numeric input. Use a string for large IDs.')
      return value
    })
    if (new TextEncoder().encode(serialized).length > 1048576)
      throw new ConfigurationError('Decision input exceeds 1 MiB.')
    // Use the actual wire representation, including nulls for sparse array slots.
    request.state = JSON.parse(serialized).state
    serializeQuestions(request.questions, 'systemone')
    if (
      request.state == null ||
      Object.keys(request.questions).length > 64 ||
      Object.values(request.questions).reduce(
        (n, q) => n + (q.type === 'boolean' ? 2 : Object.keys(q.criteria).length),
        0
      ) > 1024 ||
      (request.instructions !== undefined && (typeof request.instructions !== 'string' || !request.instructions.trim()))
    )
      throw new ConfigurationError('Invalid decision request.')
    if (request.instructions) {
      const shared = request.instructions
      request.questions = Object.fromEntries(
        Object.entries(request.questions).map(([id, q]) => [
          id,
          { ...q, instructions: shared + '\n\n' + (q.instructions ?? id) }
        ])
      )
      delete request.instructions
    }
    return strategy.prepare({ ...request, signal })
  }
  mapper(transport: DecisionTransport): CustomProviderConfig['mapper'] {
    const registry = this
    return class {
      readonly provider: string
      readonly supportsInferenceLifecycle = true
      constructor(config: CustomProviderConfig) {
        this.provider = config.providerKey
      }
      async executeDecision(
        input: DecisionInput,
        _key: string | undefined,
        _config: CustomProviderConfig,
        observer?: ProviderUsageObserver
      ) {
        const plan = registry.prepare(input)
        if (!plan.calls.length) throw new ConfigurationError('Empty decision plan.')
        const responses = []
        const cumulative: TokenUsage = {}
        await observer?.beforeDispatch()
        input.signal?.throwIfAborted()
        observer?.markDispatched()
        for (const call of plan.calls) {
          input.signal?.throwIfAborted()
          const raw = await transport(call, input.signal)
          responses.push(raw)
          if (observer) {
            const usage = mapTokenUsage((raw as { usage?: unknown })?.usage, 'systemone')
            if (!usage || usage.incomplete || usage.promptTokens === undefined || usage.completionTokens === undefined)
              cumulative.incomplete = true
            for (const key of ['promptTokens', 'completionTokens', 'totalTokens'] as const) {
              const value = usage?.[key]
              if (value === undefined) continue
              const next = (cumulative[key] ?? 0) + value
              if (Number.isSafeInteger(next)) cumulative[key] = next
              else cumulative.incomplete = true
            }
            // Preserve known consumption even if the next call fails or is cancelled.
            const final = responses.length === plan.calls.length && !cumulative.incomplete
            observer.observeUsage({ ...cumulative }, final)
          }
        }
        observer?.transportComplete()
        input.signal?.throwIfAborted()
        const result = plan.score(responses)
        return { provider: this.provider, model: input.model, ...result }
      }
      wrapProviderError() {
        return new ProviderAPIError('Decision strategy failed.', this.provider)
      }
    }
  }
}
