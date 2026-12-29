import { ConfigurationError } from '../errors'
import { serializeQuestions } from '../core/mapping/systemone.mapper'
import type { DecisionStrategy, TokenEncoder } from './index'
import { canonical, options, single } from './tokens'
import { branches, joint, Slot } from './scores'

type Rule = { parts: string[]; fields: string[]; symbols: string; weights: number[]; clamp: number[] }
type Markers = {
  mode: 'markers'
  marker: string
  symbols: string
  prefix: string
  middle: string
  suffix: string
  binary: string[]
  heading: string
  question: string
  option: string
}
type Branches = { mode: 'branches'; choice: Rule; boolean: Rule; score: Rule; longScore: Rule }
type Spec = {
  version: 2
  model: string
  assets: Record<string, string>
  maxLength: number
  temperature: number
  readout: Markers | Branches
}
function check(value: unknown): asserts value {
  if (!value) throw new ConfigurationError('Invalid declarative decision readout.')
}
function keys(value: any, expected: string[]) {
  check(
    value &&
      typeof value === 'object' &&
      !Array.isArray(value) &&
      Object.keys(value).length === expected.length &&
      expected.every(k => Object.hasOwn(value, k))
  )
}
function text(value: unknown): asserts value is string {
  check(typeof value === 'string' && value.length <= 65536)
}
function symbols(value: unknown): asserts value is string {
  check(typeof value === 'string' && /^[!-~]{2,62}$/.test(value) && new Set(value).size === value.length)
}
function template(value: unknown, slots: string[]) {
  text(value)
  check(value.split('{').length <= 33)
  check(
    slots.every(s => value.includes('{' + s + '}')) &&
      !value.replace(/\{([^{}]+)\}/g, (match, key) => (slots.includes(key) ? '' : match)).match(/[{}]/)
  )
}
// Parsed manifest JSON is untyped at this boundary; validate every field before use.
export function validateReadout(value: any): Spec {
  keys(value, ['version', 'model', 'assets', 'maxLength', 'temperature', 'readout'])
  check(
    value.version === 2 &&
      typeof value.model === 'string' &&
      value.model === value.model.trim() &&
      value.model.length > 0 &&
      value.model.length <= 128
  )
  check(
    Number.isInteger(value.maxLength) &&
      value.maxLength >= 2 &&
      value.maxLength <= 1048576 &&
      typeof value.temperature === 'number' &&
      value.temperature > 0 &&
      value.temperature <= 100
  )
  keys(value.assets, ['tokenizer.json', 'tokenizer_config.json'])
  check(Object.values(value.assets).every(x => typeof x === 'string' && /^[a-f0-9]{64}$/.test(x)))
  const r = value.readout
  if (r?.mode === 'markers') {
    keys(r, ['mode', 'marker', 'symbols', 'prefix', 'middle', 'suffix', 'binary', 'heading', 'question', 'option'])
    check(typeof r.marker === 'string' && r.marker.length >= 1 && r.marker.length <= 128)
    symbols(r.symbols)
    for (const k of ['prefix', 'middle', 'suffix', 'heading']) text(r[k])
    check(
      Array.isArray(r.binary) &&
        r.binary.length === 2 &&
        r.binary.every((x: unknown) => typeof x === 'string' && x.length > 0 && x.length <= 65536)
    )
    template(r.question, ['id', 'instruction'])
    template(r.option, ['symbol', 'key', 'description'])
  } else {
    keys(r, ['mode', 'choice', 'boolean', 'score', 'longScore'])
    check(r.mode === 'branches')
    for (const kind of ['choice', 'boolean', 'score', 'longScore']) {
      const rule = r[kind]
      keys(rule, ['parts', 'fields', 'symbols', 'weights', 'clamp'])
      check(
        Array.isArray(rule.fields) &&
          rule.fields.length <= 32 &&
          rule.fields.every((x: unknown) => ['instructions', 'state', 'instruction', 'options'].includes(x as string))
      )
      check(Array.isArray(rule.parts) && rule.parts.length === rule.fields.length + 1)
      rule.parts.forEach(text)
      symbols(rule.symbols)
      check(Array.isArray(rule.weights) && Array.isArray(rule.clamp))
      if (kind === 'boolean' && rule.weights.length) {
        check(
          rule.weights.length === rule.symbols.length &&
            rule.weights.every((x: unknown) => typeof x === 'number' && x >= 0 && x <= 1) &&
            rule.clamp.length === 2 &&
            rule.clamp.every((x: unknown) => typeof x === 'number' && Number.isFinite(x)) &&
            rule.clamp[0] > 0 &&
            rule.clamp[0] < rule.clamp[1] &&
            rule.clamp[1] < 1
        )
      } else
        check(rule.weights.length === 0 && rule.clamp.length === 0 && (kind !== 'boolean' || rule.symbols.length === 2))
    }
  }
  return structuredClone(value)
}
const render = (template: string, fields: Record<string, string>) =>
  template.replace(/\{([^{}]+)\}/g, (_, key: string) => fields[key]!)
export function readoutStrategy(spec: Spec, encode: TokenEncoder): DecisionStrategy {
  const r = spec.readout
  const marker = r.mode === 'markers' ? encode(r.marker) : []
  const codebook = r.mode === 'markers' ? Array.from(r.symbols, s => encode(s)) : []
  if (r.mode === 'markers')
    check(
      marker.length === 1 && codebook.every(x => x.length === 1) && new Set(codebook.flat()).size === codebook.length
    )
  return {
    prepare(input) {
      check(
        !Object.keys(input).some(
          k => !['model', 'provider', 'state', 'questions', 'signal', 'instructions'].includes(k)
        )
      )
      check(input.state !== null && (typeof input.state === 'string' || typeof input.state === 'object'))
      serializeQuestions(input.questions, 'systemone')
      const entries = Object.entries(input.questions)
      check(entries.length > 0 && entries.length <= 16)
      for (const [, q] of entries)
        check(
          !Object.keys(q).some(
            k => !(q.type === 'boolean' ? ['type', 'instructions'] : ['type', 'instructions', 'criteria']).includes(k)
          )
        )
      if (r.mode === 'branches') {
        const slots: Slot[] = entries.map(([id, question]) => {
          const opts = options(question)
          check(opts.length <= 50)
          const rule =
            question.type === 'boolean'
              ? r.boolean
              : question.type === 'choice'
              ? r.choice
              : opts.length > r.score.symbols.length
              ? r.longScore
              : r.score
          const labels = Array.from(rule.symbols).slice(
            0,
            question.type === 'boolean' && rule.weights.length ? rule.symbols.length : opts.length
          )
          check(labels.length === (rule.weights.length ? rule.weights.length : opts.length))
          const fields: Record<string, string> = {
            instructions: canonical(entries.map(([key, q]) => q.instructions ?? key)),
            state: canonical(input.state),
            instruction: question.instructions ?? id,
            options: canonical(opts.map(([answer, description], i) => ({ answer, description, label: labels[i] })))
          }
          const text = rule.parts.reduce((s, part, i) => s + part + (fields[rule.fields[i]!] ?? ''), '')
          const tokens = encode(text),
            ids = labels.map(s => single(encode, text, tokens, s))
          check(
            tokens.length > 0 &&
              tokens.length < spec.maxLength &&
              ids.every(x => x !== undefined) &&
              new Set(ids).size === ids.length
          )
          return { id, question, tokens, ids, weights: rule.weights, clamp: rule.clamp }
        })
        return branches(input.model, slots, spec.temperature)
      }
      check(entries.length <= 16)
      const lines: string[] = []
      const slots = entries.map(([id, question]) => {
        const opts = options(question, r.binary)
        check(opts.length <= r.symbols.length)
        lines.push(render(r.question, { id, instruction: question.instructions ?? '' }))
        opts.forEach(([key, description], i) =>
          lines.push(render(r.option, { symbol: r.symbols[i]!, key, description }))
        )
        return { id, question, ids: codebook.slice(0, opts.length).flat() }
      })
      const text = canonical(input.state, true) + r.heading + lines.join('\n')
      check(![r.prefix, r.middle, r.suffix, text, ...entries.map(([id]) => id)].some(s => s.includes(r.marker)))
      const skeleton = JSON.stringify(Object.fromEntries(entries.map(([id]) => [id, r.marker])), null, 4)
      const tokens = encode(r.prefix + text + r.middle + skeleton + r.suffix)
      const positions = tokens.flatMap((id, i) => (id === marker[0] ? [i - 1] : []))
      check(tokens.length < spec.maxLength && positions.length === slots.length && positions[0]! >= 0)
      return joint(input.model, tokens, slots, positions, spec.temperature)
    }
  }
}
