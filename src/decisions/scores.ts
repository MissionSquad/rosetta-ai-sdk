import type { DecisionQuestion, DecisionAnswer } from '../types'
import type { DecisionPlan, ScoringCall } from './index'
import { MappingError } from '../errors'
type Field = {
  id: string
  question: DecisionQuestion
  ids: number[]
  nine?: boolean
  weights?: number[]
  clamp?: number[]
}
export type Slot = Field & { tokens: number[] }
function check(condition: unknown): asserts condition {
  if (!condition) throw new MappingError('Invalid or incomplete decision scores.')
}
function softmax(scores: number[], temperature: number) {
  const max = Math.max(...scores)
  const weights = scores.map((x) => Math.exp((x - max) / temperature))
  const total = weights.reduce((a, b) => a + b, 0)
  return weights.map((x) => x / total)
}
function answer({ ids, question: q, nine, weights, clamp }: Field, scores: number[], temperature: number): DecisionAnswer {
  check(scores.length === ids.length && scores.every((v) => Number.isFinite(v) && v > -9999))
  if (nine || weights?.length) {
    const distribution = softmax(scores, 1)
    const expected = weights?.length
      ? distribution.reduce((a, b, i) => a + b * weights[i]!, 0)
      : distribution.reduce((a, b, i) => a + b * i, 0) / 8
    const yes = Math.min(clamp?.[1] ?? 0.99, Math.max(clamp?.[0] ?? 0.01, expected))
    scores = [Math.log1p(-yes), Math.log(yes)]
  }
  const p = softmax(scores, temperature)
  const confidence = Math.max(...p)
  if (q.type === 'boolean') return { type: 'boolean', probability: p[1]!, confidence }
  const keys = Object.keys(q.criteria)
  const probabilities = Object.fromEntries(keys.map((key, i) => [key, p[i]!]))
  return q.type === 'choice'
    ? { type: 'choice', choice: keys[p.indexOf(confidence)]!, probabilities, confidence }
    : {
        type: 'score',
        score: p.reduce((s, x, i) => s + x * i, 0),
        legend: Object.fromEntries(q.criteria.entries()),
        probabilities,
        confidence
      }
}
function result(entries: [string, DecisionAnswer][], promptTokens: number) {
  return {
    answers: Object.fromEntries(entries),
    usage: { promptTokens, completionTokens: 0, totalTokens: promptTokens }
  }
}
function preserved(actual: unknown, expected: number[]) {
  check(Array.isArray(actual) && expected.length === actual.length && expected.every((v, i) => v === actual[i]))
}
export function branches(model: string, slots: Slot[], temperature: number): DecisionPlan {
  const calls: ScoringCall[] = []
  const groups: Slot[][] = []
  for (let i = 0; i < slots.length; ) {
    const group: Slot[] = []
    let ids = new Set<number>()
    while (i < slots.length && group.length < 8) {
      const next = new Set([...ids, ...slots[i]!.ids])
      if (next.size > 256) break
      ids = next
      group.push(slots[i++]!)
    }
    check(group.length)
    groups.push(group)
    calls.push({
      path: '/v1/completions',
      body: {
        model,
        prompt: group.map((x) => x.tokens.slice()),
        add_special_tokens: false,
        max_tokens: 1,
        temperature: 0,
        logprobs: ids.size,
        logprob_token_ids: [...ids].sort((a, b) => a - b),
        return_tokens_as_token_ids: true,
        return_token_ids: true
      }
    })
  }
  return {
    calls,
    score(responses) {
      check(responses.length === groups.length)
      const entries: [string, DecisionAnswer][] = []
      groups.forEach((group, i) => {
        const data = responses[i] as any
        check(
          data &&
            (!Object.hasOwn(data, 'model') || data.model === model) &&
            Array.isArray(data.choices) &&
            data.choices.length === group.length
        )
        group.forEach((slot, j) => {
          const item = data.choices[j]
          preserved(item?.prompt_token_ids, slot.tokens)
          const rows = item.logprobs?.top_logprobs
          check(Array.isArray(rows) && rows.length === 1 && rows[0])
          entries.push([
            slot.id,
            answer(
              slot,
              slot.ids.map((id) => rows[0]['token_id:' + id]),
              temperature
            )
          ])
        })
      })
      return result(
        entries,
        slots.reduce((a, s) => a + s.tokens.length, 0)
      )
    }
  }
}

// vLLM returns an NPY 1.0 matrix. Only accept bounded C-order little-endian
// float32 with the requested shape. Never interpret executable Python literals.
function matrix(value: unknown, height: number, width: number) {
  const size = height * width * 4
  check(
    typeof value === 'string' &&
      value.length <= 2 * (size + 1024) &&
      value.length % 4 === 0 &&
      /^[A-Za-z0-9+/]+={0,2}$/.test(value)
  )
  const bytes = Buffer.from(value, 'base64')
  check(bytes.length >= 10 && bytes.subarray(0, 8).toString('hex') === '934e554d50590100')
  const offset = 10 + bytes.readUInt16LE(8)
  check(offset <= 1034 && bytes.length === offset + size)
  const header = bytes.subarray(10, offset).toString('utf8').replace(/\s/g, '')
  check(header === "{'descr':'<f4','fortran_order':False,'shape':(" + height + ',' + width + '),}')
  return (row: number, column: number) => bytes.readFloatLE(offset + 4 * (row * width + column))
}

export function joint(
  model: string,
  tokens: number[],
  fields: Field[],
  positions: number[],
  temperature: number
): DecisionPlan {
  const start = positions[0]!
  const rows = Array.from({ length: tokens.length - start - 1 }, (): number[] => [])
  const width = Math.max(...fields.map((f) => f.ids.length))
  fields.forEach((f, i) => {
    rows[positions[i]! - start] = f.ids.slice()
  })
  return {
    calls: [
      {
        path: '/inference/v1/generate',
        body: {
          model,
          token_ids: tokens.slice(),
          return_token_ids: true,
          sampling_params: {
            max_tokens: 1,
            temperature: 0,
            prompt_logprob_start: start,
            prompt_logprob_token_ids: rows
          }
        }
      }
    ],
    score(responses) {
      const data = responses[0] as any
      check(responses.length === 1 && data && (!Object.hasOwn(data, 'model') || data.model === model))
      preserved(data.prompt_token_ids, tokens)
      const read = matrix(data.prompt_token_id_logprobs, rows.length, width)
      return result(
        fields.map((field, i) => [
          field.id,
          answer(
            field,
            field.ids.map((_, j) => read(positions[i]! - start, j)),
            temperature
          )
        ]),
        tokens.length
      )
    }
  }
}
