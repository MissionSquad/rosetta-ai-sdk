import { ProviderKey } from './common.types'
import { TokenUsage } from './result.types'

export type DecisionState = string | number | boolean | null | DecisionState[] | { [key: string]: DecisionState }

export type DecisionQuestion =
  | { type: 'choice'; criteria: Record<string, string>; instructions?: string }
  | { type: 'boolean'; instructions: string }
  | { type: 'score'; criteria: string[]; instructions?: string }

export interface DecisionParams {
  provider: ProviderKey
  model?: string
  state: DecisionState
  instructions?: string
  questions: Record<string, DecisionQuestion>
  signal?: AbortSignal
}

export type DecisionAnswer =
  | { type: 'boolean'; probability: number; confidence?: number }
  | { type: 'choice'; choice: string; confidence?: number; probabilities: Record<string, number> }
  | {
      type: 'score'
      score: number
      confidence?: number
      probabilities: Record<string, number>
      legend: Record<string, string>
    }

export interface DecisionResult {
  provider: ProviderKey
  model: string
  answers: Record<string, DecisionAnswer>
  usage?: TokenUsage
  providerRequestId?: string
}
