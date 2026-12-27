/**
 * RosettaAI SDK Entry Point
 *
 * Exports the main client class and core types/errors.
 */

export { RosettaAI } from './core/rosetta-ai'
export * from './types' // Export all types from the types module
export * from './errors' // Export all custom errors
export * from './core/mapping/openai-compatible.mapper' // Export OpenAICompatibleMapper
export * from './computer-use/create-computer-action-tool'
export { geminiDecisionModelId } from './core/listing/decision.models'
export { SystemOneMapper, CloudflareDecisionMapper } from './core/mapping/systemone.mapper'
export { ElevenLabsMapper } from './core/mapping/elevenlabs.mapper'
import { Gpt5Support as OpenAIGpt5Support } from './core/mapping/gpt5.support'
export { getGpt5Support } from './core/mapping/gpt5.support'
export { isOpenAIResponsesChatModel } from './core/mapping/openai.common'
export type Gpt5Support = OpenAIGpt5Support
export * from './decisions'
