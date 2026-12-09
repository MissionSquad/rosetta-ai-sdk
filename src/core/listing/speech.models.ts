// src/core/listing/speech.models.ts
import { Provider, ProviderKey, RosettaModel, RosettaModelList, RosettaSpeechCapability } from '../../types'

/**
 * Curated text-to-speech models, keyed by provider.
 *
 * Provider model-list APIs do not report whether a model is a speech model, so
 * known models are recorded here. Ids are stored without the `models/` prefix
 * Google's list endpoint adds.
 *
 * OpenAI's TTS models are deliberately absent: they are being retired, and
 * until they leave the provider's list they are recognised by the name
 * fallback in {@link resolveSpeechCapability}.
 */
const CURATED_TTS_MODELS: Readonly<Record<string, ReadonlySet<string>>> = {
  [Provider.Google]: new Set([
    'gemini-2.5-pro-preview-tts',
    'gemini-3.1-flash-tts-preview',
    'gemini-3.8-flash-tts',
    'gemini-3.8-flash-lite-tts'
  ])
}

/** Name token that marks a text-to-speech model when the registry has no entry. */
const TTS_TOKEN = 'tts'

/**
 * Name tokens of models that produce audio over a realtime or live session
 * rather than a speech endpoint. They are never classified as TTS by name.
 */
const NON_SPEECH_ENDPOINT_TOKENS: ReadonlySet<string> = new Set(['realtime', 'live'])

/** Multi-token marker for Gemini's Live API audio models. */
const NATIVE_AUDIO_MARKER = 'native-audio'

/**
 * Reduces a provider model id to its bare, lower-case model name: drops any
 * namespace such as Google's `models/` or a gateway's `openai/` prefix.
 */
function bareModelName(modelId: string): string {
  const lower = modelId.trim().toLowerCase()
  return lower.slice(lower.lastIndexOf('/') + 1)
}

/**
 * Classifies a model as a speech model.
 *
 * The curated registry is consulted first. A model the registry does not know
 * is classified by name: an id with a `tts` token is text-to-speech unless it
 * also carries a realtime, live or native-audio marker.
 *
 * @param providerKey The provider the model was listed by.
 * @param modelId The provider's model id, with or without a namespace prefix.
 * @returns `'tts'` for a text-to-speech model, otherwise `undefined`.
 * @example
 * resolveSpeechCapability(Provider.Google, 'models/gemini-3.8-flash-tts') // 'tts'
 * resolveSpeechCapability(Provider.OpenAI, 'tts-1-hd') // 'tts' (name fallback)
 * resolveSpeechCapability(Provider.OpenAI, 'gpt-realtime') // undefined
 */
export function resolveSpeechCapability(
  providerKey: ProviderKey,
  modelId: string
): RosettaSpeechCapability | undefined {
  if (typeof modelId !== 'string') return undefined
  const name = bareModelName(modelId)
  if (name.length === 0) return undefined

  const curated = Object.hasOwn(CURATED_TTS_MODELS, providerKey) ? CURATED_TTS_MODELS[providerKey] : undefined
  if (curated?.has(name)) return 'tts'

  if (name.includes(NATIVE_AUDIO_MARKER)) return undefined
  const tokens = name.split(/[^a-z0-9]+/).filter(token => token.length > 0)
  if (tokens.some(token => NON_SPEECH_ENDPOINT_TOKENS.has(token))) return undefined
  return tokens.includes(TTS_TOKEN) ? 'tts' : undefined
}

/**
 * Sets `properties.speech` on every speech model in a list. Models that are
 * not speech models are returned untouched.
 *
 * @param list A normalized model list from any listing source.
 * @returns A list whose speech models carry `properties.speech`.
 */
export function annotateSpeechModels(list: RosettaModelList): RosettaModelList {
  return {
    ...list,
    data: list.data.map(
      (model): RosettaModel => {
        const speech = resolveSpeechCapability(model.provider, model.id)
        return speech === undefined ? model : { ...model, properties: { ...model.properties, speech } }
      }
    )
  }
}
