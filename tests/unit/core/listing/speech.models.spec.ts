import { annotateSpeechModels, resolveSpeechCapability } from '../../../../src/core/listing/speech.models'
import { listModelsForProvider } from '../../../../src/core/listing/model.lister'
import * as FetchUtils from '../../../../src/core/listing/fetch.utils'
import { Provider, ProviderKey, RosettaModel, RosettaModelList } from '../../../../src/types'

jest.mock('../../../../src/core/listing/fetch.utils')
const mockFetch = FetchUtils.fetchAndValidateModelsFromApi as jest.Mock

function model(provider: ProviderKey, id: string, properties?: RosettaModel['properties']): RosettaModel {
  return { id, object: 'model', owned_by: String(provider), provider, properties }
}

function ttsIds(provider: ProviderKey, ids: string[]): string[] {
  return ids.filter(id => resolveSpeechCapability(provider, id) === 'tts')
}

// Ids as each provider's model-list endpoint returned them.
const GOOGLE_IDS = [
  'models/gemini-2.5-flash',
  'models/gemini-2.5-flash-image',
  'models/gemini-2.5-flash-native-audio-latest',
  'models/gemini-2.5-flash-native-audio-preview-12-2025',
  'models/gemini-2.5-flash-preview-tts',
  'models/gemini-2.5-pro-preview-tts',
  'models/gemini-3.1-flash-live-preview',
  'models/gemini-3.1-flash-tts-preview',
  'models/gemini-3.5-live-translate-preview',
  'models/gemini-3.5-transcribe',
  'models/gemini-3.5-transcribe-live',
  'models/gemini-3.8-flash',
  'models/gemini-3.8-flash-lite-tts',
  'models/gemini-3.8-flash-tts',
  'models/gemini-3.8-live',
  'models/gemini-4-live',
  'models/gemini-embedding-2',
  'models/gemini-omni-1.2-flash',
  'models/lyria-3.5',
  'models/lyria-realtime-exp'
]

const OPENAI_IDS = [
  'gpt-4o',
  'gpt-4o-mini-transcribe',
  'gpt-4o-mini-tts',
  'gpt-4o-mini-tts-2025-03-20',
  'gpt-4o-mini-tts-2025-12-15',
  'gpt-4o-transcribe',
  'gpt-4o-transcribe-diarize',
  'gpt-5.5',
  'gpt-audio',
  'gpt-audio-mini',
  'gpt-image-2',
  'gpt-live-1',
  'gpt-live-transcribe',
  'gpt-realtime',
  'gpt-realtime-whisper',
  'gpt-transcribe',
  'text-embedding-3-small',
  'tts-1',
  'tts-1-1106',
  'tts-1-hd',
  'tts-1-hd-1106',
  'whisper-1'
]

describe('resolveSpeechCapability', () => {
  it('marks the Google TTS models, curated or by name, and nothing else in the list', () => {
    expect(ttsIds(Provider.Google, GOOGLE_IDS)).toEqual([
      'models/gemini-2.5-flash-preview-tts',
      'models/gemini-2.5-pro-preview-tts',
      'models/gemini-3.1-flash-tts-preview',
      'models/gemini-3.8-flash-lite-tts',
      'models/gemini-3.8-flash-tts'
    ])
  })

  it('marks OpenAI TTS models by name and nothing else in the list', () => {
    expect(ttsIds(Provider.OpenAI, OPENAI_IDS)).toEqual([
      'gpt-4o-mini-tts',
      'gpt-4o-mini-tts-2025-03-20',
      'gpt-4o-mini-tts-2025-12-15',
      'tts-1',
      'tts-1-1106',
      'tts-1-hd',
      'tts-1-hd-1106'
    ])
  })

  it('accepts curated ids with or without the models/ prefix, in any case', () => {
    expect(resolveSpeechCapability(Provider.Google, 'gemini-3.8-flash-tts')).toBe('tts')
    expect(resolveSpeechCapability(Provider.Google, 'models/Gemini-3.8-Flash-TTS')).toBe('tts')
  })

  it('falls back to the name for a TTS model the registry does not know', () => {
    expect(resolveSpeechCapability(Provider.Google, 'models/gemini-9-flash-tts')).toBe('tts')
    expect(resolveSpeechCapability('my-gateway', 'openai/gpt-4o-mini-tts')).toBe('tts')
    expect(resolveSpeechCapability('my-gateway', 'kokoro_tts_v1')).toBe('tts')
  })

  it('never classifies realtime, live or native-audio models by name', () => {
    expect(resolveSpeechCapability(Provider.OpenAI, 'gpt-realtime-tts')).toBeUndefined()
    expect(resolveSpeechCapability(Provider.Google, 'models/gemini-9-live-tts')).toBeUndefined()
    expect(resolveSpeechCapability(Provider.Google, 'models/gemini-9-native-audio-tts')).toBeUndefined()
  })

  it('requires tts as a whole name token', () => {
    expect(resolveSpeechCapability('my-gateway', 'bettsy-large')).toBeUndefined()
    expect(resolveSpeechCapability('my-gateway', 'ttsx-1')).toBeUndefined()
  })

  it('does not treat object prototype keys as providers', () => {
    expect(resolveSpeechCapability('constructor', 'gpt-5')).toBeUndefined()
    expect(resolveSpeechCapability('__proto__', 'tts-1')).toBe('tts')
  })

  it('returns undefined for an empty id', () => {
    expect(resolveSpeechCapability(Provider.OpenAI, '')).toBeUndefined()
    expect(resolveSpeechCapability(Provider.OpenAI, 'models/')).toBeUndefined()
  })
})

describe('annotateSpeechModels', () => {
  it('sets properties.speech on speech models and keeps their other properties', () => {
    const list: RosettaModelList = {
      object: 'list',
      data: [model(Provider.Google, 'models/gemini-3.8-flash-tts', { description: 'Speech', vision: false })]
    }
    expect(annotateSpeechModels(list).data[0].properties).toEqual({
      description: 'Speech',
      vision: false,
      speech: 'tts'
    })
  })

  it('creates properties for a speech model that has none', () => {
    const list: RosettaModelList = { object: 'list', data: [model(Provider.OpenAI, 'tts-1')] }
    expect(annotateSpeechModels(list).data[0].properties).toEqual({ speech: 'tts' })
  })

  it('returns non-speech models untouched and does not mutate its input', () => {
    const chat = model(Provider.OpenAI, 'gpt-5.5')
    const speech = model(Provider.OpenAI, 'tts-1')
    const list: RosettaModelList = { object: 'list', data: [chat, speech] }
    const annotated = annotateSpeechModels(list)
    expect(annotated.data[0]).toBe(chat)
    expect(chat.properties).toBeUndefined()
    expect(speech.properties).toBeUndefined()
    expect(list.data).toHaveLength(2)
  })
})

describe('listModelsForProvider speech annotation', () => {
  it('marks speech models in a list fetched from a provider endpoint', async () => {
    mockFetch.mockResolvedValue({
      object: 'list',
      data: [model(Provider.Google, 'models/gemini-3.8-flash'), model(Provider.Google, 'models/gemini-3.8-flash-tts')]
    })
    const result = await listModelsForProvider(Provider.Google, { apiKey: 'test-key' })
    expect(result.data.map(entry => [entry.id, entry.properties?.speech])).toEqual([
      ['models/gemini-3.8-flash', undefined],
      ['models/gemini-3.8-flash-tts', 'tts']
    ])
  })
})
