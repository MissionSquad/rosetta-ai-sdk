// Mapper for Google (Gemini API) speech features: text-to-speech and the voice catalog.
//
// The installed @google/genai SDK predates the Interactions and Voices APIs, so these calls go
// to the documented REST endpoints directly:
//   POST /v1beta/interactions  https://aistudio.google.com/docs/speech-generation
//   GET  /v1beta/voices        https://aistudio.google.com/api-reference/voices/list-voices
// Both are v1beta-only and take the Gemini API key in the `x-goog-api-key` header.

import { z } from 'zod'
import {
  AudioStreamChunk,
  Provider,
  RosettaVoice,
  RosettaVoiceList,
  SpeechAudioFormat,
  SpeechParams
} from '../../types'
import {
  ConfigurationError,
  MappingError,
  ProviderAPIError,
  RosettaAIError,
  UnsupportedFeatureError
} from '../../errors'

const GOOGLE_API_BASE_URL = 'https://generativelanguage.googleapis.com/v1beta'

/** TTS model used when a speech request names none and no default is configured. */
export const DEFAULT_GOOGLE_TTS_MODEL = 'gemini-3.8-flash-tts'

/** Largest page the voices endpoint serves. */
const VOICES_PAGE_SIZE = 1000

/** Upper bound on voice pages followed, so a misbehaving endpoint cannot loop forever. */
const VOICES_MAX_PAGES = 50

type GoogleAudioMimeType = 'audio/wav' | 'audio/l16' | 'audio/mulaw' | 'audio/alaw'

/** The audio encodings Gemini TTS can return, keyed by Rosetta's format names. */
const GOOGLE_AUDIO_MIME_TYPES: Partial<Record<SpeechAudioFormat, GoogleAudioMimeType>> = {
  wav: 'audio/wav',
  pcm: 'audio/l16',
  mulaw: 'audio/mulaw',
  alaw: 'audio/alaw'
}

interface GoogleSpeechAnnotation {
  type: 'speech_metadata'
  style: string
}

interface GoogleSpeechTextContent {
  type: 'text'
  text: string
  annotations?: GoogleSpeechAnnotation[]
}

/** Request body of a single-speaker TTS call to the Interactions API. */
export interface GoogleSpeechRequest {
  model: string
  input: Array<{ type: 'user_input'; content: GoogleSpeechTextContent[] }>
  response_format: { type: 'audio'; mime_type?: GoogleAudioMimeType; sample_rate?: number }
  generation_config: { speech_config: Array<{ voice: string }> }
  stream?: true
}

/** Per-call transport options for Google speech requests. */
export interface GoogleAudioRequestOptions {
  /** Cancels the request (and, for streaming, the response body) when aborted. */
  signal?: AbortSignal
}

const InteractionResponseSchema = z
  .object({
    steps: z.array(
      z
        .object({
          type: z.string(),
          content: z.array(z.object({ type: z.string(), data: z.string().optional() }).passthrough()).optional()
        })
        .passthrough()
    )
  })
  .passthrough()

const ErrorBodySchema = z
  .object({
    error: z
      .object({
        code: z.union([z.string(), z.number()]).optional(),
        message: z.string().optional()
      })
      .passthrough()
  })
  .passthrough()

const StreamEventSchema = z
  .object({
    event_type: z.string().optional(),
    delta: z
      .object({ type: z.string().optional(), data: z.string().optional() })
      .passthrough()
      .optional(),
    error: ErrorBodySchema.shape.error.optional()
  })
  .passthrough()

const VoiceSchema = z
  .object({
    id: z.string(),
    type: z.string().optional(),
    display_name: z.string().optional(),
    description: z.string().optional(),
    language_code: z.string().optional(),
    region_code: z.string().optional(),
    accent: z.string().optional(),
    persona: z.string().optional(),
    context: z.string().optional(),
    gender: z.string().optional(),
    pitch: z.string().optional()
  })
  .passthrough()

const ListVoicesResponseSchema = z
  .object({
    voices: z.array(VoiceSchema).optional(),
    next_page_token: z.string().optional()
  })
  .passthrough()

type GoogleVoice = z.infer<typeof VoiceSchema>

function requireApiKey(apiKey: string | undefined, feature: string): string {
  if (!apiKey) {
    throw new ConfigurationError(
      `Google ${feature} needs a Gemini API key (googleApiKey). Vertex AI mode is not supported for this feature.`
    )
  }
  return apiKey
}

/** Builds a ProviderAPIError from a non-2xx Google response without assuming its body is JSON. */
async function toProviderApiError(response: Response, action: string): Promise<ProviderAPIError> {
  let message = `HTTP ${response.status}`
  let code: string | undefined
  try {
    const parsed = ErrorBodySchema.safeParse(JSON.parse(await response.text()))
    if (parsed.success) {
      message = parsed.data.error.message ?? message
      code = parsed.data.error.code === undefined ? undefined : String(parsed.data.error.code)
    }
  } catch {
    /* Body was empty or not JSON; the status code is all there is to report. */
  }
  return new ProviderAPIError(`Google ${action} failed: ${message}`, Provider.Google, response.status, code)
}

/** Sends a request to the Gemini API and returns the response once it is known to be 2xx. */
async function googleFetch(
  url: string,
  apiKey: string,
  action: string,
  init: { method: 'GET' | 'POST'; body?: string; signal?: AbortSignal }
): Promise<Response> {
  let response: Response
  try {
    response = await fetch(url, {
      method: init.method,
      redirect: 'error',
      headers: {
        Accept: 'application/json',
        'x-goog-api-key': apiKey,
        ...(init.body === undefined ? {} : { 'Content-Type': 'application/json' })
      },
      body: init.body,
      signal: init.signal
    })
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    throw new ProviderAPIError(
      `Google ${action} request failed: ${message}`,
      Provider.Google,
      undefined,
      undefined,
      undefined,
      error
    )
  }
  if (!response.ok) throw await toProviderApiError(response, action)
  return response
}

/**
 * Maps Rosetta speech parameters to a single-speaker Interactions API request.
 *
 * @param params Speech parameters; `model` must already be resolved.
 * @param stream Whether the audio will be streamed.
 * @returns The request body to POST to `/v1beta/interactions`.
 * @throws {MappingError} If the model, voice or input text is missing.
 * @throws {UnsupportedFeatureError} If the requested audio format is one Gemini TTS cannot produce.
 * @example
 * mapToGoogleSpeechRequest({ provider: Provider.Google, model: 'gemini-3.8-flash-tts', input: 'Hi', voice: 'Kore' }, false)
 */
export function mapToGoogleSpeechRequest(params: SpeechParams, stream: boolean): GoogleSpeechRequest {
  // The model list returns ids as `models/<id>`; the Interactions API takes the bare id.
  const model = params.model?.trim().replace(/^models\//, '')
  if (!model) throw new MappingError('A TTS model is required.', Provider.Google, 'mapToGoogleSpeechRequest')
  if (typeof params.voice !== 'string' || params.voice.trim().length === 0) {
    throw new MappingError('A voice is required (SpeechParams.voice).', Provider.Google, 'mapToGoogleSpeechRequest')
  }
  if (typeof params.input !== 'string' || params.input.length === 0) {
    throw new MappingError('Input text is required (SpeechParams.input).', Provider.Google, 'mapToGoogleSpeechRequest')
  }

  let mimeType: GoogleAudioMimeType | undefined
  if (params.responseFormat !== undefined) {
    mimeType = GOOGLE_AUDIO_MIME_TYPES[params.responseFormat]
    if (mimeType === undefined) {
      throw new UnsupportedFeatureError(
        Provider.Google,
        `Text-to-Speech audio format '${params.responseFormat}' (supported: ${Object.keys(GOOGLE_AUDIO_MIME_TYPES).join(
          ', '
        )})`
      )
    }
  }

  if (params.speed !== undefined && params.speed !== 1) {
    console.warn("Google TTS has no speed parameter. 'speed' ignored; describe pacing in ttsOptions.style instead.")
  }

  const style = params.ttsOptions?.style
  const sampleRate = params.ttsOptions?.sampleRate
  const content: GoogleSpeechTextContent = { type: 'text', text: params.input }
  if (typeof style === 'string' && style.trim().length > 0) {
    content.annotations = [{ type: 'speech_metadata', style: style.trim() }]
  }

  return {
    model,
    input: [{ type: 'user_input', content: [content] }],
    response_format: {
      type: 'audio',
      ...(mimeType === undefined ? {} : { mime_type: mimeType }),
      ...(typeof sampleRate === 'number' && Number.isInteger(sampleRate) && sampleRate > 0
        ? { sample_rate: sampleRate }
        : {})
    },
    generation_config: { speech_config: [{ voice: params.voice.trim() }] },
    ...(stream ? { stream: true as const } : {})
  }
}

/**
 * Extracts the generated audio from a non-streaming Interactions API response.
 *
 * @param body The parsed JSON response.
 * @returns The decoded audio bytes of the last audio block the model produced.
 * @throws {MappingError} If the response has an unexpected shape or carries no audio.
 */
export function mapFromGoogleSpeechResponse(body: unknown): Buffer {
  const parsed = InteractionResponseSchema.safeParse(body)
  if (!parsed.success) {
    throw new MappingError(
      'Unexpected Interactions API response structure.',
      Provider.Google,
      'mapFromGoogleSpeechResponse',
      parsed.error
    )
  }
  const audioBlocks = parsed.data.steps
    .filter(step => step.type === 'model_output')
    .flatMap(step => step.content ?? [])
    .filter(item => item.type === 'audio' && typeof item.data === 'string' && item.data.length > 0)
  const last = audioBlocks[audioBlocks.length - 1]
  if (last?.data === undefined) {
    throw new MappingError('The response contained no audio.', Provider.Google, 'mapFromGoogleSpeechResponse')
  }
  return Buffer.from(last.data, 'base64')
}

/**
 * Generates speech with a Gemini TTS model.
 *
 * @param params Speech parameters; `model` must already be resolved.
 * @param apiKey Gemini API key.
 * @param options Optional transport options.
 * @returns The complete audio. Unless another format is requested this is a WAV file.
 * @throws {ConfigurationError} If no API key is available.
 * @throws {MappingError} If the request cannot be built or the response carries no audio.
 * @throws {UnsupportedFeatureError} If the requested audio format is unsupported.
 * @throws {ProviderAPIError} If the request fails or Google returns an error.
 */
export async function generateGoogleSpeech(
  params: SpeechParams,
  apiKey: string | undefined,
  options: GoogleAudioRequestOptions = {}
): Promise<Buffer> {
  const key = requireApiKey(apiKey, 'Text-to-Speech')
  const request = mapToGoogleSpeechRequest(params, false)
  const response = await googleFetch(`${GOOGLE_API_BASE_URL}/interactions`, key, 'Text-to-Speech', {
    method: 'POST',
    body: JSON.stringify(request),
    signal: options.signal
  })
  let body: unknown
  try {
    body = await response.json()
  } catch (error) {
    throw new MappingError('The response was not valid JSON.', Provider.Google, 'generateGoogleSpeech', error)
  }
  return mapFromGoogleSpeechResponse(body)
}

/**
 * Reads a Server-Sent Events body and yields the `data` payload of each event.
 * Multi-line `data` fields are joined with newlines, per the SSE format.
 */
async function* readSseData(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let dataLines: string[] = []

  const takeLines = (final: boolean): string[] => {
    const lines = buffer.split(/\r\n|\n|\r/)
    // Without the final flush the last element is an incomplete line.
    buffer = final ? '' : lines.pop() ?? ''
    return lines
  }

  try {
    let done = false
    while (!done) {
      const result = await reader.read()
      done = result.done
      buffer += done ? decoder.decode() : decoder.decode(result.value, { stream: true })
      for (const line of takeLines(done)) {
        if (line === '') {
          if (dataLines.length > 0) yield dataLines.join('\n')
          dataLines = []
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).replace(/^ /, ''))
        }
      }
    }
    if (dataLines.length > 0) yield dataLines.join('\n')
  } finally {
    try {
      await reader.cancel()
    } catch {
      /* The body is already closed or errored. */
    }
  }
}

/**
 * Streams speech from a Gemini TTS model.
 *
 * Unless another format is requested, chunks are headerless 16-bit signed little-endian PCM
 * (24 kHz, mono). The stream ends with `audio_stop`; aborting ends it without one.
 *
 * @param params Speech parameters; `model` must already be resolved.
 * @param apiKey Gemini API key.
 * @param options Optional transport options; `signal` cancels the stream.
 * @yields `audio_chunk` events followed by a single `audio_stop`.
 * @throws {ConfigurationError} If no API key is available.
 * @throws {MappingError} If the request cannot be built or an event cannot be parsed.
 * @throws {UnsupportedFeatureError} If the requested audio format is unsupported.
 * @throws {ProviderAPIError} If the request fails or the stream reports an error.
 */
export async function* streamGoogleSpeech(
  params: SpeechParams,
  apiKey: string | undefined,
  options: GoogleAudioRequestOptions = {}
): AsyncGenerator<AudioStreamChunk> {
  const key = requireApiKey(apiKey, 'Streaming Text-to-Speech')
  const request = mapToGoogleSpeechRequest(params, true)
  const signal = options.signal

  try {
    const response = await googleFetch(`${GOOGLE_API_BASE_URL}/interactions`, key, 'Streaming Text-to-Speech', {
      method: 'POST',
      body: JSON.stringify(request),
      signal
    })
    if (!response.body) throw new MappingError('Streaming response body is null.', Provider.Google)

    for await (const data of readSseData(response.body)) {
      if (signal?.aborted) return
      if (data === '[DONE]') break

      let json: unknown
      try {
        json = JSON.parse(data)
      } catch (error) {
        throw new MappingError('A stream event was not valid JSON.', Provider.Google, 'streamGoogleSpeech', error)
      }
      const event = StreamEventSchema.safeParse(json)
      if (!event.success) {
        throw new MappingError('Unexpected stream event structure.', Provider.Google, 'streamGoogleSpeech', event.error)
      }

      if (event.data.event_type === 'error' || event.data.error !== undefined) {
        const code = event.data.error?.code
        throw new ProviderAPIError(
          `Google Streaming Text-to-Speech failed: ${event.data.error?.message ?? 'unknown stream error'}`,
          Provider.Google,
          undefined,
          code === undefined ? undefined : String(code)
        )
      }
      const delta = event.data.delta
      if (event.data.event_type === 'step.delta' && delta?.type === 'audio' && delta.data) {
        yield { type: 'audio_chunk', data: Buffer.from(delta.data, 'base64') }
      }
    }
    if (!signal?.aborted) yield { type: 'audio_stop' }
  } catch (error) {
    // A cancelled request is not a failure: end the stream quietly.
    if (signal?.aborted) return
    if (error instanceof RosettaAIError) throw error
    const message = error instanceof Error ? error.message : String(error)
    throw new ProviderAPIError(
      `Google Streaming Text-to-Speech failed: ${message}`,
      Provider.Google,
      undefined,
      undefined,
      undefined,
      error
    )
  }
}

/** Maps a voice from Google's catalog to Rosetta's provider-agnostic shape. */
function mapFromGoogleVoice(voice: GoogleVoice): RosettaVoice {
  const labelSources: Record<string, string | undefined> = {
    language: voice.language_code,
    region: voice.region_code,
    accent: voice.accent,
    gender: voice.gender,
    pitch: voice.pitch,
    persona: voice.persona,
    context: voice.context
  }
  const labels: Record<string, string> = {}
  for (const [key, value] of Object.entries(labelSources)) {
    if (value !== undefined && value.length > 0) labels[key] = value
  }
  return {
    id: voice.id,
    name: voice.display_name ?? voice.id,
    labels: Object.keys(labels).length > 0 ? labels : undefined,
    category: voice.type,
    description: voice.description,
    // Anything other than a prebuilt catalog voice was created in the caller's project.
    owned: voice.type === undefined ? undefined : voice.type !== 'prebuilt',
    provider: Provider.Google,
    rawData: voice
  }
}

/**
 * Lists the voices a Gemini API key can use: the project's own stored voices first, then
 * Google's prebuilt catalog. Follows pagination to the end. Google returns no preview audio
 * when listing, so `previewUrl` is never set.
 *
 * @param apiKey Gemini API key.
 * @param options Optional transport options.
 * @returns Every available voice.
 * @throws {ConfigurationError} If no API key is available.
 * @throws {ProviderAPIError} If a request fails or Google returns an error.
 * @throws {MappingError} If a response cannot be parsed.
 */
export async function listGoogleVoices(
  apiKey: string | undefined,
  options: GoogleAudioRequestOptions = {}
): Promise<RosettaVoiceList> {
  const key = requireApiKey(apiKey, 'Voice Listing')
  const voices: RosettaVoice[] = []
  const seenTokens = new Set<string>()
  let pageToken: string | undefined

  for (let page = 0; page < VOICES_MAX_PAGES; page++) {
    const url = new URL(`${GOOGLE_API_BASE_URL}/voices`)
    url.searchParams.set('page_size', String(VOICES_PAGE_SIZE))
    if (pageToken) url.searchParams.set('page_token', pageToken)

    const response = await googleFetch(url.toString(), key, 'Voice Listing', { method: 'GET', signal: options.signal })
    let body: unknown
    try {
      body = await response.json()
    } catch (error) {
      throw new MappingError('The response was not valid JSON.', Provider.Google, 'listGoogleVoices', error)
    }
    const parsed = ListVoicesResponseSchema.safeParse(body)
    if (!parsed.success) {
      throw new MappingError(
        'Unexpected voice list response structure.',
        Provider.Google,
        'listGoogleVoices',
        parsed.error
      )
    }

    voices.push(...(parsed.data.voices ?? []).map(mapFromGoogleVoice))
    pageToken = parsed.data.next_page_token
    // Stop at the last page, and on a repeated token rather than requesting the same page again.
    if (!pageToken || seenTokens.has(pageToken)) break
    seenTokens.add(pageToken)
  }

  return { object: 'list', data: voices }
}
