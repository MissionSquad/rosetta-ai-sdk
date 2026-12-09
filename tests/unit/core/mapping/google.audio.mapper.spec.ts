import {
  DEFAULT_GOOGLE_TTS_MODEL,
  generateGoogleSpeech,
  listGoogleVoices,
  mapFromGoogleSpeechResponse,
  mapToGoogleSpeechRequest,
  streamGoogleSpeech
} from '../../../../src/core/mapping/google.audio.mapper'
import { RosettaAI } from '../../../../src/core/rosetta-ai'
import { AudioStreamChunk, Provider, SpeechParams } from '../../../../src/types'
import { ConfigurationError, MappingError, ProviderAPIError, UnsupportedFeatureError } from '../../../../src/errors'

const mockFetch = jest.fn()
const realFetch = global.fetch

const API_KEY = 'test-google-key'
const INTERACTIONS_URL = 'https://generativelanguage.googleapis.com/v1beta/interactions'

function speech(overrides: Partial<SpeechParams> = {}): SpeechParams {
  return {
    provider: Provider.Google,
    model: 'gemini-3.8-flash-tts',
    input: 'Have a wonderful day!',
    voice: 'Kore',
    ...overrides
  }
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

/** Builds an SSE response whose body arrives in the given chunks. */
function sse(chunks: string[]): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    }
  })
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
}

function sseEvent(name: string, data: unknown): string {
  return `event: ${name}\ndata: ${typeof data === 'string' ? data : JSON.stringify(data)}\n\n`
}

function audioDelta(bytes: string): string {
  return sseEvent('step.delta', {
    index: 0,
    delta: { type: 'audio', data: Buffer.from(bytes).toString('base64') },
    event_type: 'step.delta'
  })
}

async function collect(stream: AsyncIterable<AudioStreamChunk>): Promise<AudioStreamChunk[]> {
  const chunks: AudioStreamChunk[] = []
  for await (const chunk of stream) chunks.push(chunk)
  return chunks
}

function sentBody(call = 0): Record<string, unknown> {
  return JSON.parse(mockFetch.mock.calls[call][1].body)
}

beforeEach(() => {
  mockFetch.mockReset()
  global.fetch = mockFetch
})

afterAll(() => {
  global.fetch = realFetch
})

describe('mapToGoogleSpeechRequest', () => {
  it('builds the documented single-speaker request', () => {
    expect(mapToGoogleSpeechRequest(speech(), false)).toEqual({
      model: 'gemini-3.8-flash-tts',
      input: [{ type: 'user_input', content: [{ type: 'text', text: 'Have a wonderful day!' }] }],
      response_format: { type: 'audio' },
      generation_config: { speech_config: [{ voice: 'Kore' }] }
    })
  })

  it('strips the models/ prefix the model list adds', () => {
    expect(mapToGoogleSpeechRequest(speech({ model: 'models/gemini-3.8-flash-lite-tts' }), false).model).toBe(
      'gemini-3.8-flash-lite-tts'
    )
  })

  it('sets stream only for streaming requests', () => {
    expect(mapToGoogleSpeechRequest(speech(), true).stream).toBe(true)
    expect(mapToGoogleSpeechRequest(speech(), false)).not.toHaveProperty('stream')
  })

  it.each([
    ['wav', 'audio/wav'],
    ['pcm', 'audio/l16'],
    ['mulaw', 'audio/mulaw'],
    ['alaw', 'audio/alaw']
  ] as const)('maps the %s format to %s', (format, mimeType) => {
    expect(mapToGoogleSpeechRequest(speech({ responseFormat: format }), false).response_format).toEqual({
      type: 'audio',
      mime_type: mimeType
    })
  })

  it.each(['mp3', 'opus', 'aac', 'flac'] as const)('rejects the %s format Gemini TTS cannot produce', format => {
    expect(() => mapToGoogleSpeechRequest(speech({ responseFormat: format }), false)).toThrow(UnsupportedFeatureError)
  })

  it('passes a style instruction as a speech_metadata annotation, not as spoken text', () => {
    const request = mapToGoogleSpeechRequest(speech({ ttsOptions: { style: ' cheerful and friendly ' } }), false)
    expect(request.input[0].content[0]).toEqual({
      type: 'text',
      text: 'Have a wonderful day!',
      annotations: [{ type: 'speech_metadata', style: 'cheerful and friendly' }]
    })
  })

  it('ignores a non-string style such as an ElevenLabs numeric style', () => {
    const request = mapToGoogleSpeechRequest(speech({ ttsOptions: { style: 0.4 } }), false)
    expect(request.input[0].content[0]).not.toHaveProperty('annotations')
  })

  it('passes a valid sample rate and drops an invalid one', () => {
    expect(
      mapToGoogleSpeechRequest(speech({ responseFormat: 'pcm', ttsOptions: { sampleRate: 16000 } }), false)
        .response_format
    ).toEqual({ type: 'audio', mime_type: 'audio/l16', sample_rate: 16000 })
    expect(mapToGoogleSpeechRequest(speech({ ttsOptions: { sampleRate: -1 } }), false).response_format).toEqual({
      type: 'audio'
    })
    expect(mapToGoogleSpeechRequest(speech({ ttsOptions: { sampleRate: '16000' } }), false).response_format).toEqual({
      type: 'audio'
    })
  })

  it('warns that speed is ignored', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined)
    mapToGoogleSpeechRequest(speech({ speed: 1.5 }), false)
    expect(warn).toHaveBeenCalledTimes(1)
    warn.mockRestore()
  })

  it.each([
    ['model', { model: undefined }],
    ['voice', { voice: '  ' }],
    ['input', { input: '' }]
  ] as const)('requires a %s', (_field, overrides) => {
    expect(() => mapToGoogleSpeechRequest(speech(overrides), false)).toThrow(MappingError)
  })
})

describe('mapFromGoogleSpeechResponse', () => {
  it('decodes the last audio block of the model output', () => {
    const body = {
      id: 'int_1',
      status: 'completed',
      steps: [
        { type: 'user_input', content: [{ type: 'text', text: 'hi' }] },
        {
          type: 'model_output',
          content: [
            { type: 'audio', data: Buffer.from('first').toString('base64'), mime_type: 'audio/wav' },
            { type: 'audio', data: Buffer.from('last').toString('base64'), mime_type: 'audio/wav' }
          ]
        }
      ]
    }
    expect(mapFromGoogleSpeechResponse(body).toString()).toBe('last')
  })

  it('throws when the response carries no audio', () => {
    expect(() =>
      mapFromGoogleSpeechResponse({ steps: [{ type: 'model_output', content: [{ type: 'text', text: 'hm' }] }] })
    ).toThrow(MappingError)
    expect(() => mapFromGoogleSpeechResponse({ steps: [] })).toThrow(MappingError)
  })

  it('throws on an unexpected response shape', () => {
    expect(() => mapFromGoogleSpeechResponse({ output: 'nope' })).toThrow(MappingError)
    expect(() => mapFromGoogleSpeechResponse(null)).toThrow(MappingError)
  })
})

describe('generateGoogleSpeech', () => {
  it('posts to the Interactions API with the key in a header and returns the audio', async () => {
    mockFetch.mockResolvedValue(
      json({
        steps: [{ type: 'model_output', content: [{ type: 'audio', data: Buffer.from('RIFF').toString('base64') }] }]
      })
    )
    const audio = await generateGoogleSpeech(speech(), API_KEY)

    expect(audio.toString()).toBe('RIFF')
    expect(mockFetch).toHaveBeenCalledTimes(1)
    const [url, init] = mockFetch.mock.calls[0]
    expect(url).toBe(INTERACTIONS_URL)
    expect(url).not.toContain(API_KEY)
    expect(init.method).toBe('POST')
    expect(init.redirect).toBe('error')
    expect(init.headers['x-goog-api-key']).toBe(API_KEY)
    expect(sentBody()).not.toHaveProperty('stream')
  })

  it('requires an API key', async () => {
    await expect(generateGoogleSpeech(speech(), undefined)).rejects.toThrow(ConfigurationError)
    expect(mockFetch).not.toHaveBeenCalled()
  })

  it('reports Google error envelopes with status and code', async () => {
    mockFetch.mockResolvedValue(json({ error: { code: 'model_not_found', message: 'No such model.' } }, 404))
    const failure = await generateGoogleSpeech(speech(), API_KEY).catch((error: unknown) => error)
    expect(failure).toBeInstanceOf(ProviderAPIError)
    expect(failure).toMatchObject({ statusCode: 404, errorCode: 'model_not_found' })
    expect((failure as Error).message).toContain('No such model.')
  })

  it('reports a non-JSON error body by status', async () => {
    mockFetch.mockResolvedValue(new Response('<html>bad gateway</html>', { status: 502 }))
    const failure = await generateGoogleSpeech(speech(), API_KEY).catch((error: unknown) => error)
    expect(failure).toBeInstanceOf(ProviderAPIError)
    expect(failure).toMatchObject({ statusCode: 502 })
    expect((failure as Error).message).toContain('HTTP 502')
  })

  it('wraps network failures', async () => {
    mockFetch.mockRejectedValue(new TypeError('fetch failed'))
    await expect(generateGoogleSpeech(speech(), API_KEY)).rejects.toThrow(ProviderAPIError)
  })

  it('does not send a request for an unsupported format', async () => {
    await expect(generateGoogleSpeech(speech({ responseFormat: 'mp3' }), API_KEY)).rejects.toThrow(
      UnsupportedFeatureError
    )
    expect(mockFetch).not.toHaveBeenCalled()
  })
})

describe('streamGoogleSpeech', () => {
  it('yields audio deltas in order, then audio_stop', async () => {
    mockFetch.mockResolvedValue(
      sse([
        sseEvent('interaction.created', { interaction: { id: 'int_1' }, event_type: 'interaction.created' }),
        sseEvent('step.start', { index: 0, step: { type: 'model_output' }, event_type: 'step.start' }),
        audioDelta('one'),
        audioDelta('two'),
        sseEvent('step.stop', { index: 0, event_type: 'step.stop' }),
        sseEvent('interaction.completed', { interaction: { id: 'int_1' }, event_type: 'interaction.completed' }),
        sseEvent('done', '[DONE]')
      ])
    )
    const chunks = await collect(streamGoogleSpeech(speech(), API_KEY))

    expect(chunks.map(chunk => (chunk.type === 'audio_chunk' ? chunk.data.toString() : chunk.type))).toEqual([
      'one',
      'two',
      'audio_stop'
    ])
    expect(sentBody().stream).toBe(true)
  })

  it('reassembles events split across network chunks and CRLF line endings', async () => {
    const whole = (audioDelta('alpha') + audioDelta('beta') + sseEvent('done', '[DONE]')).replace(/\n/g, '\r\n')
    const pieces = [whole.slice(0, 7), whole.slice(7, 40), whole.slice(40, 41), whole.slice(41)]
    mockFetch.mockResolvedValue(sse(pieces))
    const chunks = await collect(streamGoogleSpeech(speech(), API_KEY))
    expect(chunks.map(chunk => (chunk.type === 'audio_chunk' ? chunk.data.toString() : chunk.type))).toEqual([
      'alpha',
      'beta',
      'audio_stop'
    ])
  })

  it('ignores non-audio deltas and events after [DONE]', async () => {
    mockFetch.mockResolvedValue(
      sse([
        sseEvent('step.delta', { index: 0, delta: { type: 'text', text: 'hi' }, event_type: 'step.delta' }),
        audioDelta('only'),
        sseEvent('done', '[DONE]'),
        audioDelta('late')
      ])
    )
    const chunks = await collect(streamGoogleSpeech(speech(), API_KEY))
    expect(chunks).toHaveLength(2)
    expect(chunks[1]).toEqual({ type: 'audio_stop' })
  })

  it('ends with audio_stop when the body closes without a [DONE] sentinel', async () => {
    mockFetch.mockResolvedValue(sse([audioDelta('tail').trimEnd()]))
    const chunks = await collect(streamGoogleSpeech(speech(), API_KEY))
    expect(chunks.map(chunk => chunk.type)).toEqual(['audio_chunk', 'audio_stop'])
  })

  it('throws on a stream error event', async () => {
    mockFetch.mockResolvedValue(
      sse([
        audioDelta('partial'),
        sseEvent('error', { error: { message: 'Upstream timed out.', code: 'gateway_timeout' }, event_type: 'error' })
      ])
    )
    const received: AudioStreamChunk[] = []
    const failure = await (async () => {
      for await (const chunk of streamGoogleSpeech(speech(), API_KEY)) received.push(chunk)
    })().catch((error: unknown) => error)

    expect(received.map(chunk => chunk.type)).toEqual(['audio_chunk'])
    expect(failure).toBeInstanceOf(ProviderAPIError)
    expect(failure).toMatchObject({ errorCode: 'gateway_timeout' })
  })

  it('throws on an event that is not JSON', async () => {
    mockFetch.mockResolvedValue(sse([sseEvent('step.delta', '{not json')]))
    await expect(collect(streamGoogleSpeech(speech(), API_KEY))).rejects.toThrow(MappingError)
  })

  it('throws on a non-2xx response before any audio', async () => {
    mockFetch.mockResolvedValue(json({ error: { code: 'authentication', message: 'Bad key.' } }, 401))
    await expect(collect(streamGoogleSpeech(speech(), API_KEY))).rejects.toMatchObject({ statusCode: 401 })
  })

  it('ends quietly, without audio_stop, when aborted mid-stream', async () => {
    const controller = new AbortController()
    mockFetch.mockResolvedValue(sse([audioDelta('one'), audioDelta('two'), sseEvent('done', '[DONE]')]))
    const received: AudioStreamChunk[] = []
    for await (const chunk of streamGoogleSpeech(speech(), API_KEY, { signal: controller.signal })) {
      received.push(chunk)
      controller.abort()
    }
    expect(received.map(chunk => chunk.type)).toEqual(['audio_chunk'])
    expect(mockFetch.mock.calls[0][1].signal).toBe(controller.signal)
  })

  it('ends quietly when the request itself is aborted', async () => {
    const controller = new AbortController()
    controller.abort()
    mockFetch.mockRejectedValue(new DOMException('This operation was aborted', 'AbortError'))
    await expect(collect(streamGoogleSpeech(speech(), API_KEY, { signal: controller.signal }))).resolves.toEqual([])
  })
})

describe('listGoogleVoices', () => {
  const kore = {
    type: 'prebuilt',
    id: 'Kore',
    display_name: 'Kore',
    description: 'Firm',
    language_code: 'en-US',
    region_code: 'US',
    accent: 'American',
    persona: 'Warm, Friendly',
    context: 'Conversational',
    gender: 'female',
    pitch: 'medium'
  }

  it('maps a catalog voice to the provider-agnostic shape', async () => {
    mockFetch.mockResolvedValue(json({ voices: [kore] }))
    const list = await listGoogleVoices(API_KEY)

    expect(list).toEqual({
      object: 'list',
      data: [
        {
          id: 'Kore',
          name: 'Kore',
          labels: {
            language: 'en-US',
            region: 'US',
            accent: 'American',
            gender: 'female',
            pitch: 'medium',
            persona: 'Warm, Friendly',
            context: 'Conversational'
          },
          category: 'prebuilt',
          description: 'Firm',
          owned: false,
          provider: Provider.Google,
          rawData: kore
        }
      ]
    })
    const [url, init] = mockFetch.mock.calls[0]
    expect(url).toBe('https://generativelanguage.googleapis.com/v1beta/voices?page_size=1000')
    expect(init.method).toBe('GET')
    expect(init.redirect).toBe('error')
    expect(init.headers['x-goog-api-key']).toBe(API_KEY)
  })

  it('marks custom voices as owned and falls back to the id for a missing name', async () => {
    mockFetch.mockResolvedValue(json({ voices: [{ id: 'voice_abc', type: 'prompted' }] }))
    const [voice] = (await listGoogleVoices(API_KEY)).data
    expect(voice).toMatchObject({ id: 'voice_abc', name: 'voice_abc', owned: true, category: 'prompted' })
    expect(voice.labels).toBeUndefined()
  })

  it('follows pagination to the last page', async () => {
    mockFetch
      .mockResolvedValueOnce(json({ voices: [{ id: 'voice_mine', type: 'replicated' }], next_page_token: 'page two' }))
      .mockResolvedValueOnce(json({ voices: [kore], next_page_token: '' }))
    const list = await listGoogleVoices(API_KEY)

    expect(list.data.map(voice => voice.id)).toEqual(['voice_mine', 'Kore'])
    expect(mockFetch).toHaveBeenCalledTimes(2)
    expect(mockFetch.mock.calls[1][0]).toBe(
      'https://generativelanguage.googleapis.com/v1beta/voices?page_size=1000&page_token=page+two'
    )
  })

  it('stops when the endpoint repeats a page token', async () => {
    mockFetch.mockImplementation(async () => json({ voices: [kore], next_page_token: 'same' }))
    const list = await listGoogleVoices(API_KEY)
    expect(mockFetch).toHaveBeenCalledTimes(2)
    expect(list.data).toHaveLength(2)
  })

  it('returns an empty list when the account has no voices field', async () => {
    mockFetch.mockResolvedValue(json({}))
    await expect(listGoogleVoices(API_KEY)).resolves.toEqual({ object: 'list', data: [] })
  })

  it('requires an API key', async () => {
    await expect(listGoogleVoices(undefined)).rejects.toThrow(ConfigurationError)
  })

  it('reports API errors and malformed responses', async () => {
    mockFetch.mockResolvedValueOnce(json({ error: { code: 'permission_denied', message: 'Denied.' } }, 403))
    await expect(listGoogleVoices(API_KEY)).rejects.toMatchObject({ statusCode: 403, errorCode: 'permission_denied' })
    mockFetch.mockResolvedValueOnce(json({ voices: [{ display_name: 'no id' }] }))
    await expect(listGoogleVoices(API_KEY)).rejects.toThrow(MappingError)
  })
})

describe('RosettaAI Google speech wiring', () => {
  const rosetta = (): RosettaAI => new RosettaAI({ googleApiKey: API_KEY })

  it('lists Google voices', async () => {
    mockFetch.mockResolvedValue(json({ voices: [{ id: 'Puck', type: 'prebuilt' }] }))
    const list = await rosetta().listVoices(Provider.Google)
    expect(list.data.map(voice => voice.id)).toEqual(['Puck'])
  })

  it('generates speech with the default Google TTS model', async () => {
    mockFetch.mockResolvedValue(
      json({
        steps: [{ type: 'model_output', content: [{ type: 'audio', data: Buffer.from('wav').toString('base64') }] }]
      })
    )
    const audio = await rosetta().generateSpeech({ provider: Provider.Google, input: 'Hello', voice: 'Kore' })
    expect(audio.toString()).toBe('wav')
    expect(sentBody().model).toBe(DEFAULT_GOOGLE_TTS_MODEL)
  })

  it('streams speech and reports failures as an error chunk', async () => {
    mockFetch.mockResolvedValueOnce(sse([audioDelta('pcm'), sseEvent('done', '[DONE]')]))
    const ok = await collect(rosetta().streamSpeech({ provider: Provider.Google, input: 'Hello', voice: 'Kore' }))
    expect(ok.map(chunk => chunk.type)).toEqual(['audio_chunk', 'audio_stop'])

    mockFetch.mockResolvedValueOnce(json({ error: { code: 'quota_exceeded', message: 'Quota.' } }, 429))
    const failed = await collect(rosetta().streamSpeech({ provider: Provider.Google, input: 'Hello', voice: 'Kore' }))
    expect(failed).toHaveLength(1)
    expect(failed[0].type).toBe('error')
  })

  it('rejects telephony formats for OpenAI instead of sending them', async () => {
    const openai = new RosettaAI({ openaiApiKey: 'test-openai-key' })
    await expect(
      openai.generateSpeech({ provider: Provider.OpenAI, input: 'Hello', voice: 'alloy', responseFormat: 'mulaw' })
    ).rejects.toThrow(UnsupportedFeatureError)
    expect(mockFetch).not.toHaveBeenCalled()
  })
})
