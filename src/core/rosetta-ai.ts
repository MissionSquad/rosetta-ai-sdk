import Anthropic from '@anthropic-ai/sdk'
import {
  GoogleGenAI,
  GenerateContentParameters,
  EmbedContentParameters
} from '@google/genai'
import Groq from 'groq-sdk'
import OpenAI, { AzureOpenAI } from 'openai'

import { config as dotenvConfig } from 'dotenv'

import { nanoid } from 'nanoid'
import {
  GenerateContentResponse as GoogleGenerateContentResponse
} from '@google/genai'
import {
  Provider,
  ProviderKey,
  RosettaAIConfig,
  GenerateParams,
  GenerateResult,
  DecisionParams,
  DecisionResult,
  EmbedParams,
  EmbedResult,
  SpeechParams,
  AudioStreamChunk,
  TranscribeParams,
  TranslateParams,
  TranscriptionResult,
  StreamChunk,
  CancellableAsyncIterable,
  RosettaModelList,
  ModelListingSourceConfig,
  RosettaVoiceList,
  CreateResponseParams,
  ResponseResult,
  ResponsesStreamChunk
} from '../types'
import { OpenAICompletion, OpenAICompletionChoice } from '../types/openai.types' // Import the new types
import { ConfigurationError, ProviderAPIError, UnsupportedFeatureError, RosettaAIError, MappingError } from '../errors'
import { CustomProviderConfig } from '../types/custom.types'
import { InferenceCall } from './inference-lifecycle'

// Import Mappers and Interface
import { IProviderMapper } from './mapping/base.mapper'
import { AnthropicMapper } from './mapping/anthropic.mapper'
import { GeminiDecisionMapper } from './mapping/systemone.mapper'
import { GoogleMapper } from './mapping/google.mapper'
import { GroqMapper } from './mapping/groq.mapper'
import { OpenAIMapper } from './mapping/openai.mapper'
import { AzureOpenAIMapper } from './mapping/azure.openai.mapper'
import { mapTokenUsage, parseStructuredOutput } from './mapping/common.utils'

import { prepareAudioUpload } from './utils'
import { listModelsForProvider } from './listing/model.lister'
import { mergeAnthropicBetas } from './mapping/anthropic.capabilities'
import * as GroqAudioMapper from './mapping/groq.audio.mapper'
import * as GoogleAudioMapper from './mapping/google.audio.mapper'
import * as OpenAIResponsesMapper from './mapping/openai.responses.mapper'
import {
  generateViaOpenAIResponses,
  mapOpenAIResponsesChatStream,
  mapToOpenAIResponsesChatParams,
  shouldUseOpenAIResponsesApi
} from './mapping/openai.responses.chat'
import {
  normalizeGenerateResultThinking,
  normalizeResponsesThinkingStream,
  normalizeThinkingStream
} from './streaming/thinking-normalizer'

dotenvConfig()

// --- Type Guard Functions ---

function isOpenAICompletion(response: unknown): response is OpenAI.Chat.Completions.ChatCompletion {
  return (
    typeof response === 'object' &&
    response !== null &&
    'id' in response &&
    'choices' in response &&
    'created' in response &&
    'model' in response &&
    'object' in response &&
    (response as any).object === 'chat.completion'
  )
}

function isAnthropicMessage(response: unknown): response is Anthropic.Messages.Message {
  return (
    typeof response === 'object' &&
    response !== null &&
    'id' in response &&
    'content' in response &&
    'model' in response &&
    'role' in response &&
    (response as any).role === 'assistant' &&
    'type' in response &&
    (response as any).type === 'message'
  )
}

function isGoogleGenerateContentResponse(
  response: unknown
): response is GoogleGenerateContentResponse {
  return (
    typeof response === 'object' &&
    response !== null &&
    'candidates' in response &&
    typeof (response as any).candidates === 'object'
  )
}

/**
 * RosettaAI: Unified SDK for Interacting with Multiple AI Providers.
 */
export class RosettaAI {
  /** @internal The configuration used by the client instance. */
  readonly config: RosettaAIConfig
  private _openAICompletions: boolean = false // Add this field
  private anthropicClient?: Anthropic
  private googleClient?: GoogleGenAI
  private groqClient?: Groq
  private openAIClient?: OpenAI
  private azureOpenAIClient?: AzureOpenAI
  /** @internal Map holding initialized provider mappers (built-in and custom). */
  private mappers: Map<ProviderKey, IProviderMapper> // Use ProviderKey
  /** @internal Map holding custom provider configurations. */
  private customProviderConfigs: Map<string, CustomProviderConfig>
  /** @internal Map holding API keys for custom providers. */
  private customApiKeys: Map<string, string | undefined>

  /** Creates an instance of the RosettaAI client. */
  constructor(config: RosettaAIConfig = {}) {
    const loadEnv = (key: string): string | undefined => process.env[key]

    // Load configuration, prioritizing constructor args > env vars
    this.config = {
      inferenceLifecycle: config.inferenceLifecycle,
      anthropicApiKey: config.anthropicApiKey ?? loadEnv('ANTHROPIC_API_KEY'),
      googleApiKey: config.googleApiKey ?? loadEnv('GOOGLE_API_KEY'),
      googleVertexAIProject: config.googleVertexAIProject ?? loadEnv('GOOGLE_CLOUD_PROJECT'),
      googleVertexAILocation: config.googleVertexAILocation ?? loadEnv('GOOGLE_CLOUD_LOCATION'),
      groqApiKey: config.groqApiKey ?? loadEnv('GROQ_API_KEY'),
      openaiApiKey: config.openaiApiKey ?? loadEnv('OPENAI_API_KEY'),
      azureOpenAIApiKey: config.azureOpenAIApiKey ?? loadEnv('AZURE_OPENAI_API_KEY'),
      azureOpenAIEndpoint: config.azureOpenAIEndpoint ?? loadEnv('AZURE_OPENAI_ENDPOINT'),
      azureOpenAIDefaultChatDeploymentName:
        config.azureOpenAIDefaultChatDeploymentName ?? loadEnv('AZURE_OPENAI_DEPLOYMENT_NAME'),
      azureOpenAIDefaultEmbeddingDeploymentName:
        config.azureOpenAIDefaultEmbeddingDeploymentName ?? loadEnv('ROSETTA_AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME'),
      azureOpenAIApiVersion: config.azureOpenAIApiVersion ?? loadEnv('AZURE_OPENAI_API_VERSION'),
      defaultModels: {
        [Provider.Anthropic]: config.defaultModels?.[Provider.Anthropic] ?? loadEnv('ROSETTA_DEFAULT_ANTHROPIC_MODEL'),
        [Provider.Google]: config.defaultModels?.[Provider.Google] ?? loadEnv('ROSETTA_DEFAULT_GOOGLE_MODEL'),
        [Provider.Groq]: config.defaultModels?.[Provider.Groq] ?? loadEnv('ROSETTA_DEFAULT_GROQ_MODEL'),
        [Provider.OpenAI]: config.defaultModels?.[Provider.OpenAI] ?? loadEnv('ROSETTA_DEFAULT_OPENAI_MODEL'),
        ...config.defaultModels
      },
      defaultEmbeddingModels: {
        [Provider.Google]:
          config.defaultEmbeddingModels?.[Provider.Google] ?? loadEnv('ROSETTA_DEFAULT_EMBEDDING_GOOGLE_MODEL'),
        [Provider.OpenAI]:
          config.defaultEmbeddingModels?.[Provider.OpenAI] ?? loadEnv('ROSETTA_DEFAULT_EMBEDDING_OPENAI_MODEL'),
        [Provider.Groq]:
          config.defaultEmbeddingModels?.[Provider.Groq] ?? loadEnv('ROSETTA_DEFAULT_EMBEDDING_GROQ_MODEL'),
        ...config.defaultEmbeddingModels
      },
      defaultTtsModels: {
        [Provider.OpenAI]: config.defaultTtsModels?.[Provider.OpenAI] ?? loadEnv('ROSETTA_DEFAULT_TTS_OPENAI_MODEL'),
        [Provider.Groq]: config.defaultTtsModels?.[Provider.Groq] ?? loadEnv('ROSETTA_DEFAULT_TTS_GROQ_MODEL'),
        [Provider.Google]:
          config.defaultTtsModels?.[Provider.Google] ?? loadEnv('ROSETTA_DEFAULT_TTS_GOOGLE_MODEL'),
        ...config.defaultTtsModels
      },
      defaultSttModels: {
        [Provider.OpenAI]: config.defaultSttModels?.[Provider.OpenAI] ?? loadEnv('ROSETTA_DEFAULT_STT_OPENAI_MODEL'),
        [Provider.Groq]: config.defaultSttModels?.[Provider.Groq] ?? loadEnv('ROSETTA_DEFAULT_STT_GROQ_MODEL'),
        ...config.defaultSttModels
      },
      providerOptions: config.providerOptions,
      defaultMaxRetries: config.defaultMaxRetries ?? 2,
      defaultTimeoutMs: config.defaultTimeoutMs ?? 60 * 1000,
      modelListingConfig: config.modelListingConfig,
      customProviders: config.customProviders ?? [],
      openAICompletions: config.openAICompletions ?? false // Add this
    }
    this._openAICompletions = this.config.openAICompletions ?? false // Store it

    this.mappers = new Map<ProviderKey, IProviderMapper>()
    this.customProviderConfigs = new Map<string, CustomProviderConfig>()
    this.customApiKeys = new Map<string, string | undefined>()

    this.initializeClients()
    this.initializeMappers() // Initialize built-in mappers
    this.initializeCustomProviders() // Initialize custom providers
    this.validateConfiguration()
  }

  /** @internal Initializes built-in provider clients based on configuration. */
  private initializeClients(): void {
    // Anthropic
    if (this.config.anthropicApiKey) {
      this.anthropicClient = new Anthropic({
        apiKey: this.config.anthropicApiKey,
        baseURL: this.config.providerOptions?.[Provider.Anthropic]?.baseURL,
        maxRetries: this.config.defaultMaxRetries,
        timeout: this.config.defaultTimeoutMs
      })
    }

    // Google - support both Gemini API (with API key) and Vertex AI
    const providerOptions = this.config.providerOptions?.[Provider.Google] ?? {}
    const useVertexAI = providerOptions.googleVertexAI ?? false

    if (useVertexAI) {
      // Vertex AI mode
      const project = providerOptions.googleVertexAIProject ?? this.config.googleVertexAIProject
      const location = providerOptions.googleVertexAILocation ?? this.config.googleVertexAILocation

      if (project && location) {
        this.googleClient = new GoogleGenAI({
          vertexai: true,
          project: project,
          location: location,
          apiVersion: providerOptions.googleApiVersion
        })
        console.log(`RosettaAI: Initialized Google Vertex AI client (Project: ${project}, Location: ${location})`)
      } else {
        console.warn('RosettaAI: Vertex AI mode requested but project or location is missing. Google provider unavailable.')
      }
    } else if (this.config.googleApiKey) {
      // Gemini API mode (API key)
      this.googleClient = new GoogleGenAI({
        apiKey: this.config.googleApiKey,
        apiVersion: providerOptions.googleApiVersion
      })
    }

    // Groq
    if (this.config.groqApiKey) {
      try {
        this.groqClient = new Groq({
          apiKey: this.config.groqApiKey,
          baseURL: this.config.providerOptions?.[Provider.Groq]?.baseURL,
          maxRetries: this.config.defaultMaxRetries,
          timeout: this.config.defaultTimeoutMs
        })
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e)
        console.warn(`RosettaAI: Groq init failed: ${message}. Provider unavailable.`)
      }
    }

    // OpenAI / Azure OpenAI
    if (this.config.azureOpenAIEndpoint && this.config.azureOpenAIApiKey && this.config.azureOpenAIApiVersion) {
      try {
        this.azureOpenAIClient = new AzureOpenAI({
          apiKey: this.config.azureOpenAIApiKey,
          endpoint: this.config.azureOpenAIEndpoint,
          apiVersion: this.config.azureOpenAIApiVersion,
          maxRetries: this.config.defaultMaxRetries,
          timeout: this.config.defaultTimeoutMs
        })
        console.log(
          `RosettaAI: Initialized Azure OpenAI client (Endpoint: ${this.config.azureOpenAIEndpoint}, API Version: ${this.config.azureOpenAIApiVersion}).`
        )
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e)
        console.warn(`RosettaAI: Azure OpenAI init failed: ${message}. Ensure endpoint and apiVersion are correct.`)
      }
    } else if (this.config.openaiApiKey) {
      this.openAIClient = new OpenAI({
        apiKey: this.config.openaiApiKey,
        baseURL: this.config.providerOptions?.[Provider.OpenAI]?.baseURL,
        maxRetries: this.config.defaultMaxRetries,
        timeout: this.config.defaultTimeoutMs
      })
      console.log('RosettaAI: Initialized standard OpenAI client.')
    }
  }

  /** @internal Initializes the built-in provider mappers map. */
  private initializeMappers(): void {
    // Built-in mappers are added here
    if (this.anthropicClient) this.mappers.set(Provider.Anthropic, new AnthropicMapper())
    if (this.googleClient) this.mappers.set(Provider.Google, new GoogleMapper())
    if (this.groqClient) this.mappers.set(Provider.Groq, new GroqMapper())
    // Handle OpenAI/Azure selection for the 'openai' provider key
    if (this.azureOpenAIClient) {
      this.mappers.set(Provider.OpenAI, new AzureOpenAIMapper(this.config))
    } else if (this.openAIClient) {
      this.mappers.set(Provider.OpenAI, new OpenAIMapper())
    }
  }

  /** @internal Initializes custom providers from the configuration. */
  private initializeCustomProviders(): void {
    if (!this.config.customProviders) return

    for (const customConfig of this.config.customProviders) {
      const { providerKey, mapper: MapperConstructor, apiKey: configApiKey, baseURL: configBaseURL } = customConfig

      // Validate providerKey
      if (!providerKey || typeof providerKey !== 'string') {
        console.warn(`RosettaAI Warning: Skipping custom provider with invalid providerKey: ${providerKey}`)
        continue
      }
      if (Object.values(Provider).includes(providerKey as Provider) || this.mappers.has(providerKey)) {
        console.warn(
          `RosettaAI Warning: Skipping custom provider. Key '${providerKey}' conflicts with a built-in provider or another custom provider.`
        )
        continue
      }

      // Validate MapperConstructor
      if (typeof MapperConstructor !== 'function' || !MapperConstructor.prototype) {
        console.warn(
          `RosettaAI Warning: Skipping custom provider '${providerKey}'. Invalid mapper constructor provided.`
        )
        continue
      }

      // Load API Key (prioritize config > env)
      const apiKeyEnvVarName = providerKey.replace(/-/g, '_').toUpperCase() + '_API_KEY'
      const apiKey = configApiKey ?? process.env[apiKeyEnvVarName]
      if (!apiKey && customConfig.supportedFeatures.some(f => f !== 'list_models')) {
        // Only warn if key is missing AND provider supports more than just listing models
        console.warn(
          `RosettaAI Warning: API key for custom provider '${providerKey}' not found in config or environment variable '${apiKeyEnvVarName}'. Execution might fail.`
        )
      }

      // Load Base URL (prioritize config > env)
      const baseURLenvVarName = providerKey.replace(/-/g, '_').toUpperCase() + '_BASE_URL'
      const envBaseURL = process.env[baseURLenvVarName]
      const finalBaseURL = configBaseURL ?? envBaseURL
      if (!finalBaseURL && !customConfig.modelListUrl) {
        // Base URL might be optional for some mappers, but required for default model listing if modelListUrl isn't set
        console.warn(
          `RosettaAI Warning: Base URL for custom provider '${providerKey}' not found in config or environment variable '${baseURLenvVarName}'. Default model listing will fail if modelListUrl is not also configured.`
        )
      }

      // Create a mutable copy of the config to pass to the mapper, including the resolved baseURL
      const resolvedCustomConfig = { ...customConfig, baseURL: finalBaseURL }

      try {
        // Instantiate the custom mapper with the resolved config
        const mapperInstance = new MapperConstructor(resolvedCustomConfig)

        // Validate mapper instance provider key matches config
        if (mapperInstance.provider !== providerKey) {
          console.warn(
            `RosettaAI Warning: Custom provider '${providerKey}' mapper instance has mismatched provider property '${mapperInstance.provider}'. Using key from config.`
          )
        }

        // Store mapper, resolved config, and API key
        this.mappers.set(providerKey, mapperInstance)
        this.customProviderConfigs.set(providerKey, resolvedCustomConfig) // Store the config with resolved baseURL
        this.customApiKeys.set(providerKey, apiKey) // Store the loaded key
        console.log(`RosettaAI: Initialized custom provider: ${providerKey}`)
      } catch (error) {
        console.error(`RosettaAI Error: Failed to instantiate custom mapper for provider '${providerKey}':`, error)
      }
    }
  }

  /** @internal Validates necessary configuration is present. */
  private validateConfiguration(): void {
    const configured = this.getConfiguredProviders()
    if (configured.length === 0) {
      throw new ConfigurationError(
        'No AI providers configured. Please provide API keys via constructor or environment variables, or configure custom providers.'
      )
    }
    console.log(`RosettaAI: Active providers: ${configured.join(', ')}`)

    // Specific Azure warnings
    if (this.config.azureOpenAIEndpoint && !this.config.azureOpenAIApiKey && !this.azureOpenAIClient) {
      console.warn(
        'RosettaAI Warning: Azure OpenAI endpoint provided, but API key is missing or invalid. Azure OpenAI client not initialized.'
      )
    }
    if (!this.config.azureOpenAIEndpoint && this.config.azureOpenAIApiKey && !this.azureOpenAIClient) {
      console.warn(
        'RosettaAI Warning: Azure OpenAI API key provided, but endpoint is missing. Azure OpenAI client not initialized.'
      )
    }
    if (this.config.azureOpenAIEndpoint && this.config.azureOpenAIApiKey && !this.config.azureOpenAIApiVersion) {
      console.warn(
        'RosettaAI Warning: Azure OpenAI endpoint and key provided, but API version is missing. Azure OpenAI client not initialized.'
      )
    }
  }

  /** Gets a list of successfully configured provider keys (built-in and custom). */
  public getConfiguredProviders(): ProviderKey[] {
    return Array.from(this.mappers.keys()) // Providers are keys in the mappers map
  }

  /** @internal Gets the mapper instance for a given provider key. */
  private getMapper(providerKey: ProviderKey): IProviderMapper {
    const mapper = this.mappers.get(providerKey)
    if (!mapper) {
      throw this.providerNotConfigured(providerKey)
    }
    return mapper
  }

  /**
   * @internal Gets the underlying SDK client instance for a **built-in** provider.
   * Throws if called for a custom provider or if the provider is not recognized.
   */
  private getClientForProvider(providerKey: ProviderKey): Anthropic | GoogleGenAI | Groq | OpenAI | AzureOpenAI {
    // Convert string provider keys to enum values if possible
    let provider: Provider

    if (typeof providerKey === 'string') {
      // Check if the string matches a built-in provider (case-insensitive)
      const normalizedKey = providerKey.toLowerCase()
      const matchedProvider = Object.values(Provider).find(enumValue => enumValue.toLowerCase() === normalizedKey)

      if (!matchedProvider) {
        throw new RosettaAIError(`Unsupported built-in provider: ${providerKey}`)
      }

      provider = matchedProvider
    } else {
      provider = providerKey
    }

    // Now use the provider enum value to get the client
    switch (provider) {
      case Provider.Anthropic:
        if (!this.anthropicClient) throw this.providerNotConfigured(provider)
        return this.anthropicClient
      case Provider.Google:
        if (!this.googleClient) throw this.providerNotConfigured(provider)
        return this.googleClient // Note: Methods are called on model object, not client directly
      case Provider.Groq:
        if (!this.groqClient) throw this.providerNotConfigured(provider)
        return this.groqClient
      case Provider.OpenAI:
        // Prioritize Azure
        const client = this.azureOpenAIClient ?? this.openAIClient
        if (!client) throw this.providerNotConfigured(provider)
        return client
      default:
        // Ensure exhaustive check works with `never`
        const _e: never = provider
        throw new RosettaAIError(`Unsupported built-in provider: ${_e}`)
    }
  }

  /**
   * @internal Checks if a provider key refers to a built-in provider.
   * Handles both enum values and string representations of enum values.
   */
  private isBuiltInProvider(providerKey: ProviderKey): providerKey is Provider {
    // First check if it's directly a Provider enum value
    if (Object.values(Provider).includes(providerKey as Provider)) {
      return true
    }

    // If it's a string, check if it matches any Provider enum value
    if (typeof providerKey === 'string') {
      // Convert to lowercase for case-insensitive comparison
      const normalizedKey = providerKey.toLowerCase()
      return Object.values(Provider).some(enumValue => enumValue.toLowerCase() === normalizedKey)
    }

    return false
  }

  /**
   * Generates a chat completion (non-streaming).
   * Supports both built-in and custom providers.
   *
   * @param params - The parameters for the generation request.
   * @returns A promise resolving to the generation result.
   * @throws {ConfigurationError} If the provider or model is not configured.
   * @throws {UnsupportedFeatureError} If a requested feature is not supported by the provider.
   * @throws {InvalidToolDefinitionError} If a provided tool definition is invalid.
   * @throws {ToolArgumentValidationError} If the LLM provides invalid arguments for a tool call.
   * @throws {ProviderAPIError} If the provider's API returns an error.
   * @throws {MappingError} If internal mapping fails.
   */
  public async generate(params: GenerateParams): Promise<GenerateResult> {
    const providerKey = params.provider // Now ProviderKey
    let call: InferenceCall | undefined
    try {
      const mapper = this.getMapper(providerKey)
      const isCustom = !this.isBuiltInProvider(providerKey)
      const customConfig = isCustom ? this.customProviderConfigs.get(providerKey) : undefined
      const apiKey = isCustom ? this.customApiKeys.get(providerKey) : undefined

      // Determine model ID (handle custom provider defaults)
      const model =
        params.model ??
        (isCustom ? customConfig?.defaultModel : this.config.defaultModels?.[providerKey as Provider]) ?? // Use default from built-in config if applicable
        undefined // Explicitly undefined if no default found

      if (!model) {
        throw new ConfigurationError(`Model must be specified for provider ${providerKey} (or set a default).`)
      }

      const effectiveParams = { ...params, model, stream: false }
      call = this.createInferenceCall(mapper, providerKey, model, 'generate')
      this.checkUnsupportedFeatures(providerKey, effectiveParams, 'Generate', !!this.azureOpenAIClient)

      // gpt-5.x chat traffic routes through the Responses API: Chat Completions rejects function
      // tools combined with reasoning on gpt-5.4+ (gpt-5.6 requires an explicit
      // reasoning_effort 'none' merely to attach tools) and never discloses reasoning content.
      // Azure deployments keep the Chat Completions path.
      if (providerKey === Provider.OpenAI && !this.azureOpenAIClient && shouldUseOpenAIResponsesApi(effectiveParams)) {
        const client = this.getClientForProvider(providerKey) as OpenAI
        const result = normalizeGenerateResultThinking(
          await generateViaOpenAIResponses(client, effectiveParams, params.tools, call)
        )
        if (this._openAICompletions) {
          result.openAIResponse = this._transformToOpenAIResponse(providerKey, result.rawResponse, result)
        }
        this.applyStructuredOutputParsing(params, result)
        await call?.finish('completed')
        return result
      }

      // --- Map Parameters ---
      // Use mapper.mapToProviderParams if it exists, otherwise pass raw params to executeGenerate
      const mappedParams = mapper.mapToProviderParams ? mapper.mapToProviderParams(effectiveParams) : effectiveParams

      // --- Execute ---
      if (isCustom && mapper.executeGenerate && customConfig) {
        // Custom Provider Execution Path
        const result = normalizeGenerateResultThinking(
          await mapper.executeGenerate(mappedParams, apiKey, customConfig, effectiveParams, call)
        )
        if (this._openAICompletions) {
          result.openAIResponse = this._transformToOpenAIResponse(providerKey, result.rawResponse, result)
        }

        this.applyStructuredOutputParsing(params, result)
        await call?.finish('completed')
        return result
      } else if (this.isBuiltInProvider(providerKey)) {
        // Built-in Provider Execution Path
        const client = this.getClientForProvider(providerKey) // Safe cast here
        let providerResponse: any
        await call?.beforeDispatch()
        call?.markDispatched()

        // Abort is forwarded through the SDK options for every built-in provider;
        // mapper implementations do not need provider-specific cancellation hooks.
        if (providerKey === Provider.Anthropic) {
          // Detect :1m suffix for extended context or use explicit betas from providerOptions
          const is1MContext = params.model?.endsWith(':1m') ?? false
          const betasFromSuffix = is1MContext ? ['context-1m-2025-08-07'] : undefined
          const betasFromOptions = params.providerOptions?.anthropicBetas
          const betas = mergeAnthropicBetas(betasFromOptions ?? betasFromSuffix, model)
          
          if (betas.length > 0) {
            // Use beta API when betas are specified
            providerResponse = await (client as Anthropic).beta.messages.create({
              ...mappedParams,
              betas
            })
          } else {
            // Use regular API when no betas
            providerResponse = await (client as Anthropic).messages.create(mappedParams)
          }
        } else if (providerKey === Provider.Google) {
          // New SDK uses a unified API - no need to distinguish chat vs generateContent
          const googleParams = mappedParams as GenerateContentParameters
          providerResponse = await (client as GoogleGenAI).models.generateContent(googleParams)
        } else if (providerKey === Provider.Groq) {
          providerResponse = await (client as Groq).chat.completions.create(mappedParams)
        } else if (providerKey === Provider.OpenAI) {
          providerResponse = await (client as OpenAI | AzureOpenAI).chat.completions.create(mappedParams)
        } else {
          const _e: never = providerKey
          throw new RosettaAIError(`Unsupported built-in provider: ${_e}`)
        }

        call?.transportComplete()
        // --- Map Response ---
        if (!mapper.mapFromProviderResponse) {
          throw new MappingError(
            `mapFromProviderResponse is required for built-in provider '${providerKey}' but not implemented.`,
            providerKey
          )
        }
        const result = normalizeGenerateResultThinking(
          mapper.mapFromProviderResponse(providerResponse, model, params.tools, call)
        )
        result.rawResponse = providerResponse // Ensure rawResponse is attached

        // --- OpenAI Compliance Transformation (New Logic) ---
        if (this._openAICompletions) {
          result.openAIResponse = this._transformToOpenAIResponse(providerKey, providerResponse, result)
        }

        this.applyStructuredOutputParsing(params, result)
        await call?.finish('completed')
        return result
      } else {
        // Custom provider without executeGenerate or built-in provider without mapFromProviderResponse
        throw new ConfigurationError(
          `Provider '${providerKey}' is not configured correctly for non-streaming generation. Missing required mapper methods.`
        )
      }
    } catch (error) {
      await call?.finish('failed')
      if (call?.isCallbackError(error)) throw error
      // Check if error is already RosettaAIError before wrapping
      if (error instanceof RosettaAIError) {
        throw error
      }
      throw this.wrapProviderError(error, providerKey)
    }
  }

  private applyStructuredOutputParsing(originalParams: GenerateParams, result: GenerateResult): void {
    const parsedContent = parseStructuredOutput(originalParams.responseFormat, result.content)
    if (parsedContent !== undefined) result.parsedContent = parsedContent
  }

  private createInferenceCall(
    mapper: IProviderMapper, provider: ProviderKey, model: string, operation: 'generate' | 'stream' | 'decide'
  ): InferenceCall | undefined {
    if (!this.config.inferenceLifecycle) return undefined
    if (!mapper.supportsInferenceLifecycle) {
      throw new UnsupportedFeatureError(provider, 'inference lifecycle (mapper has not opted in)')
    }
    return new InferenceCall(this.config.inferenceLifecycle, { operation, provider, model })
  }

  private createCancellableStream<T>(
    factory: (signal: AbortSignal, registerAbort: (abortFn: () => void) => void) => AsyncIterable<T>
  ): CancellableAsyncIterable<T> {
    const controller = new AbortController()
    let abortFn: (() => void) | undefined
    let cancelled = false
    let wrapped: AsyncGenerator<T, void, unknown>
    let closeIterator: AsyncGenerator<T, void, unknown>['return']
    let cancelCleanup: Promise<IteratorResult<T, void>> | undefined
    let terminalFailure: { error: unknown } | undefined

    const registerAbort = (fn: () => void) => {
      abortFn = fn
      if (cancelled) abortFn?.()
    }

    const triggerAbort = (reason?: any) => {
      if (cancelled) return
      cancelled = true
      if (!controller.signal.aborted) {
        controller.abort(reason)
      }
      abortFn?.()
      // Close the same iterator even when the consumer is paused at a yielded chunk.
      // cancel() remains synchronous; explicit next/return/throw can await cleanup.
      cancelCleanup = closeIterator(undefined).then(result => {
        // Cleanup may have failed in an already-pending next(), before return()
        // reached the generator. Retain that failure for callers awaiting closure.
        if (terminalFailure) throw terminalFailure.error
        return result
      })
      void cancelCleanup.catch(() => {
        // cancel() is synchronous. Explicit iterator operations join this promise.
      })
    }

    wrapped = (async function* (signal: AbortSignal, source: AsyncIterable<T>) {
      try {
        for await (const chunk of source) {
          if (signal.aborted) {
            triggerAbort()
            break
          }
          yield chunk
        }
      } catch (error) {
        terminalFailure = { error }
        throw error
      } finally {
        if (signal.aborted && !cancelled) {
          triggerAbort()
        }
      }
    })(controller.signal, factory(controller.signal, registerAbort))

    const nextIterator = wrapped.next.bind(wrapped)
    closeIterator = wrapped.return.bind(wrapped)
    const throwIterator = wrapped.throw.bind(wrapped)
    return Object.assign(wrapped, {
      next: async (...args: [] | [unknown]) => {
        if (cancelCleanup) await cancelCleanup
        const result = await nextIterator(...args)
        if (cancelCleanup) await cancelCleanup
        return result
      },
      return: (value: void | PromiseLike<void>) => cancelCleanup ?? closeIterator(value),
      throw: async (error: unknown) => {
        if (cancelCleanup) await cancelCleanup
        return throwIterator(error)
      },
      cancel: triggerAbort,
      signal: controller.signal
    })
  }

  private abortStreamResource(resource: any, reason?: any): void {
    const ignoreAbortFailure = () => {
      // Transport cleanup is best effort; inference settlement owns error reporting.
    }
    try {
      if (!resource) return
      if (typeof resource.abort === 'function') {
        void Promise.resolve(resource.abort(reason)).catch(ignoreAbortFailure)
        return
      }
      if (resource.controller && typeof resource.controller.abort === 'function') {
        void Promise.resolve(resource.controller.abort(reason)).catch(ignoreAbortFailure)
        return
      }
      if (typeof resource.cancel === 'function') {
        void Promise.resolve(resource.cancel(reason)).catch(ignoreAbortFailure)
        return
      }
      if (typeof resource.return === 'function') {
        void Promise.resolve(resource.return(undefined)).catch(ignoreAbortFailure)
        return
      }
      if (resource.body && typeof resource.body.cancel === 'function') {
        void Promise.resolve(resource.body.cancel(reason)).catch(ignoreAbortFailure)
      }
    } catch (abortError) {
      console.warn('Failed to abort stream resource', abortError)
    }
  }

  private async *forwardCancellableStream<T>(
    source: AsyncIterable<T>,
    signal: AbortSignal,
    onAbort?: () => void
  ): AsyncIterable<T> {
    for await (const chunk of source) {
      if (signal.aborted) {
        onAbort?.()
        break
      }
      yield chunk
    }
  }

  /**
   * Generates a streaming response.
   * Supports both built-in and custom providers.
   *
   * @param params - The parameters for the streaming generation request.
   * @returns A cancellable async iterable yielding stream chunks.
   * @throws {ConfigurationError} If the provider or model is not configured (yielded as error chunk).
   * @throws {UnsupportedFeatureError} If a requested feature is not supported (yielded as error chunk).
   * @throws {InvalidToolDefinitionError} If a provided tool definition is invalid (yielded as error chunk).
   * @throws {ToolArgumentValidationError} If the LLM provides invalid arguments for a tool call (yielded as error chunk).
   * @throws {ProviderAPIError} If the provider's API returns an error during setup or streaming (yielded as error chunk).
   * @throws {MappingError} If internal mapping fails during setup or streaming (yielded as error chunk).
   */
  public stream(params: GenerateParams): CancellableAsyncIterable<StreamChunk> {
    return this.createCancellableStream<StreamChunk>((abortSignal, registerAbort) =>
      this.streamInternal(params, abortSignal, registerAbort)
    )
  }

  private async *streamInternal(
    params: GenerateParams,
    abortSignal: AbortSignal,
    registerAbort: (abortFn: () => void) => void
  ): AsyncIterable<StreamChunk> {
    let call: InferenceCall | undefined
    let settled = false
    let messageStop: StreamChunk | undefined
    try {
      const source = this.streamProviderInternal(params, abortSignal, registerAbort, value => { call = value })
      for await (const chunk of normalizeThinkingStream(source)) {
        // Usage trailers may follow the provider stop marker. Do not expose success
        // until the mapper has drained those trailers and accounting has completed.
        if (call && chunk.type === 'message_stop') {
          messageStop = chunk
          continue
        }
        if (chunk.type === 'final_result' || chunk.type === 'error') {
          settled = true
          await call?.finish(abortSignal.aborted ? 'cancelled' : chunk.type === 'error' ? 'failed' : 'completed')
          if (chunk.type === 'final_result' && messageStop) yield messageStop
          messageStop = undefined
        }
        yield chunk
      }
      if (!settled) {
        settled = true
        await call?.finish(abortSignal.aborted ? 'cancelled' : call.transportCompleted ? 'completed' : 'failed')
        if (!abortSignal.aborted && messageStop) yield messageStop
      }
    } finally {
      if (!settled) await call?.finish('cancelled')
    }
  }

  private async *streamProviderInternal(
    params: GenerateParams,
    abortSignal: AbortSignal,
    registerAbort: (abortFn: () => void) => void,
    onCall: (call: InferenceCall | undefined) => void
  ): AsyncIterable<StreamChunk> {
    const providerKey = params.provider // Now ProviderKey
    let mapper: IProviderMapper
    let isCustom: boolean
    let customConfig: CustomProviderConfig | undefined
    let apiKey: string | undefined
    let model: string | undefined
    let call: InferenceCall | undefined

    try {
      if (abortSignal.aborted) return

      mapper = this.getMapper(providerKey)
      isCustom = !this.isBuiltInProvider(providerKey)
      customConfig = isCustom ? this.customProviderConfigs.get(providerKey) : undefined
      apiKey = isCustom ? this.customApiKeys.get(providerKey) : undefined

      // Determine model ID
      model =
        params.model ??
        (isCustom ? customConfig?.defaultModel : this.config.defaultModels?.[providerKey as Provider]) ??
        undefined

      if (!model) {
        throw new ConfigurationError(`Model must be specified for provider ${providerKey} (or set a default).`)
      }

      const effectiveParams = { ...params, model, stream: true }
      call = this.createInferenceCall(mapper, providerKey, model, 'stream')
      onCall(call)
      this.checkUnsupportedFeatures(providerKey, effectiveParams, 'Generate', !!this.azureOpenAIClient)

      // gpt-5.x chat traffic routes through the Responses API (see generate() for rationale).
      if (providerKey === Provider.OpenAI && !this.azureOpenAIClient && shouldUseOpenAIResponsesApi(effectiveParams)) {
        const client = this.getClientForProvider(providerKey) as OpenAI
        const responsesParams = mapToOpenAIResponsesChatParams(effectiveParams)
        await call?.beforeDispatch()
        if (abortSignal.aborted) return
        call?.markDispatched()
        const providerStream = await client.responses.create(
          { ...responsesParams, stream: true },
          { signal: abortSignal }
        )
        registerAbort(() => this.abortStreamResource(providerStream))
        const mappedStream = mapOpenAIResponsesChatStream(providerStream, effectiveParams.model!, params.tools, call)
        yield* this.forwardCancellableStream(mappedStream, abortSignal, () =>
          this.abortStreamResource(providerStream)
        )
        return
      }

      // --- Map Parameters ---
      const mappedParams = mapper.mapToProviderParams ? mapper.mapToProviderParams(effectiveParams) : effectiveParams

      if (process.env.DEBUG === 'true' && providerKey === Provider.Anthropic) {
          console.log(`[ROSETTA DEBUG] Mapped Anthropic stream request:\n${JSON.stringify(mappedParams, null, 2)}`)
      }

      // --- Execute ---
      if (isCustom && mapper.executeStream && customConfig) {
        // Custom Provider Execution Path
        const customStream = mapper.executeStream(mappedParams, apiKey, customConfig, effectiveParams, abortSignal, call)
        registerAbort(() => this.abortStreamResource(customStream))
        yield* this.forwardCancellableStream(customStream, abortSignal, () =>
          this.abortStreamResource(customStream)
        )
      } else if (this.isBuiltInProvider(providerKey)) {
        // Built-in Provider Execution Path
        const client = this.getClientForProvider(providerKey)
        let providerStream: any
        await call?.beforeDispatch()
        if (abortSignal.aborted) return
        call?.markDispatched()

        if (providerKey === Provider.Anthropic) {
          // Detect :1m suffix for extended context or use explicit betas from providerOptions
          const is1MContext = params.model?.endsWith(':1m') ?? false
          const betasFromSuffix = is1MContext ? ['context-1m-2025-08-07'] : undefined
          const betasFromOptions = params.providerOptions?.anthropicBetas
          const betas = mergeAnthropicBetas(betasFromOptions ?? betasFromSuffix, model)

          if (betas.length > 0) {
            // Use beta API when betas are specified
            providerStream = await (client as Anthropic).beta.messages.create(
              {
                ...mappedParams,
                betas
              },
              { signal: abortSignal }
            )
          } else {
            // Use regular API when no betas
            providerStream = await (client as Anthropic).messages.create(mappedParams, { signal: abortSignal })
          }
        } else if (providerKey === Provider.Google) {
          // New SDK returns AsyncGenerator directly from generateContentStream
          const googleParams = mappedParams as GenerateContentParameters
          // config.abortSignal is the @google/genai equivalent of the request-options signal the
          // other SDKs take — without it, cancel() degrades to return() on the SDK's async
          // generator, which pends until the next chunk and never interrupts Gemini's long
          // no-chunk gaps (thinking/TTFT). Cancellation is owned by this stream's controller:
          // a mapper-set config.abortSignal (none exists today) is deliberately overridden.
          providerStream = await (client as GoogleGenAI).models.generateContentStream({
            ...googleParams,
            config: { ...(googleParams.config ?? {}), abortSignal }
          })
        } else if (providerKey === Provider.Groq) {
          providerStream = await (client as Groq).chat.completions.create(mappedParams, { signal: abortSignal } as any)
        } else if (providerKey === Provider.OpenAI) {
          providerStream = await (client as OpenAI | AzureOpenAI).chat.completions.create(mappedParams, {
            signal: abortSignal
          })
        } else {
          const _e: never = providerKey
          throw new RosettaAIError(`Unsupported built-in provider: ${_e}`)
        }

        // --- Map Stream ---
        if (!mapper.mapProviderStream) {
          throw new MappingError(
            `mapProviderStream is required for built-in provider '${providerKey}' but not implemented.`,
            providerKey
          )
        }
        if (!(typeof providerStream?.[Symbol.asyncIterator] === 'function')) {
          console.error('Provider response details:', providerStream)
          throw new MappingError(
            `Provider ${providerKey} did not return a stream for a streaming request. Check mapper implementation.`,
            providerKey
          )
        }

        registerAbort(() => this.abortStreamResource(providerStream))
        // Pass the full params object to mapProviderStream and honor cancellation
        const mappedStream = mapper.mapProviderStream(providerStream as AsyncIterable<any>, effectiveParams, call)
        yield* this.forwardCancellableStream(mappedStream, abortSignal, () =>
          this.abortStreamResource(providerStream)
        )
      } else {
        // Custom provider without executeStream or built-in provider without mapProviderStream
        throw new ConfigurationError(
          `Provider '${providerKey}' is not configured correctly for streaming generation. Missing required mapper methods.`
        )
      }
    } catch (error) {
      // Check if error is already RosettaAIError before wrapping
      const wrappedError = error instanceof RosettaAIError || call?.isCallbackError(error)
        ? error as Error : this.wrapProviderError(error, providerKey)
      yield { type: 'error', data: { error: wrappedError } }
      return // Exit generator after yielding error
    }
  }

  private decisionProvider(provider: ProviderKey) {
    const registered = this.getMapper(provider)
    if (provider !== Provider.Google) {
      return { mapper: registered, config: this.customProviderConfigs.get(provider), apiKey: this.customApiKeys.get(provider) }
    }
    const options = this.config.providerOptions?.[Provider.Google]
    if (options?.googleVertexAI) throw new UnsupportedFeatureError(provider, 'Gemini Developer API decisions on Vertex AI')
    if (options?.googleApiVersion && options.googleApiVersion !== 'v1beta') {
      throw new ConfigurationError('Gemini decisions require Google API version v1beta.')
    }
    // Keep the built-in Google generation mapper intact. Only decide() uses the Decisions REST API.
    const config: CustomProviderConfig = {
      providerKey: provider,
      baseURL: 'https://generativelanguage.googleapis.com/v1beta',
      defaultModel: this.config.defaultModels?.[Provider.Google],
      mapper: GeminiDecisionMapper,
      supportedFeatures: ['decide']
    }
    return { mapper: new GeminiDecisionMapper(config), config, apiKey: this.config.googleApiKey }
  }

  /** Evaluate named questions without starting a generation or tool loop. */
  public async decide(params: DecisionParams): Promise<DecisionResult> {
    const { provider, signal } = params
    const { mapper, config, apiKey } = this.decisionProvider(provider)
    if (!config?.supportedFeatures.includes('decide') || !mapper.executeDecision) {
      throw new UnsupportedFeatureError(provider, 'decide')
    }
    const model = params.model ?? config.defaultModel
    if (typeof model !== 'string' || !model.trim()) throw new ConfigurationError('Decision model is required.')
    const call = this.createInferenceCall(mapper, provider, model, 'decide')
    try {
      signal?.throwIfAborted()
      const result = await mapper.executeDecision(
        { ...params, model },
        apiKey,
        { ...config, defaultTimeoutMs: config.defaultTimeoutMs ?? this.config.defaultTimeoutMs },
        call
      )
      await call?.finish('completed')
      return result
    } catch (error) {
      await call?.finish(signal?.aborted ? 'cancelled' : 'failed')
      if (call?.isCallbackError(error) || error instanceof RosettaAIError || signal?.aborted) throw error
      throw mapper.wrapProviderError(error, provider)
    }
  }

  /** Generates embedding vectors. Supports built-in and custom providers. */
  public async embed(params: EmbedParams): Promise<EmbedResult> {
    const providerKey = params.provider
    try {
      const mapper = this.getMapper(providerKey)
      const isCustom = !this.isBuiltInProvider(providerKey)
      const customConfig = isCustom ? this.customProviderConfigs.get(providerKey) : undefined
      const apiKey = isCustom ? this.customApiKeys.get(providerKey) : undefined

      const model =
        params.model ??
        (isCustom
          ? customConfig?.defaultEmbeddingModel
          : this.config.defaultEmbeddingModels?.[providerKey as Provider]) ??
        undefined

      if (!model) {
        throw new ConfigurationError(
          `Embedding model must be specified for provider ${providerKey} (or set a default).`
        )
      }

      const effectiveParams = { ...params, model }
      this.checkUnsupportedFeatures(providerKey, effectiveParams, 'Embeddings', !!this.azureOpenAIClient)

      // --- Map Parameters ---
      const mappedParams = mapper.mapToEmbedParams ? mapper.mapToEmbedParams(effectiveParams) : effectiveParams

      // --- Execute ---
      if (isCustom && mapper.executeEmbed && customConfig) {
        // Custom Provider Execution Path
        return await mapper.executeEmbed(mappedParams, apiKey, customConfig, params)
      } else if (this.isBuiltInProvider(providerKey)) {
        // Built-in Provider Execution Path
        const client = this.getClientForProvider(providerKey)
        let providerResponse: any
        // --- Client Call Logic ---
        if (providerKey === Provider.Google) {
          // New SDK embedContent method handles both single and batch
          providerResponse = await (client as GoogleGenAI).models.embedContent(mappedParams as EmbedContentParameters)
        } else if (providerKey === Provider.Groq) {
          providerResponse = await (client as Groq).embeddings.create(mappedParams)
        } else if (providerKey === Provider.OpenAI) {
          providerResponse = await (client as OpenAI | AzureOpenAI).embeddings.create(mappedParams)
        } else {
          throw new UnsupportedFeatureError(providerKey, 'Embeddings')
        }
        // --- End Client Call Logic ---

        // --- Map Response ---
        if (!mapper.mapFromEmbedResponse) {
          throw new MappingError(
            `mapFromEmbedResponse is required for built-in provider '${providerKey}' but not implemented.`,
            providerKey
          )
        }
        return mapper.mapFromEmbedResponse(providerResponse, model)
      } else {
        throw new ConfigurationError(
          `Provider '${providerKey}' is not configured correctly for embeddings. Missing required mapper methods.`
        )
      }
    } catch (error) {
      // Check if error is already RosettaAIError before wrapping
      if (error instanceof RosettaAIError) {
        throw error
      }
      throw this.wrapProviderError(error, providerKey)
    }
  }

  /** Generates speech audio. Supports built-in (OpenAI, Groq, Google) and custom providers. */
  public async generateSpeech(params: SpeechParams): Promise<Buffer> {
    const providerKey = params.provider

    // Check for known unsupported built-in providers first
    if (this.isBuiltInProvider(providerKey)) {
      const provider = providerKey as Provider
      if (![Provider.OpenAI, Provider.Groq, Provider.Google].includes(provider)) {
        throw new UnsupportedFeatureError(provider, 'Text-to-Speech')
      }
    }

    try {
      const mapper = this.getMapper(providerKey)
      const isCustom = !this.isBuiltInProvider(providerKey)
      const customConfig = isCustom ? this.customProviderConfigs.get(providerKey) : undefined
      const apiKey = isCustom ? this.customApiKeys.get(providerKey) : undefined

      const model =
        params.model ??
        (isCustom ? customConfig?.defaultTtsModel : this.config.defaultTtsModels?.[providerKey as Provider.OpenAI]) ??
        this.fallbackTtsModel(providerKey)

      if (!model && providerKey === Provider.OpenAI) {
        // This case should technically be covered by the default 'tts-1' above, but added for clarity
        throw new ConfigurationError(`TTS model must be specified for provider ${providerKey} (or set a default).`)
      }
      // For custom providers, model might be optional depending on the implementation

      const effectiveParams = { ...params, model }
      this.checkUnsupportedFeatures(providerKey, effectiveParams, 'Text-to-Speech', !!this.azureOpenAIClient)

      // --- Map Parameters (Optional for TTS, often raw params are fine) ---
      // Custom mappers might not need specific mapping for TTS params
      const mappedParams = effectiveParams // Pass effective params directly for now

      // --- Execute ---
      if (isCustom && mapper.executeGenerateSpeech && customConfig) {
        // Custom Provider Execution Path
        return await mapper.executeGenerateSpeech(mappedParams, apiKey, customConfig, params)
      } else if (providerKey === Provider.OpenAI) {
        // Built-in OpenAI Execution Path
        const client = this.getClientForProvider(Provider.OpenAI)
        const ttsParams: OpenAI.Audio.Speech.SpeechCreateParams = {
          model: effectiveParams.model!, // Model is guaranteed by checks above for OpenAI
          input: effectiveParams.input,
          voice: effectiveParams.voice as OpenAI.Audio.Speech.SpeechCreateParams['voice'],
          response_format: this.toOpenAISpeechFormat(effectiveParams.responseFormat),
          speed: effectiveParams.speed ?? 1.0
        }
        const response = await (client as OpenAI | AzureOpenAI).audio.speech.create(ttsParams)
        return Buffer.from(await response.arrayBuffer())
      } else if (providerKey === Provider.Google) {
        // Built-in Google Execution Path (Interactions API over REST)
        return await GoogleAudioMapper.generateGoogleSpeech(effectiveParams, this.config.googleApiKey, {
          signal: AbortSignal.timeout(this.config.defaultTimeoutMs ?? 60 * 1000)
        })
      } else if (providerKey === Provider.Groq) {
        // Built-in Groq Execution Path
        const client = this.getClientForProvider(Provider.Groq)
        const ttsParams = GroqAudioMapper.mapToGroqTtsParams(effectiveParams)
        const response = await (client as Groq).audio.speech.create(ttsParams)
        return Buffer.from(await response.arrayBuffer())
      } else {
        throw new UnsupportedFeatureError(providerKey, 'Text-to-Speech')
      }
    } catch (error) {
      // Check if error is already RosettaAIError before wrapping
      if (error instanceof RosettaAIError) {
        throw error
      }
      throw this.wrapProviderError(error, providerKey)
    }
  }

  /** @internal TTS model used when neither the call nor the configuration names one. */
  private fallbackTtsModel(providerKey: ProviderKey): string | undefined {
    if (providerKey === Provider.OpenAI) return 'tts-1'
    if (providerKey === Provider.Google) return GoogleAudioMapper.DEFAULT_GOOGLE_TTS_MODEL
    return undefined
  }

  /**
   * @internal Narrows a speech format to the ones OpenAI's speech endpoint accepts.
   * @throws {UnsupportedFeatureError} For the G.711 telephony formats, which OpenAI cannot produce.
   */
  private toOpenAISpeechFormat(
    format: SpeechParams['responseFormat']
  ): NonNullable<OpenAI.Audio.Speech.SpeechCreateParams['response_format']> {
    if (format === 'mulaw' || format === 'alaw') {
      throw new UnsupportedFeatureError(Provider.OpenAI, `Text-to-Speech audio format '${format}'`)
    }
    return format ?? 'mp3'
  }

  /** Generates streaming speech audio. Supports built-in (OpenAI, Google) and custom providers. */
  public streamSpeech(params: SpeechParams): CancellableAsyncIterable<AudioStreamChunk> {
    return this.createCancellableStream<AudioStreamChunk>((abortSignal, registerAbort) =>
      this.streamSpeechInternal(params, abortSignal, registerAbort)
    )
  }

  private async *streamSpeechInternal(
    params: SpeechParams,
    abortSignal: AbortSignal,
    registerAbort: (abortFn: () => void) => void
  ): AsyncIterable<AudioStreamChunk> {
    const providerKey = params.provider
    let mapper: IProviderMapper
    let isCustom: boolean
    let customConfig: CustomProviderConfig | undefined
    let apiKey: string | undefined
    let model: string | undefined

    try {
      if (abortSignal.aborted) return

      mapper = this.getMapper(providerKey)
      isCustom = !this.isBuiltInProvider(providerKey)
      customConfig = isCustom ? this.customProviderConfigs.get(providerKey) : undefined
      apiKey = isCustom ? this.customApiKeys.get(providerKey) : undefined

      model =
        params.model ??
        (isCustom ? customConfig?.defaultTtsModel : this.config.defaultTtsModels?.[providerKey as Provider.OpenAI]) ??
        this.fallbackTtsModel(providerKey)

      if (!model && providerKey === Provider.OpenAI) {
        throw new ConfigurationError(`TTS model must be specified for provider ${providerKey} (or set a default).`)
      }

      const effectiveParams = { ...params, model }
      this.checkUnsupportedFeatures(providerKey, effectiveParams, 'Streaming Text-to-Speech', !!this.azureOpenAIClient)

      // --- Map Parameters ---
      const mappedParams = effectiveParams // Pass effective params directly

      // --- Execute ---
      if (isCustom && mapper.executeStreamSpeech && customConfig) {
        // Custom Provider Execution Path
        const customStream = mapper.executeStreamSpeech(mappedParams, apiKey, customConfig, params, abortSignal)
        registerAbort(() => this.abortStreamResource(customStream))
        yield* this.forwardCancellableStream(customStream, abortSignal, () =>
          this.abortStreamResource(customStream)
        )
      } else if (providerKey === Provider.OpenAI) {
        // Built-in OpenAI Execution Path
        const client = this.getClientForProvider(Provider.OpenAI)
        const ttsParams: OpenAI.Audio.Speech.SpeechCreateParams = {
          model: effectiveParams.model!,
          input: effectiveParams.input,
          voice: effectiveParams.voice as OpenAI.Audio.Speech.SpeechCreateParams['voice'],
          response_format: this.toOpenAISpeechFormat(effectiveParams.responseFormat),
          speed: effectiveParams.speed ?? 1.0
        }
        const response = await (client as OpenAI | AzureOpenAI).audio.speech.create(ttsParams, {
          signal: abortSignal
        })

        if (!response.body) {
          throw new MappingError('Streaming response body is null.', providerKey)
        }

        registerAbort(() => this.abortStreamResource(response.body))
        for await (const chunk of response.body) {
          if (abortSignal.aborted) {
            this.abortStreamResource(response.body)
            break
          }
          if (chunk instanceof Uint8Array) {
            yield { type: 'audio_chunk', data: Buffer.from(chunk) }
          } else {
            console.warn('Received unexpected chunk type in audio stream:', typeof chunk)
          }
        }
        if (!abortSignal.aborted) {
          yield { type: 'audio_stop' }
        }
      } else if (providerKey === Provider.Google) {
        // Built-in Google Execution Path (Interactions API over REST); the abort signal cancels the request
        yield* GoogleAudioMapper.streamGoogleSpeech(effectiveParams, this.config.googleApiKey, {
          signal: abortSignal
        })
      } else {
        throw new UnsupportedFeatureError(providerKey, 'Streaming Text-to-Speech')
      }
    } catch (error) {
      // Check if error is already RosettaAIError before wrapping
      const wrappedError = error instanceof RosettaAIError ? error : this.wrapProviderError(error, providerKey)
      yield { type: 'error', data: { error: wrappedError } }
      return // Exit generator after yielding error. Do not throw.
    }
  }

  /** Transcribes audio to text. Supports built-in (OpenAI, Groq) and custom providers. */
  public async transcribe(params: TranscribeParams): Promise<TranscriptionResult> {
    const providerKey = params.provider
    try {
      const mapper = this.getMapper(providerKey)
      const isCustom = !this.isBuiltInProvider(providerKey)
      const customConfig = isCustom ? this.customProviderConfigs.get(providerKey) : undefined
      const apiKey = isCustom ? this.customApiKeys.get(providerKey) : undefined

      const model =
        params.model ??
        (isCustom ? customConfig?.defaultSttModel : this.config.defaultSttModels?.[providerKey as Provider]) ??
        undefined

      if (!model && (providerKey === Provider.OpenAI || providerKey === Provider.Groq)) {
        throw new ConfigurationError(
          `Transcription model must be specified for provider ${providerKey} (or set a default).`
        )
      }

      const effectiveParams = { ...params, model }
      this.checkUnsupportedFeatures(providerKey, effectiveParams, 'Audio Transcription', !!this.azureOpenAIClient)

      const audioFile = await prepareAudioUpload(effectiveParams.audio)
      // --- Map Parameters ---
      const mappedParams = mapper.mapToTranscribeParams
        ? mapper.mapToTranscribeParams(effectiveParams, audioFile)
        : effectiveParams

      // --- Execute ---
      if (isCustom && mapper.executeTranscribe && customConfig) {
        // Custom Provider Execution Path
        return await mapper.executeTranscribe(mappedParams, apiKey, customConfig, params)
      } else if (this.isBuiltInProvider(providerKey)) {
        // Built-in Provider Execution Path
        const client = this.getClientForProvider(providerKey)
        let providerResponse: any

        if (providerKey === Provider.OpenAI) {
          providerResponse = await (client as OpenAI | AzureOpenAI).audio.transcriptions.create(mappedParams)
        } else if (providerKey === Provider.Groq) {
          providerResponse = await (client as Groq).audio.transcriptions.create(mappedParams)
        } else {
          throw new UnsupportedFeatureError(providerKey, 'Audio Transcription')
        }

        // --- Map Response ---
        if (!mapper.mapFromTranscribeResponse) {
          throw new MappingError(
            `mapFromTranscribeResponse is required for built-in provider '${providerKey}' but not implemented.`,
            providerKey
          )
        }
        return mapper.mapFromTranscribeResponse(providerResponse, model!) // Model is guaranteed by checks above
      } else {
        throw new ConfigurationError(
          `Provider '${providerKey}' is not configured correctly for transcription. Missing required mapper methods.`
        )
      }
    } catch (error) {
      // Check if error is already RosettaAIError before wrapping
      if (error instanceof RosettaAIError) {
        throw error
      }
      throw this.wrapProviderError(error, providerKey)
    }
  }

  /** Translates audio to English text. Supports built-in (OpenAI, Groq) and custom providers. */
  public async translate(params: TranslateParams): Promise<TranscriptionResult> {
    const providerKey = params.provider
    try {
      const mapper = this.getMapper(providerKey)
      const isCustom = !this.isBuiltInProvider(providerKey)
      const customConfig = isCustom ? this.customProviderConfigs.get(providerKey) : undefined
      const apiKey = isCustom ? this.customApiKeys.get(providerKey) : undefined

      const model =
        params.model ??
        (isCustom ? customConfig?.defaultSttModel : this.config.defaultSttModels?.[providerKey as Provider]) ??
        undefined

      if (!model && (providerKey === Provider.OpenAI || providerKey === Provider.Groq)) {
        throw new ConfigurationError(
          `Translation model must be specified for provider ${providerKey} (or set a default).`
        )
      }

      const effectiveParams = { ...params, model }
      this.checkUnsupportedFeatures(providerKey, effectiveParams, 'Audio Translation', !!this.azureOpenAIClient)

      const audioFile = await prepareAudioUpload(effectiveParams.audio)
      // --- Map Parameters ---
      const mappedParams = mapper.mapToTranslateParams
        ? mapper.mapToTranslateParams(effectiveParams, audioFile)
        : effectiveParams

      // --- Execute ---
      if (isCustom && mapper.executeTranslate && customConfig) {
        // Custom Provider Execution Path
        return await mapper.executeTranslate(mappedParams, apiKey, customConfig, params)
      } else if (this.isBuiltInProvider(providerKey)) {
        // Built-in Provider Execution Path
        const client = this.getClientForProvider(providerKey)
        let providerResponse: any

        if (providerKey === Provider.OpenAI) {
          providerResponse = await (client as OpenAI | AzureOpenAI).audio.translations.create(mappedParams)
        } else if (providerKey === Provider.Groq) {
          providerResponse = await (client as Groq).audio.translations.create(mappedParams)
        } else {
          throw new UnsupportedFeatureError(providerKey, 'Audio Translation')
        }

        // --- Map Response ---
        if (!mapper.mapFromTranslateResponse) {
          throw new MappingError(
            `mapFromTranslateResponse is required for built-in provider '${providerKey}' but not implemented.`,
            providerKey
          )
        }
        return mapper.mapFromTranslateResponse(providerResponse, model!) // Model is guaranteed by checks above
      } else {
        throw new ConfigurationError(
          `Provider '${providerKey}' is not configured correctly for translation. Missing required mapper methods.`
        )
      }
    } catch (error) {
      // Check if error is already RosettaAIError before wrapping
      if (error instanceof RosettaAIError) {
        throw error
      }
      throw this.wrapProviderError(error, providerKey)
    }
  }

  /**
   * Creates a Response using OpenAI's Responses API.
   * This is a stateful, agent-ready interface separate from Chat Completions.
   *
   * Key features:
   * - Stateful conversations via previous_response_id (no history replay)
   * - Separates instructions (developer intent) from input (user content)
   * - Built-in tools (web_search, file_search, image_generation, code_interpreter)
   * - Custom function tools
   *
   * @param params - The parameters for creating a response.
   * @returns A promise resolving to the response result.
   * @throws {ConfigurationError} If OpenAI provider is not configured.
   * @throws {UnsupportedFeatureError} If used with a non-OpenAI provider.
   * @throws {InvalidToolDefinitionError} If a tool definition is invalid.
   * @throws {ToolArgumentValidationError} If tool arguments fail validation.
   * @throws {ProviderAPIError} If the OpenAI API returns an error.
   * @throws {MappingError} If response mapping fails.
   */
  public async createResponse(params: CreateResponseParams): Promise<ResponseResult> {
    // Validate provider is OpenAI
    if (params.provider !== Provider.OpenAI && params.provider !== 'openai') {
      throw new UnsupportedFeatureError(
        params.provider as any,
        'Responses API (OpenAI-only feature)'
      )
    }

    try {
      // Get OpenAI client
      const client = this.getClientForProvider(Provider.OpenAI) as OpenAI

      // Determine model
      const model = params.model ?? this.config.defaultModels?.[Provider.OpenAI] ?? 'gpt-4o'

      // Map parameters
      const mappedParams = OpenAIResponsesMapper.mapToOpenAIResponsesParams({
        ...params,
        model,
        stream: false
      })

      // Call the installed OpenAI SDK Responses API using its verified non-streaming overload.
      const response = await client.responses.create(mappedParams)

      // Map response back
      return OpenAIResponsesMapper.mapFromOpenAIResponsesResponse(response, params.tools)
    } catch (error) {
      if (error instanceof RosettaAIError) {
        throw error
      }
      throw this.wrapProviderError(error, Provider.OpenAI)
    }
  }

  /**
   * Creates a streaming Response using OpenAI's Responses API.
   * Yields semantic events (not just content deltas) for agent-ready interactions.
   *
   * @param params - The parameters for creating a streaming response.
   * @returns A cancellable async iterable yielding semantic event chunks.
   * @throws {ConfigurationError} If OpenAI provider is not configured.
   * @throws {UnsupportedFeatureError} If used with a non-OpenAI provider.
   * @throws {InvalidToolDefinitionError} If a tool definition is invalid.
   * @throws {ToolArgumentValidationError} If tool arguments fail validation (yielded as error).
   * @throws {ProviderAPIError} If the OpenAI API returns an error (yielded as error).
   * @throws {MappingError} If response mapping fails (yielded as error).
   */
  public streamResponse(params: CreateResponseParams): CancellableAsyncIterable<ResponsesStreamChunk> {
    return this.createCancellableStream<ResponsesStreamChunk>((abortSignal, registerAbort) =>
      this.streamResponseInternal(params, abortSignal, registerAbort)
    )
  }

  private async *streamResponseInternal(
    params: CreateResponseParams,
    abortSignal: AbortSignal,
    registerAbort: (abortFn: () => void) => void
  ): AsyncIterable<ResponsesStreamChunk> {
    yield* normalizeResponsesThinkingStream(
      this.streamResponseProviderInternal(params, abortSignal, registerAbort)
    )
  }

  private async *streamResponseProviderInternal(
    params: CreateResponseParams,
    abortSignal: AbortSignal,
    registerAbort: (abortFn: () => void) => void
  ): AsyncIterable<ResponsesStreamChunk> {
    // Validate provider is OpenAI
    if (params.provider !== Provider.OpenAI && params.provider !== 'openai') {
      const error = new UnsupportedFeatureError(
        params.provider as any,
        'Responses API (OpenAI-only feature)'
      )
      yield { type: 'error', data: { error } }
      return
    }

    try {
      if (abortSignal.aborted) return

      // Get OpenAI client
      const client = this.getClientForProvider(Provider.OpenAI) as OpenAI

      // Determine model
      const model = params.model ?? this.config.defaultModels?.[Provider.OpenAI] ?? 'gpt-4o'

      // Map parameters
      const mappedParams = OpenAIResponsesMapper.mapToOpenAIResponsesParams({
        ...params,
        model,
        stream: true
      })

      // Call OpenAI Responses API streaming
      const stream = await client.responses.create(mappedParams, { signal: abortSignal })

      registerAbort(() => this.abortStreamResource(stream))
      // Map and yield stream chunks
      const mappedStream = OpenAIResponsesMapper.mapOpenAIResponsesStream(stream, params.tools)
      yield* this.forwardCancellableStream(mappedStream, abortSignal, () => this.abortStreamResource(stream))
    } catch (error) {
      const wrappedError = error instanceof RosettaAIError
        ? error
        : this.wrapProviderError(error, Provider.OpenAI)
      yield { type: 'error', data: { error: wrappedError } }
      return
    }
  }

  /**
   * Lists the available voices for a specific configured provider: Google among the built-in
   * providers, and any custom provider whose mapper supports voice listing.
   *
   * @param providerKey The provider key (built-in or custom) for which to list voices.
   * @returns A promise resolving to a provider-agnostic list of voices.
   * @throws {ConfigurationError} If the provider is not configured.
   * @throws {UnsupportedFeatureError} If voice listing is not supported for the provider.
   * @throws {ProviderAPIError} If the provider API call fails.
   * @throws {MappingError} If the response cannot be parsed correctly.
   */
  public async listVoices(providerKey: ProviderKey): Promise<RosettaVoiceList> {
    // Ensure provider is configured
    const mapper = this.mappers.get(providerKey)
    if (!mapper) {
      throw new ConfigurationError(`Provider '${providerKey}' is not configured in this RosettaAI instance.`)
    }

    // Google is the only built-in provider with a voice catalog API
    if (this.isBuiltInProvider(providerKey)) {
      if (providerKey === Provider.Google) {
        return await GoogleAudioMapper.listGoogleVoices(this.config.googleApiKey, {
          signal: AbortSignal.timeout(this.config.defaultTimeoutMs ?? 60 * 1000)
        })
      }
      throw new UnsupportedFeatureError(providerKey as Provider, 'Voice Listing')
    }

    // Custom provider path
    const customConfig = this.customProviderConfigs.get(providerKey)
    const apiKey = this.customApiKeys.get(providerKey)

    if (!customConfig) {
      throw new ConfigurationError(`Configuration for custom provider '${providerKey}' not found.`)
    }

    // Check feature support
    if (!customConfig.supportedFeatures.includes('list_voices')) {
      throw new UnsupportedFeatureError(providerKey, 'Voice Listing')
    }

    // Ensure mapper implements executeListVoices
    if (!('executeListVoices' in mapper) || typeof (mapper as any).executeListVoices !== 'function') {
      throw new ConfigurationError(
        `Custom provider '${providerKey}' does not implement executeListVoices. Update the mapper to support voice listing.`
      )
    }

    // Delegate to mapper
    return await (mapper as any).executeListVoices(apiKey, customConfig)
  }

  /**
   * Lists the models available for a specific configured provider (built-in or custom).
   *
   * @param providerKey The provider key (built-in or custom) for which to list models.
   * @param sourceConfig Optional configuration overriding the default listing source for this call.
   * @returns A promise resolving to a list of available models.
   * @throws {ConfigurationError} If the provider is not configured or the listing source is invalid.
   * @throws {ProviderAPIError} If the API call fails (for API endpoints or SDK methods).
   * @throws {MappingError} If the response from the provider cannot be parsed or mapped correctly.
   * @throws {UnsupportedFeatureError} If model listing is not supported for the provider.
   */
  public async listModels(
    providerKey: ProviderKey,
    sourceConfig?: ModelListingSourceConfig
  ): Promise<RosettaModelList> {
    // Ensure provider is configured
    if (!this.mappers.has(providerKey)) {
      throw new ConfigurationError(`Provider '${providerKey}' is not configured in this RosettaAI instance.`)
    }

    // Handle built-in providers
    if (this.isBuiltInProvider(providerKey)) {
      // Determine if we're using Azure OpenAI for the OpenAI provider
      const isAzureOpenAI = providerKey === Provider.OpenAI && !!this.azureOpenAIClient

      // Determine the appropriate API key based on provider and client type
      let apiKey: string | undefined
      if (providerKey === Provider.Anthropic) {
        apiKey = this.config.anthropicApiKey
      } else if (providerKey === Provider.Google) {
        apiKey = this.config.googleApiKey
      } else if (providerKey === Provider.Groq) {
        apiKey = this.config.groqApiKey
      } else if (providerKey === Provider.OpenAI) {
        // For OpenAI, use the appropriate key based on which client is active
        apiKey = isAzureOpenAI ? this.config.azureOpenAIApiKey : this.config.openaiApiKey
      }

      // Create a custom source config for Azure OpenAI if needed
      let effectiveSourceConfig = sourceConfig ?? this.config.modelListingConfig?.[providerKey]

      // If using Azure OpenAI but no custom source config is provided, create one
      if (isAzureOpenAI && !effectiveSourceConfig && this.config.azureOpenAIEndpoint) {
        // Create a source config for Azure OpenAI deployments endpoint
        const azureEndpoint = this.config.azureOpenAIEndpoint
        const apiVersion = this.config.azureOpenAIApiVersion
        if (azureEndpoint && apiVersion) {
          const baseUrl = azureEndpoint.endsWith('/') ? azureEndpoint.slice(0, -1) : azureEndpoint
          effectiveSourceConfig = {
            type: 'apiEndpoint',
            url: `${baseUrl}/openai/deployments?api-version=${apiVersion}`
          }
          console.log(
            `RosettaAI: Using Azure OpenAI deployments endpoint for model listing: ${effectiveSourceConfig.url}`
          )
        }
      }

      const listConfig = {
        sourceConfig: effectiveSourceConfig,
        apiKey,
        groqClient: this.groqClient,
        isAzureOpenAI // Pass this flag to listModelsForProvider
      }

      return listModelsForProvider(providerKey, listConfig)
    } else {
      // --- Custom Provider Model Listing ---
      const customConfig = this.customProviderConfigs.get(providerKey)
      const apiKey = this.customApiKeys.get(providerKey)

      if (!customConfig) {
        // Should not happen if mapper exists, but handle defensively
        throw new ConfigurationError(`Configuration for custom provider '${providerKey}' not found.`)
      }

      // Check if the custom provider supports listing models
      if (!customConfig.supportedFeatures.includes('list_models')) {
        throw new UnsupportedFeatureError(providerKey, 'Model Listing')
      }

      // Pass custom config to the internal lister
      const listConfig = {
        sourceConfig: sourceConfig, // Pass override if provided
        apiKey: apiKey,
        customConfig: customConfig // Pass the full custom config
      }
      // Call the internal lister, which now needs to handle customConfig
      return listModelsForProvider(providerKey, listConfig)
    }
  }

  /**
   * Lists available models for all configured providers (built-in and custom).
   * Returns a record where keys are provider names and values are either the list
   * of models or an error object if listing failed for that provider.
   *
   * @returns A promise resolving to a record of provider model lists or errors.
   */
  public async listAllModels(): Promise<Partial<Record<ProviderKey, RosettaModelList | RosettaAIError>>> {
    const configuredProviders = this.getConfiguredProviders()
    console.log(`RosettaAI: Listing models for all configured providers: ${configuredProviders.join(', ')}`)
    const results: Partial<Record<ProviderKey, RosettaModelList | RosettaAIError>> = {}

    // Process providers sequentially to avoid potential race conditions
    // This is more reliable than parallel processing when multiple providers are configured
    for (const providerKey of configuredProviders) {
      try {
        console.log(`RosettaAI: Listing models for provider: ${providerKey}`)
        const models = await this.listModels(providerKey)
        console.log(`RosettaAI: Successfully listed ${models.data.length} models for ${providerKey}`)
        results[providerKey] = models
      } catch (error) {
        const errorMessage = error instanceof Error ? error.message : String(error)
        console.error(`RosettaAI: Error listing models for ${providerKey}: ${errorMessage}`)
        // Add detailed error information
        if (error instanceof RosettaAIError) {
          console.error(`RosettaAI: Error type: ${error.constructor.name}`)
          if (error instanceof ProviderAPIError && error.statusCode) {
            console.error(`RosettaAI: Status code: ${error.statusCode}`)
          }
        }
        // Store the error in the results
        results[providerKey] =
          error instanceof RosettaAIError
            ? error
            : new ProviderAPIError(String(error), providerKey, undefined, undefined, undefined, error)
      }
    }

    return results
  }

  /** @internal Gets provider client instance or throws config error. */
  private providerNotConfigured(p: ProviderKey): ConfigurationError {
    return new ConfigurationError(
      `Provider '${p}' client is not configured or initialized. Check API keys and configuration.`
    )
  }

  // Note: getGoogleModel() method removed - new SDK doesn't use model instances
  // The new SDK calls methods directly on ai.models with model ID in parameters

  /** @internal Checks for unsupported features for the given provider and parameters. */
  private checkUnsupportedFeatures(
    providerKey: ProviderKey,
    params: GenerateParams | EmbedParams | SpeechParams | TranscribeParams | TranslateParams,
    featureName: string,
    _isAzure: boolean = false // Keep isAzure flag if needed for future checks
  ): void {
    // Check custom provider features first if applicable
    if (!this.isBuiltInProvider(providerKey)) {
      const customConfig = this.customProviderConfigs.get(providerKey)
      if (!customConfig) {
        // Should not happen if getMapper succeeded, but handle defensively
        throw new ConfigurationError(`Custom provider '${providerKey}' configuration not found.`)
      }
      // Map featureName to the keys in supportedFeatures array
      let featureKey: CustomProviderConfig['supportedFeatures'][number] | undefined
      switch (featureName.toLowerCase()) {
        case 'generate':
          featureKey = 'generate'
          break
        case 'streaming generation': // Handle stream feature name if needed
          featureKey = 'stream'
          break
        case 'embeddings':
          featureKey = 'embed'
          break
        case 'text-to-speech':
          featureKey = 'tts'
          break
        case 'streaming text-to-speech':
          featureKey = 'tts' // Assume same feature flag for now
          break
        case 'audio transcription':
          featureKey = 'stt'
          break
        case 'audio translation':
          featureKey = 'translate'
          break
        case 'model listing': // Check for model listing
          featureKey = 'list_models'
          break
        case 'voice listing': // Check for voice listing
          featureKey = 'list_voices'
          break
        // Add mappings for other features like tool_use, image_input, json_mode
      }

      if (featureKey && !customConfig.supportedFeatures.includes(featureKey)) {
        throw new UnsupportedFeatureError(providerKey, featureName)
      }
      // Add checks based on parameters for custom providers if needed
      if ('messages' in params) {
        // GenerateParams
        const hasImage = params.messages.some(
          msg => Array.isArray(msg.content) && msg.content.some(part => part.type === 'image')
        )
        if (hasImage && !customConfig.supportedFeatures.includes('image_input')) {
          throw new UnsupportedFeatureError(providerKey, 'Image input')
        }
        if (params.tools && params.tools.length > 0 && !customConfig.supportedFeatures.includes('tool_use')) {
          throw new UnsupportedFeatureError(providerKey, 'Tool use')
        }
        if (params.responseFormat?.type === 'json_object' && !customConfig.supportedFeatures.includes('json_mode')) {
          throw new UnsupportedFeatureError(providerKey, 'JSON Mode')
        }
      }
      // Add checks for other param types (Embed, Speech, etc.) against supportedFeatures

      return // Skip built-in checks for custom providers
    }

    // --- Built-in Provider Checks ---
    const provider = providerKey as Provider // Safe cast after isBuiltInProvider check

    if (
      featureName === 'Model Listing' &&
      ![Provider.OpenAI, Provider.Groq, Provider.Google, Provider.Anthropic].includes(provider)
    ) {
      // Currently all built-in providers support some form of listing
      // This check might be redundant unless a new built-in provider is added without listing support
      throw new UnsupportedFeatureError(provider, featureName)
    }
    if (
      (featureName === 'Audio Transcription' || featureName === 'Audio Translation') &&
      ![Provider.OpenAI, Provider.Groq].includes(provider)
    ) {
      throw new UnsupportedFeatureError(provider, featureName)
    }
    if (featureName === 'Text-to-Speech' && ![Provider.OpenAI, Provider.Groq, Provider.Google].includes(provider)) {
      throw new UnsupportedFeatureError(provider, featureName)
    }
    if (featureName === 'Streaming Text-to-Speech' && ![Provider.OpenAI, Provider.Google].includes(provider)) {
      throw new UnsupportedFeatureError(provider, featureName)
    }
    if (featureName === 'Embeddings' && ![Provider.Google, Provider.OpenAI, Provider.Groq].includes(provider)) {
      throw new UnsupportedFeatureError(provider, featureName)
    }

    // Then check based on parameters for Generate/Embed
    if ('messages' in params) {
      // GenerateParams
      const hasImage = params.messages.some(
        msg => Array.isArray(msg.content) && msg.content.some(part => part.type === 'image')
      )
      if (hasImage && ![Provider.Anthropic, Provider.Google, Provider.OpenAI, Provider.Groq].includes(provider)) {
        throw new UnsupportedFeatureError(provider, 'Image input')
      }
      // Check for tools usage
      if (
        params.tools &&
        params.tools.length > 0 &&
        ![Provider.Anthropic, Provider.Google, Provider.Groq, Provider.OpenAI].includes(provider)
      ) {
        throw new UnsupportedFeatureError(provider, 'Tool use')
      }
      if (params.responseFormat?.type === 'json_object' && ![Provider.OpenAI, Provider.Google].includes(provider)) {
        if (provider !== Provider.OpenAI)
          console.warn(
            `JSON response format may not be directly supported by ${provider}. Ensure model is prompted accordingly.`
          )
      }
      if (params.grounding?.enabled && provider !== Provider.Google) {
        throw new UnsupportedFeatureError(provider, 'Grounding/Citations')
      }
      // params.thinking is provider-neutral: every mapper renders it in its own dialect
      // (Anthropic thinking config, Google thinkingConfig.includeThoughts) or accepts it as a
      // no-op where the provider offers no disclosure control (OpenAI/Azure Chat Completions,
      // Groq, OpenAI-compatible endpoints), so no provider gate applies here.
    } else if (
      'input' in params &&
      typeof params.input !== 'undefined' &&
      !('voice' in params) &&
      !('audio' in params)
    ) {
      // EmbedParams
      if (
        Array.isArray(params.input) &&
        params.input.length > 1 &&
        ![Provider.Google, Provider.OpenAI].includes(provider)
      ) {
        // Groq might support batching, check SDK/API docs if needed. Assume not for now.
        throw new UnsupportedFeatureError(provider, 'Batch Embeddings (Input Array)')
      }
      if ('dimensions' in params && params.dimensions && provider !== Provider.OpenAI) {
        throw new UnsupportedFeatureError(provider, 'Embeddings dimensions parameter')
      }
    } else if ('audio' in params) {
      // TranscribeParams or TranslateParams
      if (
        'timestampGranularities' in params &&
        params.timestampGranularities &&
        params.timestampGranularities.length > 0 &&
        provider !== Provider.OpenAI
      ) {
        throw new UnsupportedFeatureError(provider, 'Timestamp Granularities')
      }
    }
  }

  /** @internal Wraps provider-specific errors using the appropriate mapper. */
  private wrapProviderError(error: unknown, providerKey: ProviderKey): RosettaAIError {
    // Check if error is already RosettaAIError before delegating to mapper
    if (error instanceof RosettaAIError) {
      return error
    }

    // Allow mapper to handle first if it exists
    const mapper = this.mappers.get(providerKey)
    if (mapper) {
      try {
        // Attempt to use the mapper's specific error wrapping
        return mapper.wrapProviderError(error, providerKey)
      } catch (mapperError) {
        // If the mapper's wrap function itself fails, fall back to generic handling
        console.error(`Error during mapper's wrapProviderError for ${providerKey}:`, mapperError)
      }
    }

    // Fallback generic handling (if no mapper or mapper failed)
    // Check if it's already an SDK error first in the fallback (redundant due to check above, but safe)
    if (error instanceof RosettaAIError) {
      return error
    }

    let errorMessage = 'Unknown error occurred'
    if (error !== null && typeof error === 'object' && !(error instanceof Error)) {
      try {
        // Attempt to stringify non-Error objects
        errorMessage = JSON.stringify(error)
      } catch {
        // If stringify fails (e.g., circular reference), use default String()
        errorMessage = String(error)
      }
    } else {
      // Use message from Error instances or String() for primitives/null/undefined
      errorMessage = error instanceof Error ? error.message : String(error ?? errorMessage)
    }

    // Use ProviderAPIError as the default fallback wrapper
    return new ProviderAPIError(errorMessage, providerKey, undefined, undefined, undefined, error)
  }

  /**
   * @internal Transforms a provider's raw response into the standard OpenAI format.
   */
  private _transformToOpenAIResponse(
    providerKey: ProviderKey,
    providerResponse: unknown,
    baseResult: GenerateResult
  ): OpenAICompletion {
    const now = Math.floor(Date.now() / 1000)
    const id = `chatcmpl-${nanoid()}`

    // Helper to create a standard choice object
    const createChoice = (
      content: string | null,
      finish_reason: string | null,
      tool_calls?: any[]
    ): OpenAICompletionChoice => ({
      index: 0,
      message: {
        role: 'assistant',
        content: content,
        tool_calls: tool_calls,
        refusal: null
      },
      logprobs: null,
      finish_reason: finish_reason
    })

    const createOpenAIChoices = (
      response: OpenAI.Chat.Completions.ChatCompletion
    ): OpenAICompletionChoice[] =>
      response.choices.map((choice, index) => {
        const rawContent = choice.message.content
        const content =
          index === 0
            ? baseResult.content
            : typeof rawContent === 'string' || rawContent === null
            ? normalizeGenerateResultThinking({
                ...baseResult,
                content: rawContent,
                finishReason: choice.finish_reason
              }).content
            : null
        return {
          index: choice.index,
          message: {
            role: 'assistant' as const,
            content,
            tool_calls: choice.message.tool_calls as OpenAICompletionChoice['message']['tool_calls'],
            refusal: (choice.message as { refusal?: string | null }).refusal ?? null
          },
          logprobs: choice.logprobs,
          finish_reason: choice.finish_reason
        }
      })

    if (!this.isBuiltInProvider(providerKey)) {
      // For custom providers, check if the raw response is already OpenAI-compliant
      if (isOpenAICompletion(providerResponse)) {
        // The response is already in OpenAI format, return it with minimal modifications
        // to ensure consistency across all responses
        const openAIResponse = providerResponse as OpenAI.Chat.Completions.ChatCompletion

        return {
          id: openAIResponse.id,
          object: openAIResponse.object,
          created: openAIResponse.created,
          model: openAIResponse.model,
          choices: createOpenAIChoices(openAIResponse),
          usage: {
            prompt_tokens: openAIResponse.usage?.prompt_tokens ?? 0,
            completion_tokens: openAIResponse.usage?.completion_tokens ?? 0,
            total_tokens: openAIResponse.usage?.total_tokens ?? 0
          },
          system_fingerprint: openAIResponse.system_fingerprint ?? null,
          service_tier: (openAIResponse as any).service_tier ?? null
        }
      }

      // Fallback for custom providers that might not be strictly OpenAI-compliant in structure
      // This creates a minimal OpenAI-compliant response from the GenerateResult data
      return {
        id,
        object: 'chat.completion',
        created: now,
        model: baseResult.model,
        choices: [createChoice(baseResult.content, baseResult.finishReason, baseResult.toolCalls)],
        usage: {
          prompt_tokens: baseResult.usage?.promptTokens ?? 0,
          completion_tokens: baseResult.usage?.completionTokens ?? 0,
          total_tokens: baseResult.usage?.totalTokens ?? 0
        },
        system_fingerprint: null,
        service_tier: null
      }
    }

    switch (providerKey) {
      case Provider.Anthropic:
        if (isAnthropicMessage(providerResponse)) {
          return {
            id: providerResponse.id,
            object: 'chat.completion',
            created: now,
            model: baseResult.model,
            choices: [createChoice(baseResult.content, baseResult.finishReason, baseResult.toolCalls)],
            usage: {
              prompt_tokens: providerResponse.usage.input_tokens,
              completion_tokens: providerResponse.usage.output_tokens,
              total_tokens: providerResponse.usage.input_tokens + providerResponse.usage.output_tokens
            },
            system_fingerprint: null,
            service_tier: null
          }
        }
        break // Fall through to default if type guard fails

      case Provider.Google:
        if (isGoogleGenerateContentResponse(providerResponse)) {
          const usage = mapTokenUsage(providerResponse?.usageMetadata)
          return {
            id, // Google does not provide a top-level ID in the same way
            object: 'chat.completion',
            created: now,
            model: baseResult.model,
            choices: [createChoice(baseResult.content, baseResult.finishReason, baseResult.toolCalls)],
            usage: {
              prompt_tokens: usage?.promptTokens ?? 0,
              completion_tokens: usage?.completionTokens ?? 0,
              total_tokens: usage?.totalTokens ?? 0
            },
            system_fingerprint: null, // Not provided by Google in this object
            service_tier: null
          }
        }
        break // Fall through to default if type guard fails

      case Provider.OpenAI:
      case Provider.Groq:
        if (isOpenAICompletion(providerResponse)) {
          return {
            id: providerResponse.id,
            object: 'chat.completion',
            created: providerResponse.created,
            model: providerResponse.model,
            choices: createOpenAIChoices(providerResponse),
            usage: {
              prompt_tokens: providerResponse.usage?.prompt_tokens ?? 0,
              completion_tokens: providerResponse.usage?.completion_tokens ?? 0,
              total_tokens: providerResponse.usage?.total_tokens ?? 0
            },
            system_fingerprint: providerResponse.system_fingerprint ?? null,
            service_tier: (providerResponse as any).service_tier ?? null
          }
        }
        break // Fall through to default if type guard fails
    }

    // Default/fallback response if no type guard matched
    return {
      id,
      object: 'chat.completion',
      created: now,
      model: baseResult.model,
      choices: [createChoice(baseResult.content, baseResult.finishReason, baseResult.toolCalls)],
      usage: {
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0
      },
      system_fingerprint: null,
      service_tier: null
    }
  }
}
