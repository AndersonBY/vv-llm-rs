# Provider Adapters

This document records how each provider path maps the public `vv-llm` API to SDK or HTTP behavior.

Retry, middleware, registry lookup, fallback selection, and cross-provider
capability filtering do not belong in provider adapters. Those behaviors are
implemented by the provider-neutral execution layer.

Direct HTTP adapters capture `retry-after-ms` and numeric or HTTP-date
`Retry-After` before consuming the response body. The parsed duration is stored
on `VvLlmError` for the provider-neutral retry layer; adapters do not sleep or
retry requests themselves.

## OpenAI-Compatible Chat

Module: `crates/vv-llm/src/chat_clients/openai_compatible.rs`

Used for OpenAI-style `/v1/chat/completions` APIs including OpenAI, DeepSeek, Qwen, Gemini OpenAI-compatible endpoints, ZhiPuAI, Groq, Mistral, Moonshot, MiniMax, Yi, Baichuan, StepFun, xAI, Ernie, and local OpenAI-compatible servers.

Implementation notes:

- Uses typed `async-openai` request/response shapes with a direct reqwest transport so non-success responses retain HTTP status, request id, and `Retry-After` metadata.
- Maps `MessageRole::System`, `User`, `Assistant`, and `Tool` to OpenAI chat messages.
- Maps text and image URL parts for multimodal user messages, preserving canonical image `detail`, `cache_control`, and `x_*` metadata on the OpenAI-compatible wire payload.
- Serializes empty and reasoning-only assistant messages without tool calls as `content: ""`; reasoning stays in `reasoning_content`, while tool-call-only messages continue to omit `content`.
- Maps `ChatTool` into function tools.
- OpenAI-compatible requests support string tool modes and object `tool_choice`; direct Anthropic and Bedrock adapters accept only their mapped string modes and reject generic object forms.
- Maps explicit `reasoning_effort` to the same top-level field, validates the selected model with the configured capability policy, and rejects conflicting controls.
- Settings factories reject `response_api: true` because this adapter only implements Chat Completions.
- Forwards `ChatRequestOptions::thinking` as the top-level `thinking` request field when explicitly set.
- `ThinkingPreference` is normalized into that existing field before the adapter runs, so typed and legacy callers share the same request path.
- Normalizes completion content, tool calls, and usage into `ChatResponse`.
- Normalizes stream content, tool-call chunks, usage chunks, and done state into `ChatStreamDelta`.
- `create_stream` always sends `stream: true` and defaults missing `stream_options` to `{"include_usage": true}` so opt-in providers return their final usage chunk. Explicit caller-provided `stream_options` are preserved; completion requests are unchanged.
- Captures the raw `usage` object before typed response deserialization for both completion and stream responses.
- Maps `prompt_tokens_details.cached_tokens`, `input_tokens_details.cached_tokens`, the official top-level `cached_tokens` field, and compatible top-level cache fields to `ChatUsage.cache_read_input_tokens`; cache creation/write variants map to `ChatUsage.cache_creation_input_tokens`.
- Generic clients preserve a completely omitted cache-read value as `None`. Only clients created by `create_chat_client(BackendType::Moonshot, ...)` normalize complete cache-read omission to `Some(0)`, for both completion and stream responses. Present `null` or malformed cache-read fields remain `None`, and `raw_usage` is never modified with synthetic fields.
- Extracts tagged reasoning from streamed content for `<think>...</think>` and Gemini `<thought>...</thought>` style tags.

Keep OpenAI-compatible behavior generic unless a provider requires a settings-level transport distinction.

## Anthropic Direct

Module: `crates/vv-llm/src/chat_clients/anthropic.rs`

Used for direct Anthropic Messages API.

Implementation notes:

- Uses one reqwest client per adapter. The previous SDK path did not preserve structured HTTP failures and complete streaming usage on plain requests. All direct requests now use the same Messages mapping.
- Extracts system messages into the Anthropic system prompt field.
- Maps text and image data URL content into Anthropic message content.
- Maps explicit `reasoning_effort` to `output_config.effort` on the JSON request path, preserving sibling fields and rejecting conflicting controls.
- Forwards `ChatRequestOptions::thinking` through the JSON request path when explicitly set.
- `ThinkingPreference` is normalized into that existing field before the adapter runs.
- Maps non-streaming text responses, input/output usage, cache reads, cache creation, and raw usage into `ChatResponse`.
- Accumulates direct JSON stream usage across `message_start` and `message_delta`, retaining initial input/cache values with the final output count.
- Streamed tool starts and argument fragments preserve the provider's content-block index. The initial `input: {}` is a placeholder and emits empty argument text; actual `input_json_delta` fragments are concatenated by consumers. Missing or malformed indices remain absent rather than being synthesized.
- The adapter buffers incoming bytes until an SSE event is complete before decoding UTF-8. Bedrock reuses a separate typed Converse client.
- Offline normalizer regressions cover interleaved tool indices, assembled JSON arguments, and absent/invalid indices. See the [streaming event format](https://platform.claude.com/docs/en/build-with-claude/streaming) and [input accumulation semantics](https://platform.claude.com/docs/en/agents-and-tools/tool-use/fine-grained-tool-streaming).

`anthropic_plain_messages_reuse_connection_and_preserve_context_errors` verifies connection reuse, cache usage and HTTP error classification on ordinary text requests. Native Messages requires `max_tokens`. Explicit options take precedence over configured and catalog limits.

## Anthropic Bedrock

Module: `crates/vv-llm/src/chat_clients/anthropic.rs`

Selected when `ResolvedModelConfig.endpoint.endpoint_type == "anthropic_bedrock"` or `is_bedrock == true`.

Implementation notes:

- Uses `aws-sdk-bedrockruntime` Converse and ConverseStream.
- Sends effort, thinking, and explicit extra fields through `additional_model_request_fields` after validating controls.
- Requires `region` and AWS credentials in endpoint `credentials`.
- Maps text, data URL images, assistant tool-use turns, and tool-result turns.
- Maps `ChatTool` to Bedrock tool configuration.
- Normalizes text, tool calls, reasoning deltas, usage, and done events from Bedrock streams. Bedrock `cache_write_input_tokens` is exposed as `ChatUsage.cache_creation_input_tokens` while the provider key remains in `raw_usage`.
- Converts Bedrock `Document` values to JSON strings for normalized tool arguments.

For Bedrock image support, use data URLs in `MessageContent::ImageUrl`. The adapter decodes the data URL and maps the media type to the Bedrock image format.

## Vertex OpenAI-Compatible

Module: `crates/vv-llm/src/chat_clients/vertex.rs`

Selected when `ResolvedModelConfig.endpoint.endpoint_type == "openai_vertex"`.

Implementation notes:

- Wraps `OpenAiCompatibleChatClient`.
- Exchanges Google credentials for a bearer access token before building the inner OpenAI-compatible client.
- Supports user refresh-token credentials: `refresh_token`, `client_id`, and `client_secret`.
- Supports service-account credentials: `private_key` and `client_email`.
- Caches fresh access tokens in process and refreshes when needed.
- Delegates completion and streaming normalization to the OpenAI-compatible adapter.

Do not store refreshed access tokens in settings files. The cache is in memory only.

## Embeddings

Module: `crates/vv-llm/src/embedding_clients/`

Implementation notes:

- Uses `async-openai` for OpenAI-compatible embeddings.
- `create_embedding_client` currently returns `OpenAiCompatibleEmbeddingClient`.
- `EmbeddingResponse` normalizes model id and embedding vectors.

## Rerank

Module: `crates/vv-llm/src/rerank_clients/`

Implementation notes:

- Uses `CustomJsonHttpRerankClient`.
- `RerankMapping` currently carries HTTP method and path. The implemented request uses POST with bearer auth and a JSON body.
- The default SiliconFlow mapping uses `/rerank`.
- Normalizes `results[].index` and `results[].relevance_score`.

If adding a new rerank protocol, prefer a separate adapter when the response semantics differ instead of growing one large dynamic mapping layer.

## Provider Change Checklist

- Keep public types provider-neutral.
- Add request-shape tests for serialization and role/content/tool mapping.
- Add stream-normalization tests for content, reasoning, tool-call chunks, usage, and done markers when streaming changes.
- Add or update live tests for the real transport if credentials are available.
- Update `README.md`, `README_ZH.md`, and this docs directory when externally visible behavior changes.

## OpenAI Decisions

Module: `crates/vv-llm/src/decision_clients/mod.rs`. Uses typed vv-llm request/response
structs and existing reqwest because async-openai 0.40.2 does not expose Decisions.
Only OpenAI/default endpoint transports are supported. The adapter validates
capabilities, canonical request shapes, answer correspondence and distributions,
and reuses `utilities/http.rs` error normalization. It does not choose thresholds.
