# Changelog

## 0.9.0 - 2026-12-23

- Reuse Anthropic HTTP and Bedrock clients. Preserve context errors and cache usage for plain Messages requests, including UTF-8 split across stream chunks.
- Use configured or catalog output limits for native Anthropic Messages. Custom models without a limit require `max_tokens`. Map explicit OpenAI reasoning limits to `max_completion_tokens`.
- Cache the Decision model catalog and keep settings overrides independent.
- Move local BPE support behind `tokenizers`. Propagate remote counting failures and trim explicit text histories on token boundaries without splitting Unicode scalars.

## 0.8.15 - 2026-12-22

- Add `qwen4-max` and `qwen4-35b-a3b` through shared contract 1.3.14 (catalog revision 33).

## 0.8.14 - 2026-12-17

- Add `gpt-6.3-astra` through shared contract 1.3.13 (catalog revision 31).

## 0.8.13 - 2026-12-05

- Add `MiniMax-M4` through shared contract 1.3.12 (catalog revision 30).

## 0.8.12 - 2026-12-02

- Add ZhipuAI `glm-5.4` through shared contract 1.3.11 (catalog revision 29),
  with 1M context, 128K output, multimodal input, tools, JSON object mode,
  streaming, and low/high/max reasoning effort.

## 0.8.11 - 2026-11-20

- Adopt shared contract 1.3.10 and catalog revision 28 with `gemini-4-hydrogen`:
  unified 1,048,576-token input/output limit, 1,048,576-token maximum output
  for long decodes, text/image/video/audio input, tools, structured output,
  and low/medium/high/xhigh reasoning efforts.

## 0.8.10 - 2026-11-19

- Adopt shared contract 1.3.9 and catalog revision 27 with `gemini-4-neon`:
  unified 1,048,576-token input/output limit, 1,048,576-token maximum output
  for long decodes, text/image/video/audio input, tools, structured output,
  and low/medium/high/xhigh reasoning efforts.

## 0.8.9 - 2026-11-18

- Adopt shared contract 1.3.8 and catalog revision 26 with `gpt-6.2-astra`
  and `gpt-6.2-sol`: 1.05M context, 128K maximum output, text/image input,
  tools, structured output, and low/medium/high/xhigh/max reasoning efforts.

## 0.8.8 - 2026-11-11

- Adopt shared contract 1.3.7 and catalog revision 25 with `claude-fable-5-2`: 1M context, 128K maximum output, text/image input, tools, always-on adaptive thinking, and low/medium/high/xhigh/max reasoning efforts.

## 0.8.7 - 2026-11-11

- Add `gemini-4-carbon` with a unified 1,048,576-token context, 65,536-token synchronous output limit, text/image/video/audio input, tools, structured output, and low/medium/high reasoning efforts.
- Adopt shared contract 1.3.6 and catalog revision 24.

## 0.8.6 - 2026-11-10

- Adopt shared contract 1.3.5 and catalog revision 23 with `gpt-6.1-terra`: 1,050,000-token context, 128,000-token maximum output, text/image input, structured output, and none/low/medium/high/xhigh/max reasoning efforts.
- Tool calling requires the Responses API; existing runtime transport support is unchanged.

## 0.8.4 - 2026-11-01

- Fix direct Anthropic JSON streaming to retain content-block indices and omit the empty initial input placeholder from argument text; completion conversion is unchanged.

- Prepare local contract 1.3.4 fixture adoption for reordered/sparse streamed tool indices; no publication is implied.
- Add regression coverage for interleaved ID-less OpenAI-compatible tool deltas; the adapter already preserves provider indices.

## 0.8.3 - 2026-10-24

- Adopt shared contract 1.3.3 and catalog revision 22 with `kimi-k3.1-pro`: 1,048,576-token
  context and maximum output, text/image/video input, tools, strict JSON Schema
  output, always-on thinking, and low/high/max reasoning efforts.

## 0.8.2 - 2026-10-20

- Adopt shared contract 1.3.2 and catalog revision 21 with `MiniMax-M3.1-Flash`,
  a 1M-context multimodal agent model with 512K output, tools, mandatory
  thinking, and five reasoning-effort choices.

## 0.8.1 - 2026-10-14

- Add `gemini-4-argon` with a unified 1,048,576-token context, 65,536-token
  synchronous output limit, text/image/video/audio input, tools, structured
  output, and low/medium/high reasoning efforts.
- Adopt shared contract 1.3.1 and catalog revision 20.

## 0.8.0 - 2026-10-08

- Add `claude-haiku-5-5` from shared catalog revision 19 with a 1M context
  window, 128K output limit, image input, tools, and five reasoning efforts.

- Add standalone decision clients with predicate, choice, score, and refusal
  responses, independent decision_backends settings, and opt-in live smoke tests.
- Adopt shared contract 1.3.0, catalog revision 19 and decision conformance fixtures.

## 0.7.5 - 2026-10-07

- Omit temperature, top_p, top_k and legacy thinking budgets from Gemini 3+
  requests, including nested provider overrides; preserve Gemini 2.5 behavior.
- Normalize thinkingLevel to thinking_level and reject conflicting controls.
  Budget-only requests use the provider default; select reasoning_effort or
  thinking_level explicitly when an effort level is required.
- Adopt contract 1.2.2, catalog revision 17 with low/medium/high efforts for
  Gemini 3.7 Flash and 3.8 Flash.


## 0.7.4 - 2026-10-03

- Allow the duplicate `must_use` attributes generated by `async_trait` on
  the four public async traits for compatibility with Rust 1.99 Clippy.
- Include the Qwen Flash-Next catalog changes from 0.7.3.

## 0.7.3 - 2026-10-03

- Adopt contract 1.2.1, catalog revision 16 with the single public ID `qwen3.8-flash-next`;
  DashScope uses endpoint `model_id` to select `qwen3.8-flash`.

## 0.7.2 - 2026-09-30

- Adopt catalog revision 14 with OpenAI `gpt-6.1-sol`.

## 0.7.1 - 2026-09-29

- Adopt catalog revision 13 with Claude Opus 5.5, Claude Sonnet 5.5, Gemini 3.8 Flash, GPT-6 Sol, and GPT-6 Luna.

## 0.7.0 - 2026-09-29

- Adopt vv-llm-contract 1.2.0 and catalog revision 10 with per-model effort choices, aliases, and endpoint capability overrides.
- Add effort validation policies to OpenAI-compatible, Anthropic, Bedrock, and Vertex adapters and preserve requested effort during fallback.
- Preserve thinking budgets and explicit legacy capability overrides, validate malformed capability metadata, and keep settings round trips stable.
- Reject conflicting wire-model or reasoning controls and unsupported Responses endpoints.

### Compatibility

Warn remains the default policy; conflicting controls fail even with passthrough. ModelCapabilities has additional public fields, so exhaustive struct literals must include them or use ..Default::default(). Existing last-write-wins parameter overrides must be reconciled by callers.
