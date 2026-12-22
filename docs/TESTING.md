# Testing

Tests are split into local deterministic tests and opt-in live integration tests.

## Local Commands

Run from the repository root:

```bash
python scripts/sync_contract.py --check
python -m unittest scripts/test_sync_contract.py
cargo fmt --check
cargo test
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
```

Documentation-only changes can usually use:

```bash
cargo test --doc
git diff --check
```

Run the full local suite after code changes that touch public types, settings, provider adapters, streaming, auth, tokenizers, or retrieval clients.

## Local Test Files

- `crates/vv-llm/tests/public_api.rs` checks exported API types and construction.
- `crates/vv-llm/tests/settings.rs` checks settings parsing, endpoint binding, provider model override, and transport metadata preservation.
- `crates/vv-llm/tests/chat.rs` checks chat adapter request shapes, factory routing, multimodal mapping, tools, multi-turn tool messages, stream normalization, usage/cache normalization, and Vertex token cache behavior.
- `crates/vv-llm/tests/retrieval.rs` checks embedding and rerank request mapping.
- `crates/vv-llm/tests/utilities.rs` checks message normalization, tokenizer behavior, fallback counting, and retry metadata.
- `crates/vv-llm/tests/protocol_fixtures.rs` checks the versioned OpenAI-compatible request, response, and stream fixture plus the separate retry-header fixture, loaded from `crates/vv-llm/contract/v1.3.14/fixtures/`.
- `crates/vv-llm/tests/middleware.rs` checks versioned hooks, retry integration, and response metadata.
- `crates/vv-llm/tests/reasoning.rs` checks shared effort cases, adapter mapping/conflicts, model changes, capability policies, and endpoint overrides.
- `crates/vv-llm/tests/registry.rs` checks capability-aware fallback, non-fallback errors, and the first-visible-chunk boundary.
- `crates/vv-llm/tests/scripted_client.rs` checks deterministic scripted responses, errors, request recording, and streams.

Prefer deterministic tests for mapping logic. A provider feature should not require a live API call just to verify that local request construction is correct.

Use `ScriptedChatClient` for execution-policy tests. A streaming conformance test
must distinguish an error before the first visible chunk, where fallback is
allowed, from an error after a visible chunk, where replay is forbidden.

Usage normalization tests should distinguish a missing field from explicit zero, cover positive values and malformed numeric values, preserve `raw_usage`, and exercise both completion and final stream usage paths. OpenAI-compatible request-shape tests should also verify assistant text, reasoning-only, empty, and tool-call-only serialization; the default stream usage opt-in; explicit `stream_options` overrides; and that completion requests remain unchanged.

## Live Integration Tests

Live tests are ignored by default and call real provider APIs. They run through:

```bash
VV_LLM_SETTINGS_JSON=/secure/path/llm_settings.json VV_LLM_RUN_LIVE_TESTS=1 \
  ./scripts/run_live_tests.sh
```

Always set `VV_LLM_SETTINGS_JSON` to an explicit, secret-bearing settings file
for a real run. Do not rely on repository-local fallback discovery or print
the file contents. The selected file must contain an endpoint/model binding
for the provider under test and a non-placeholder credential.

The script runs:

```bash
cargo test --test live_tests -- --ignored --test-threads=1
```

The single-threaded mode reduces provider rate-limit noise and makes failures easier to read.

## Live Settings

`VV_LLM_SETTINGS_JSON` is the review-safe way to select live settings. Treat
its target as secret-bearing. Do not print it, paste it into logs, include it
in diffs, or summarize actual key values. The test harness retains a local
fallback for backwards compatibility, but it must not be used as evidence in
reviews or CI.

Use `crates/vv-llm/tests/fixtures/dev_settings.example.json` and `sample_settings.json` for documented shapes and committed examples.

Credential detection accepts:

- Plain API keys in endpoint `api_key`.
- Bedrock `credentials.access_key` and `credentials.secret_key`.
- Vertex refresh-token credentials: `refresh_token`, `client_id`, and `client_secret`.
- Vertex service-account credentials: `private_key` and `client_email`.

`VV_LLM_ALLOW_EMPTY_KEYS=1` can bypass credential validation for local fixture-debugging only. It does not make live API calls succeed.

## Current Live Coverage

`live_tests.rs` covers:

- DeepSeek OpenAI-compatible chat completion.
- DeepSeek OpenAI-compatible streaming with final usage and done delta.
- DeepSeek `deepseek-v4-flash` typed thinking defaults, explicit enable, and explicit disable.
- Qwen OpenAI-compatible chat with system prompt.
- Qwen `qwen3.7-max` OpenAI-compatible chat completion.
- ZhiPuAI OpenAI-compatible chat completion.
- Anthropic resolved client chat.
- Anthropic `claude-opus-4-8` resolved client chat.
- Anthropic Bedrock image understanding.
- Anthropic Bedrock tool call.
- Anthropic Bedrock tool-result multi-turn conversation.
- Anthropic Bedrock streaming text.
- Anthropic Bedrock streaming tool call.
- Gemini OpenAI-compatible Vertex chat completion when configured.
- SiliconFlow embedding.
- SiliconFlow rerank.

When adding a provider feature, add a deterministic local test first. Add a live test when behavior depends on real provider contracts, auth, or streaming event sequences.

## Failure Handling

- For local test failures, inspect the failing assertion and provider adapter mapping before changing public types.
- For live failures, first distinguish configuration/auth/rate-limit errors from adapter bugs.
- Do not paste secret-bearing provider error payloads into docs or commit messages.
- If a live provider is temporarily unavailable, leave deterministic coverage in place and state exactly which live command failed.

## Reasoning effort live check

The ignored `live_deepseek_reasoning_effort_alias_and_off` test sends none and xhigh
through the settings factory with strict validation. It requires explicit
`VV_LLM_SETTINGS_JSON` and `VV_LLM_RUN_LIVE_TESTS=1`; provider error bodies are
suppressed. Each request has a 45-second wall-clock timeout.

```bash
VV_LLM_SETTINGS_JSON=/secure/path/llm_settings.json VV_LLM_RUN_LIVE_TESTS=1 \
  cargo test -j 1 --test live_tests live_deepseek_reasoning_effort_alias_and_off -- --ignored
```

Decision conformance and local HTTP tests are in `tests/decisions.rs`. The
`decisions` example is an opt-in live smoke: use `VV_LLM_RUN_LIVE_TESTS=1` and
explicit `VV_LLM_SETTINGS_JSON`, then `cargo run --example decisions`.
