# Chat and model capabilities

## Choosing model controls

[ChatView](../../src/components/chat/ChatView.tsx) stays mounted while hidden so tab changes preserve drafts and active streams. Keep model selections compatible with the [derived ID contract](backends-and-models.md).

[Capability detection](../../src-tauri/src/capabilities.rs) checks router status before probing a model. On a cache miss, a blocking worker looks up the model and inspects GGUF header metadata and the chat template. Missing evidence can produce an unknown result. Only query `/upstream/<model_id>/props` for a model reported as `ready` in `/running`. This avoids starting inference just to render controls. A failed or timed-out probe falls back to the baseline.

The cache uses model ID and a 60-second lifetime. Live results require a ready model. Offline results can be upgraded while running. Invalidate affected entries when changing overrides, model files or runtime configuration. An ID alone cannot distinguish replacement weights.

## Sending and stopping a turn

1. [chat.rs](../../src-tauri/src/chat.rs) registers a cancellation sender by stream ID and starts an async task. Reuse router status for capability detection and use the [serialized startup path](llama-swap-routing.md) when stopped.
2. Build the OpenAI request with system instructions, message history and image data URLs. Preserve omitted automatic sampling settings. Check the template before mapping thinking controls to `enable_thinking`, reasoning effort or a token budget. Test explicit off, on and automatic modes against both supported and unknown templates.
3. Stream `/v1/chat/completions` as SSE. Buffer bytes across network chunks before parsing lines. Route `chat-stream` events by stream ID. Keep status, reasoning and answer deltas separate and preserve usage and timing metrics.
4. Stop signals the registered sender. Check cancellation while waiting for the response and reading the stream. Every terminal path must clean up its registration and report one of `done`, `cancelled` or `error`.

## Timing

[Chat](../../src-tauri/src/chat.rs) starts its timer before the router status check, auto-start and capability lookup. The first reasoning or answer delta counts toward time to first token. The [Monitor inference test](../../src-tauri/src/llama_swap.rs) measures the HTTP request through body receipt and shows prompt and generation timings when the backend supplies them. These measurements cover different intervals.

## Conversation storage

Use the [application data directory](architecture-and-state.md) and one JSON file per conversation. Accept IDs matching `^[A-Za-z0-9_-]{1,128}$` before constructing paths. Saves use atomic replacement. The in-memory summary index reuses entries with matching size and modification time. Saving or deleting evicts the affected entry. A cold listing still reads full conversations.

When changing this contract, check [chat tests](../../src-tauri/src/chat.rs), [template tests](../../src-tauri/src/capabilities.rs) and [summary regressions](../../src-tauri/src/regression_tests.rs). Exercise tab switching, stop during generation and reopening a saved conversation in the desktop app.
