---
name: add-backend
description: Add a new upstream inference backend or update release asset patterns in Tonic's Windows backend catalog, wiring routing, model scanning, and process monitoring together. Use when adding a new backend to BACKEND_CATALOG or fixing broken GitHub release asset regexes.
---

# Add or Update a Catalog Backend

Read [catalog and model contracts](../../../.ai/docs/backends-and-models.md). Use A for release changes and both workflows for a new runtime.

## A. Repair release matching

1. Confirm the repository, Windows x64 artifact, variant, archive layout, executable and companion DLL archive. Inspect actual filenames from `https://api.github.com/repos/<owner>/<repo>/releases?per_page=10` or recorded release JSON. Check which release Tonic selects across all variants.
2. Update anchored asset and companion patterns in [backends.rs](../../../src-tauri/src/backends.rs). Preserve existing IDs because they key installations and overrides. Confirm the selected release supplies any required companion.
3. Add positive and negative filename fixtures per changed variant. Include near misses for architecture, CPU versus CUDA and CUDA major. Test companion matching separately.
4. If packaging changed, inspect [archive extraction](../../../src-tauri/src/archives.rs) and staged binary discovery. Check executable paths before registration. Verify any fallback supports the command Tonic generates. Leave unrelated routing and scanning untouched.

## B. Integrate a new runtime

1. Confirm license, supported builds, model formats, protocol, port flag, health behavior and runtime dependencies. Define a BackendSpec and apply A. Distinguish routable inference servers from routers, CLI tools and libraries. The installer expects a discoverable primary file.
2. For servers, follow [router conventions](../../../.ai/docs/llama-swap-routing.md). Extend `build_models_and_groups` in [llama_swap.rs](../../../src-tauri/src/llama_swap.rs). Quote executable and model paths, preserve the literal `${PORT}` placeholder, pass extra arguments and choose a compatible readiness check. Test generated YAML with spaces in paths and missing binaries. Confirm non-routable entries stay out of automatic routing.
3. For new detection rules update [inventory discovery and resolution](../../../src-tauri/src/inventory.rs). Review [model inference and file eligibility](../../../src-tauri/src/models.rs), including `infer_gguf_backend_and_task`, `infer_hf_backend_and_task_with_meta` and `is_downloadable_hf_file`. Preserve sanitized IDs. Test compatible and incompatible files.
4. Review [process matching](../../../src-tauri/src/monitor.rs). Keywords also authorize termination by substring. Use specific executable names and check unrelated names for false matches.
5. Always inspect [backend cards](../../../src/components/BackendsView.tsx), [model controls](../../../src/components/ModelsView.tsx) including `LLM_FLAG_BACKENDS`, and [types](../../../src/types.ts). Check task filters, download eligibility and flags even for existing categories. For chat-specific behavior follow [capability detection](../../../.ai/docs/chat-and-capabilities.md).

## Verification

Run the [root verification commands](../../../AGENTS.md) for affected layers. Exercise the [rollback and cancellation regressions](../../../src-tauri/src/regression_tests.rs) when changing installation. Verify failed extraction or missing executables leave an existing installation usable.

For a live check, use a disposable installation directory. Refresh Backends, confirm the resolved version and asset size, install the variant and inspect the registered executable. For a server, inspect generated YAML and test load, readiness and unload with a compatible model. Report live steps skipped. Update guides when their contracts change.
