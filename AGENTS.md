# Tonic

Windows-first Rust, Tauri v2 and React desktop app for managing local inference through llama-swap.

Tonic is a configurator. Keep inference, swapping, preload and idle eviction in llama-swap. Saved routes must work after the desktop UI closes. Independent operation is the default. Only the **Session only** mode stops the current session's router on exit. Keep hardware suggestions opt-in and avoid adding a resident Tonic scheduler.

## Verification from the repository root

- Setup and development: `pnpm install`, then `pnpm tauri dev`.
- Frontend: `pnpm exec tsc --noEmit` and `pnpm build`.
- Rust: `cargo test --manifest-path src-tauri/Cargo.toml`, `cargo fmt --manifest-path src-tauri/Cargo.toml --check` and `cargo clippy --manifest-path src-tauri/Cargo.toml --all-targets -- -D warnings`.
- Packaging: `pnpm tauri build` or [build.ps1](build.ps1) with `-Choice 1` for the executable or `-Choice 2` for the installer too. See [release CI](.github/workflows/release.yml) for automated checks and publishing.

## Project guides

- [Architecture, IPC and state](.ai/docs/architecture-and-state.md) covers persistence, blocking work, telemetry and optional benchmarks.
- [Backends and models](.ai/docs/backends-and-models.md) covers installation, downloads, discovery, stable IDs and safe deletion.
- [Router lifecycle](.ai/docs/llama-swap-routing.md) covers ownership, hot reloads, groups, the standalone Sherpa adapter and the isolated router smoke test.
- [Chat and capabilities](.ai/docs/chat-and-capabilities.md) covers model controls, streaming and saved conversations.
- [UI standards](.ai/docs/ui-style-and-quality.md) covers visual tokens, window chrome and interaction rules.
- [README maintenance](.ai/docs/readme-maintenance.md) covers keeping `README.md` and `docs/screenshots/` evergreen without changelog or recency bias.
- For catalog additions or upstream asset changes, follow [add-backend](.agents/skills/add-backend/SKILL.md).

## Working Principles

- Follow the relevant guide links above, then inspect the underlying source files before relying on any description of current behaviour.
- Distinguish observed behaviour in code from intended outcomes. If they disagree, cite the evidence for each and surface the discrepancy when it matters; preserve recorded rationale and ask before resolving an ambiguity that needs an owner's decision.
- When a code change would make a guide or skill misleading for a future reader, update the affected explanation and links in the same change. Skip doc churn for routine edits that leave existing guidance accurate.
