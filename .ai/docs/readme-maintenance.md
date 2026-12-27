# README Maintenance

[README.md](../../README.md) is an evergreen product overview for users evaluating, installing, or developing Tonic. It is not a changelog or release announcement.

## Editorial Rules

- **Extend, don't announce.** Fold new capabilities into the existing sections naturally. Never add "New!", "Added in vX.Y", release callouts, or recency-biased phrasing.
- **Describe the product as it is today.** Keep weight proportional to user value, not how recently a feature landed. Remove or tighten descriptions of superseded workflows instead of appending caveats.
- **Verify against source, not commit messages.** Check the underlying code before updating any claim, table row, path, or command.
- **Skip churn for internal changes.** Update `README.md` only when user-facing capabilities, supported backends or variants, views, storage layout, build/install steps, or legal notices change materially.

## Source-of-Truth Checks

| README section | Verify against |
| --- | --- |
| **Overview & Highlights** | Top-level views in [App.tsx](../../src/App.tsx), model detail tabs in [LocalModelDetail.tsx](../../src/components/models/LocalModelDetail.tsx), routing/concurrency in [llama_swap.rs](../../src-tauri/src/llama_swap.rs), MCP in [mcp.rs](../../src-tauri/src/mcp.rs). |
| **Supported Backends** | `BACKEND_CATALOG` in [backends.rs](../../src-tauri/src/backends.rs) (names, repo links, categories, tasks, Windows x64 variants) and category labels in [BackendsView.tsx](../../src/components/BackendsView.tsx). |
| **Installation & Router Lifecycle** | [tauri.conf.json](../../src-tauri/tauri.conf.json), [release.yml](../../.github/workflows/release.yml), and lifecycle modes in [llama-swap-routing.md](llama-swap-routing.md). |
| **Connecting External Clients** | Default host/port and OpenAI/Anthropic endpoints in [llama_swap.rs](../../src-tauri/src/llama_swap.rs) and [state.rs](../../src-tauri/src/state.rs). |
| **Development** | Root verification commands in [AGENTS.md](../../AGENTS.md), [package.json](../../package.json), and [build.ps1](../../build.ps1). |
| **Data & Storage Layout** | Config, backend, adapter, and model paths in [persistence.rs](../../src-tauri/src/persistence.rs), [state.rs](../../src-tauri/src/state.rs), and [adapters.rs](../../src-tauri/src/adapters.rs). |
| **License & Third-Party Notices** | [LICENSE](../../LICENSE), [tauri.conf.json](../../src-tauri/tauri.conf.json), and backend `runtime_note` / `license` fields in [backends.rs](../../src-tauri/src/backends.rs). |

## Screenshots (`docs/screenshots/`)

The README uses a small, consistent set of PNGs under `docs/screenshots/`:

- `chat.png` (hero image at the top)
- `models.png`
- `backends.png`
- `monitor.png`
- `settings.png`

### When to Refresh Screenshots

- Update an existing screenshot when a view's layout, navigation chrome, or primary workflow changes noticeably.
- Prefer replacing the existing view capture over adding extra screenshots. Only add a new screenshot when a major standalone workflow cannot be represented by the existing set.
- If a code change only updates text or adds a backend/model without changing the captured view meaningfully, leave the PNGs untouched.

### Capture Standards

- **Consistent geometry:** Capture Tonic's frameless window at its default `1380×860` logical size (at 150% Windows DPI this produces `2070×1290` PNGs; keep all screenshots in the set at the same dimensions).
- **Clean, realistic state:** Use representative local models and active telemetry rather than empty states, error banners, or warning toasts.
- **No sensitive data:** Exclude Hugging Face tokens, private usernames/paths where practical, and personal chat prompts.
- **Keep file sizes lean:** Optimize PNGs reasonably (roughly 100–250 KB each) and keep `alt` text descriptive.
