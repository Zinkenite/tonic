# UI Style & Quality Standards

Tonic is a dense, native-feeling Windows desktop control plane built with React 19, Tailwind CSS v4, and `lucide-react`. Its visual language is **midnight slate + warm amber**, designed for high information density without visual clutter.

## Color System & Surface Hierarchy

Tonic is dark-only (`color-scheme: dark` in `src/index.css`). Keep surfaces layered cleanly from background to foreground:

| Role | Token / Hex | Usage |
| --- | --- | --- |
| App canvas | `--bg-app` (`#0b0e14`) | Root viewport, main workspace background, primary CTA text on amber. |
| Chrome & sidebars | `--bg-panel` (`#0f131b`) | `TopBar`, left sidebars (`ModelsView`, `ChatSidebar`), structural panels. |
| Cards & surfaces | `--bg-surface` (`#131822`) / `#141a24` | Backend/model cards, segmented pill tracks, router cluster, inputs. |
| Modals & popovers | `#121721` | `ConfirmDialog`, `Select` menus, Downloads popover (`border-[#242e40] shadow-2xl`). |
| Elevated controls | `--bg-elevated` (`#18202e` / `#1a2230`) | Secondary buttons, hover fills, neutral active states. |
| Borders | `--border-subtle` (`#1c2332`), `--border-default` (`#222c3e`), `--border-strong` (`#33486b`) | Panel dividers, card borders (`hover:border-[#2c384e]`), focus/selected accents. |
| Text | `--text-primary` (`#f3f6fb` / `#e6ecf5`), `--text-secondary` (`#9aa4b8`), `--text-muted` (`#687389`) | Headings/body, labels/descriptions, metadata/counts/section headers. |

### Accent & Semantic Colors

- **Primary brand accent (Amber):** `--accent` (`#f5a623`), `--accent-bright` (`#f5b038`), hover `#f7b643`.
  - Primary solid CTAs: `bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] font-semibold` (e.g., `Start`, `Update`, non-destructive confirm).
  - Active nav/filter pills: `bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30`.
  - **Restraint rule:** Do not apply heavy yellow/amber backgrounds across whole list rows or cards. Reserve amber for primary actions, active nav/scope pills, progress bars, and small indicators; use cool slate elevation (`bg-[#1d273b] border-[#384c70] text-[#f3f6fb]`) for selected variant pills and neutral selections.
- **Semantic status colors:**
  - **Emerald** (`emerald-400` / `emerald-300` / `emerald-500/15`): router running, model loaded, `Fits VRAM`, completed downloads, valid tokens.
  - **Sky** (`sky-400` / `sky-300` / `sky-500/15`): externally running router (`Ext`), `Fits RAM`, informational badges.
  - **Amber**: update available, `Partial Offload`, `Tight VRAM (Multi)`, warnings.
  - **Rose** (`rose-500` / `rose-400` / `rose-300`): destructive confirmations, errors, cancel-download, `Exceeds RAM`, window close hover (`hover:bg-rose-500/80`).

## Typography, Radii & Iconography

- **Font stack:** `"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif` (`src/index.css`) with antialiased rendering.
- **Type scale:**
  - `text-xs` (12px): default for buttons, nav items, inputs, list rows, and form labels.
  - `text-[11px]`: metadata, counts, badges, helper copy, and uppercase section labels (`text-[11px] font-semibold tracking-wider uppercase text-[#657086]`).
  - `text-sm` to `text-base` (`font-semibold tracking-tight`): dialog titles, view headers, card titles.
  - `font-mono`: always use monospace for endpoints/ports, byte sizes, counts, latencies, PIDs, tokens/sec, YAML, and logs.
- **Radii:** `rounded-lg` for buttons, inputs, and compact pills; `rounded-xl` for cards, segmented controls, popovers, and toasts; `rounded-2xl` for modal dialogs; `rounded-full` for status dots and badges.
- **Icons:** Use `lucide-react` exclusively (`w-3.5 h-3.5` in buttons/nav/pills; `w-4 h-4` in headers and dialogs).
- **Scrollbars:** Styled globally in `src/index.css` (7px subtle slate thumb, transparent track).

## Frameless Shell & Layout Structure

- **Frameless desktop window:** `src-tauri/tauri.conf.json` sets `"decorations": false` (default `1380×860`, minimum `1024×680`). `src/App.tsx` wraps the app in `border border-[#1a2230]` when unmaximized and removes the border when maximized.
- **`TopBar` (`h-[52px]`):** Marks empty chrome and brand areas with `data-tauri-drag-region`, supports double-click to toggle maximize (ignoring interactive elements), centers the navigation pill, and groups router status/toggle, downloads popover, and window controls on the right.
- **Independent scroll panes:** The root layout is `h-screen w-screen flex flex-col overflow-hidden` with `flex-1 min-h-0` content panes. Never let the entire window scroll; each sidebar, list, and detail pane manages its own `overflow-y-auto`.
- **Consolidated cards:** Group related variants on one card with inline variant pills (as in `BackendsView.tsx`, defaulting to installed variant → GPU-recommended variant → first variant) rather than repeating separate cards per build.

## Shared UI Primitives

- **Custom dropdowns (`src/components/Select.tsx`):** Always use `Select` instead of native `<select>` so menus match the dark theme and support `Escape` and outside-click dismissal.
- **Destructive confirmations (`src/components/ConfirmDialog.tsx`):** Never use `window.confirm`. Every destructive action (uninstall backend, delete local model, delete/clear conversation, kill process) must open `ConfirmDialog` with `destructive={true}`, `busy` state lock, and `Escape`/backdrop dismissal when not busy.
- **Desktop integrations:** Use `@tauri-apps/plugin-dialog` (`open`) for file/folder pickers, `@tauri-apps/plugin-opener` (`openUrl`) for external URLs, and `api.openInExplorer` for revealing local paths.
- **Toasts:** Surface transient confirmations and errors via `notify("info" | "error", text)` in `src/App.tsx` (bottom-right floating toast, 4.5s timeout).

## Interaction & Quality Bar

- Preserve drafts and active work across navigation. Guard unsaved edits and make validation failures and restart requirements visible. See [chat lifecycle](chat-and-capabilities.md).
- Show progress, transfer speed, ETA, extraction and cancellation for downloads. Distinguish loading, reasoning, generated text and final metrics in chat. Keep Stop accessible.
- Follow streaming output only near the bottom. When the user scrolls up, pause and offer a jump back.
- Keep Ctrl/Cmd+K for model search and Escape for dismissible overlays. In chat, Enter sends, Shift+Enter inserts a newline and pasted images become attachments. Acknowledge copy actions inline.
- Give empty or blocked views a reason and a next action. Show memory fit, recommended variants and external router ownership where users make decisions.
- Provide visible keyboard focus, pointer feedback and clear disabled states. Prevent duplicate actions while busy.
