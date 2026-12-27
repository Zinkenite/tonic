# Tonic desktop UX audit

## Verdict

Tonic looks coherent and feels designed for someone who already knows how llama-swap works. It makes that person efficient. It makes everyone else assemble a mental model of the system from five different screens. The biggest design mistake is making a working endpoint harder to find and verify than a chat prompt.

The product should help someone answer three questions at a glance. Which models can I use? How do I connect another app? What keeps running when I leave? A user who has only installed an embedding model should be able to finish setup with complete confidence.

**Scope.** I reviewed the five repository screenshots, current React source, product guides and README. Screenshots illustrate composition and may differ from the working tree. Findings about interactions are code traces. The reproduction steps below are proposed tests. I did not run the Windows app, measure task times, test a screen reader or observe users. Severity reflects consequences and likely friction, without usage analytics.

## Fix trust failures first

### 1. An unrelated preference can erase a settings draft

Edit the port in Settings without saving. Go to Backends, change Show technical details, then return. [BackendsView](../src/components/BackendsView.tsx#L941) calls [App](../src/App.tsx#L559), which replaces the settings object. [SettingsView](../src/components/SettingsView.tsx#L78) copies that object over the entire draft. Keeping the tab mounted doesn't protect the edits. External settings events have the same risk.

Track edited fields against a saved baseline. Merge incoming changes into untouched fields. If the same field changed elsewhere, show both values before saving. Test saving after the sequence above and verify both changes survive reopening. Also test a failed preference write.

### 2. A failed deletion can look successful

Force a rejected model deletion with two models visible. [App](../src/App.tsx#L439) reports the error and resolves the callback. [ModelsView](../src/components/ModelsView.tsx#L645) then switches selection and closes the dialog. The error toast expires. This is especially dangerous with similar filenames because the next attempt may target a different model.

Return an explicit result from mutations. Keep the failed target, path and error together with Retry and Cancel. Change selection only after success. Audit the same contract for override saves, where the caller resets its sync marker after a caught failure. Separately, [endpoint copy](../src/components/TopBar.tsx#L140) acknowledges success before the clipboard write resolves. Await it and offer selectable text on failure.

### 3. Destructive dialogs have a visual boundary only

[ConfirmDialog](../src/components/ConfirmDialog.tsx#L27) handles Escape and backdrop clicks, but supplies no focus entry, containment, restoration or programmatic title association. [Ctrl+K](../src/App.tsx#L337) can still navigate behind it. A dialog inside a hidden mounted tab can retain its window listener.

Use one accessible modal primitive. Start destructive confirmations on Cancel, give the close button a name, make the background inert, and route shortcuts only to the topmost overlay. Restore focus to the opener or the next sensible row after deletion. Verify Tab, Shift+Tab, Escape, Ctrl+K and Ctrl+S with a dialog open, including while busy.

## Rework the first successful connection

[App opens Chat](../src/App.tsx#L28). [Chat filters for chat and vision](../src/components/chat/ChatView.tsx#L142), but passes the presence of *any* local model to its [empty state](../src/components/chat/ChatMessageList.tsx#L200). Someone with a fully functional speech or embedding route can be told to install a backend. Even when that advice is correct, the primary button opens Models, and the user has to identify the missing engine themselves.

**Replace this decision tree.** Open Models on an unconfigured installation. Restore the last useful workspace on subsequent launches. Keep Chat one click away. Place a compact setup area in the empty detail pane. Derive it from actual prerequisites and hide it when the route works. Avoid a mandatory wizard or another permanent dashboard.

| Observed state | What the user should see | Primary action |
| --- | --- | --- |
| Still scanning | Checking configured folders | Show progress without premature install advice |
| No local files | Use models already on this PC, or download one | Add existing folder / Browse models |
| Files found, engine missing | Name the selected file and compatible engine | Open the matching engine with compatible builds visible |
| Router binary missing | Explain why the shared endpoint needs llama-swap | Open llama-swap installation |
| Configured, router stopped | Show the saved route and expected address | Start router |
| Router running, model unloaded | Available on demand. First request loads the model | Copy connection details or run a supported test |
| Only non-chat routes | Identify the working tasks and explain Chat compatibility | View routes, with Browse chat models secondary |
| External router | Identify who controls it and what Tonic can verify | Inspect endpoint |
| Scan or startup failed | Show the failing path or process and the last error | Retry or open the relevant setting |

Preserve the selected model through installation and return to it afterward. Keep hardware suggestions opt-in. Never initiate a download, load, benchmark or test merely because a view opened.

## Make the router understandable

The [title bar](../src/components/TopBar.tsx#L310) makes stopping the shared service more explicit than connecting to it. The [connection test](../src/components/MonitorView.tsx#L1572) sits in the third tab of a logs panel. An API user needs the address and exact model ID together. Today those are distributed between the title bar, model detail and Monitor.

* **Keep the compact status control.** Open a connection panel showing the full selectable base URL, selected model ID, ownership, effective exit behavior and last test result. Keep quick copy. Link directly to the existing test with the model preselected. For tasks without a supported test, say what was verified.
* **Separate availability from residency.** Use “Available on demand” for a configured route on a running router, “Loaded” for memory residency, and “Test passed” only for a successful request. Show the test time and invalidate stale results when the endpoint or model changes. Preload describes startup behavior. It does not imply permanent residency.
* **Protect shared work.** [Stop](../src/App.tsx#L350) immediately calls the router API. Restart and Unload All also deserve an impact summary. When work may be disrupted, name the affected models and warn that other clients may lose requests. A loaded count cannot establish whether requests are active. Keep Start direct and preserve the external-owner guard.
* **Make closing predictable.** Show “Keeps running after Tonic closes” or “Stops when Tonic closes” for the applicable managed session. Distinguish the optional Tonic MCP server, which requires the app to stay open. Keep independent operation as the default. All scheduling and eviction remain in llama-swap.

## Screen-by-screen design decisions

### [Models](screenshots/models.png) — rebuild the detail header

The split view, Library/Discover switch, running group and search are worth keeping. The selected model competes with two rows of metadata, six actions, tabs, a readiness banner and an expert form. A healthy CUDA banner consumes space on every visit while the useful connection details remain scattered.

Lead with model name, task, route state and a short explanation of any blocker. Give the relevant action priority, such as Install engine, Chat or Test audio. Keep Copy ID visible. Move file management and deletion into a clearly labelled menu. Collapse healthy runtime information to one line. Expand exceptions inline. Keep expert controls one click away and remember the user's preferred level of detail.

Group controls by what they change. Put runtime and memory together, startup and idle behavior together, then advanced flags. Show inherited values numerically, for example “Use global default (10 min)” instead of asking users to infer blank versus zero. Preview whether saving affects the running model now or on its next load. Retain the sticky save bar and draft guard.

### [Backends](screenshots/backends.png) — replace the default grid

The screenshot gives the single router a whole grid row while an engine name is reduced to “Rust…”. A long installed-build badge wins space over the identity of the software. With separate status filters, category filters, sort, search and view controls, there is more machinery for filtering eight entries than for choosing among them.

Use a full-width router summary, then default to the existing list presentation with engine name, supported tasks, active build, status and one action. Put variant comparison, source, license, probe and removal in expanded details. Keep status filters and search. Surface task filtering when arriving from a model. Test long build names and multiple installed variants at minimum width. Never truncate the only visible identifier.

### [Monitor](screenshots/monitor.png) — keep the diagnostic layout

This is the strongest expert screen. Resource meters, model residency, processes and logs support a real troubleshooting sequence. Give connection details a direct entry point elsewhere. Make selecting a model highlight its process and filter related logs where attribution is reliable. Distinguish unloading a model from terminating a process. Put termination in a labelled menu with ownership, PID and consequence in the confirmation. Preserve log follow, filtering and copy.

### [Settings](screenshots/settings.png) — split the long form

[SettingsView](../src/components/SettingsView.tsx#L421) groups engine installation paths with network binding, concurrency, lifecycle and startup. MCP appears below Updates & About. Use anchored sections for Storage, Router, Startup, Integrations and Updates. Link directly to the relevant field from failures. Keep one sticky save area with changed sections, validation links and restart impact. A user should be able to find the invalid field without scrolling through the whole form.

### [Chat](screenshots/chat.png) — retain the conversation workspace

The reading column, history and quiet composer work. Keep drafts and streams mounted. Move Unload away from routine model selection into model details, with a scope explanation for shared routes. Make Stop generation unmistakable during streaming. Reserve installation advice for confirmed missing dependencies. A user who deliberately chose an embedding-only setup has completed setup.

## Visual quality and accessibility

Keep the midnight palette, amber accent, restrained borders and native density. Avoid a wholesale reskin. The recurring weakness is that information needed to make decisions is styled like decoration.

* The muted foreground `#687389` has calculated contrast of 4.05:1 on the app canvas, 3.73:1 on cards and 3.43:1 on elevated surfaces. For meaningful small labels use at least 4.5:1. Existing `#808ba0` yields 4.76:1 even on `#18202e` at full opacity. Check actual composited colors for translucent states.
* A source scan found 321 lines matching 9, 10 or 11 px text utilities across components. This measures styling prevalence, not unique visible defects. Use 13–14 px for instructions and values, 12 px for secondary labels, and smaller sizes sparingly for redundant metadata. Remove low-value badges before increasing panel widths.
* Use words for status and reserve bright fills for the next action. Give icon controls accessible names and generous hit areas. Verify focus visibility on custom selects, model rows, title-bar controls and menus. Check Windows scaling at 100%, 125% and 150%, including the configured 1024 × 680 minimum where supported.

## Delivery order and release checks

1. **Trust fixes.** Regression-test dirty settings, failed saves and deletions, clipboard rejection and keyboard isolation. These can ship separately.
2. **First connection.** Implement prerequisite-specific actions and the shared connection panel. Test a clean install, existing model folders, an embedding-only library, a missing binary and an externally owned router.
3. **Daily use.** Refine model actions, engine comparison, Settings navigation and typography. Test long identifiers, multiple GPUs, empty filters and constrained windows.

For usability testing, give participants an existing model folder and ask them to connect another client, make a successful request, close Tonic and repeat the request. Then ask them to configure a session-only run and predict the result before closing. Record wrong turns, unnecessary installs, requests for help and incorrect predictions. A successful redesign lets people complete both tasks without reading YAML, guessing which process owns the endpoint or accidentally interrupting another client.
