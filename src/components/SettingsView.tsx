import React, { useEffect, useMemo, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  ArrowUpCircle,
  Check,
  CheckCircle2,
  Copy,
  ExternalLink,
  Eye,
  EyeOff,
  FileCode2,
  FolderOpen,
  FolderPlus,
  KeyRound,
  Plug,
  Plus,
  RefreshCw,
  RotateCcw,
  RotateCw,
  Save,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import { api } from "../api";
import type {
  AppSettings,
  ConcurrencyMode,
  DetectedModelDir,
  McpServerStatus,
  RouterStatus,
  TrackedAppUpdate,
} from "../types";

interface SettingsViewProps {
  settings: AppSettings;
  routerStatus: RouterStatus | null;
  mcpStatus: McpServerStatus | null;
  appUpdate: TrackedAppUpdate | null;
  onSaveSettings: (
    next: AppSettings,
    restartRouter?: boolean
  ) => Promise<void>;
  onCheckForUpdates: () => void;
  onOpenUpdateDialog: () => void;
  onClearSkippedUpdate: () => void;
  onOpenFolder: (path: string) => void;
  onGoToMonitor: () => void;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  settings,
  routerStatus,
  mcpStatus,
  appUpdate,
  onSaveSettings,
  onCheckForUpdates,
  onOpenUpdateDialog,
  onClearSkippedUpdate,
  onOpenFolder,
  onGoToMonitor,
}) => {
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [detectedDirs, setDetectedDirs] = useState<DetectedModelDir[]>([]);
  const [showToken, setShowToken] = useState(false);
  const [showMcpToken, setShowMcpToken] = useState(false);
  const [copiedMcp, setCopiedMcp] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [savedToast, setSavedToast] = useState(false);

  const [testingToken, setTestingToken] = useState(false);
  const [tokenCheck, setTokenCheck] = useState<{
    ok: boolean;
    message: string;
  } | null>(null);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  useEffect(() => {
    api.detectExistingModelDirs().then(setDetectedDirs).catch(() => {});
  }, [settings]);

  const isDirty = useMemo(() => {
    return (
      draft.modelsDir !== settings.modelsDir ||
      draft.backendsDir !== settings.backendsDir ||
      draft.llamaSwapPath !== settings.llamaSwapPath ||
      draft.listenHost !== settings.listenHost ||
      draft.listenPort !== settings.listenPort ||
      draft.defaultTtlSecs !== settings.defaultTtlSecs ||
      draft.autoStartRouter !== settings.autoStartRouter ||
      draft.sessionOnly !== settings.sessionOnly ||
      draft.startRouterOnWindowsStartup !==
        settings.startRouterOnWindowsStartup ||
      draft.concurrencyMode !== settings.concurrencyMode ||
      draft.autoCheckUpdates !== settings.autoCheckUpdates ||
      draft.hfToken !== settings.hfToken ||
      draft.mcpEnabled !== settings.mcpEnabled ||
      draft.mcpPort !== settings.mcpPort ||
      draft.mcpToken !== settings.mcpToken ||
      JSON.stringify(draft.extraModelDirs) !==
        JSON.stringify(settings.extraModelDirs)
    );
  }, [draft, settings]);

  const routerNeedsRestart = useMemo(() => {
    if (!routerStatus?.running || !routerStatus.managedByTonic) return false;
    return (
      draft.listenHost !== settings.listenHost ||
      draft.listenPort !== settings.listenPort ||
      draft.llamaSwapPath !== settings.llamaSwapPath
    );
  }, [draft, settings, routerStatus]);

  const validationErrors = useMemo(() => {
    const errs: Record<string, string> = {};
    if (!draft.modelsDir.trim()) {
      errs.modelsDir = "Primary models directory cannot be empty.";
    }
    if (!draft.backendsDir.trim()) {
      errs.backendsDir = "Backends directory cannot be empty.";
    }
    if (!draft.listenHost.trim()) {
      errs.listenHost = "Listen host cannot be empty.";
    }
    if (
      !Number.isInteger(draft.listenPort) ||
      draft.listenPort < 1 ||
      draft.listenPort > 65535
    ) {
      errs.listenPort = "Port must be between 1 and 65535.";
    }
    if (!Number.isFinite(draft.defaultTtlSecs) || draft.defaultTtlSecs < 0) {
      errs.defaultTtlSecs = "TTL must be 0 or greater.";
    }
    if (
      !Number.isInteger(draft.mcpPort) ||
      draft.mcpPort < 1 ||
      draft.mcpPort > 65535
    ) {
      errs.mcpPort = "MCP port must be between 1 and 65535.";
    } else if (draft.mcpEnabled && draft.mcpPort === draft.listenPort) {
      errs.mcpPort = "MCP port cannot match the llama-swap listen port.";
    }
    return errs;
  }, [draft]);

  const hasErrors = Object.keys(validationErrors).length > 0;

  const handleBrowseFolder = async (
    onPicked: (path: string) => void,
    title: string
  ) => {
    const selected = await openDialog({
      directory: true,
      multiple: false,
      title,
    });
    if (typeof selected === "string") {
      onPicked(selected);
    }
  };

  const handleBrowseFile = async (
    onPicked: (path: string) => void,
    title: string
  ) => {
    const selected = await openDialog({
      directory: false,
      multiple: false,
      title,
    });
    if (typeof selected === "string") {
      onPicked(selected);
    }
  };

  const handleSave = async (restartRouter = false) => {
    if (hasErrors) return;
    setSaving(true);
    try {
      await onSaveSettings(draft, restartRouter);
      setSavedToast(true);
      setTimeout(() => setSavedToast(false), 1800);
    } finally {
      setSaving(false);
    }
  };

  const handleTestToken = async () => {
    setTestingToken(true);
    setTokenCheck(null);
    try {
      const msg = await api.testHfToken(draft.hfToken);
      setTokenCheck({ ok: true, message: msg });
    } catch (err) {
      setTokenCheck({ ok: false, message: String(err) });
    } finally {
      setTestingToken(false);
    }
  };

  const addExtraDir = (dir: string) => {
    if (!dir.trim()) return;
    if (draft.extraModelDirs.includes(dir)) return;
    setDraft((d) => ({
      ...d,
      extraModelDirs: [...d.extraModelDirs, dir],
    }));
  };

  const removeExtraDir = (dir: string) => {
    setDraft((d) => ({
      ...d,
      extraModelDirs: d.extraModelDirs.filter((x) => x !== dir),
    }));
  };

  const mcpEndpointUrl = `http://127.0.0.1:${draft.mcpPort || 18080}/mcp`;

  const copyMcpSnippet = async (kind: "url" | "codex" | "json") => {
    const token = draft.mcpToken.trim();
    let text = mcpEndpointUrl;
    if (kind === "codex") {
      text = token
        ? `[mcp_servers.tonic]\nurl = "${mcpEndpointUrl}"\nhttp_headers = { Authorization = "Bearer ${token}" }`
        : `[mcp_servers.tonic]\nurl = "${mcpEndpointUrl}"`;
    } else if (kind === "json") {
      const entry = token
        ? {
            url: mcpEndpointUrl,
            headers: { Authorization: `Bearer ${token}` },
          }
        : { url: mcpEndpointUrl };
      text = JSON.stringify({ mcpServers: { tonic: entry } }, null, 2);
    }
    try {
      await navigator.clipboard.writeText(text);
      setCopiedMcp(kind);
      setTimeout(() => setCopiedMcp((prev) => (prev === kind ? null : prev)), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const generateMcpToken = () => {
    const bytes = new Uint8Array(24);
    crypto.getRandomValues(bytes);
    const token = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    setDraft((d) => ({ ...d, mcpToken: token }));
    setShowMcpToken(true);
  };

  return (
    <div className="h-full flex flex-col bg-[#0b0e14] min-h-0">
      <div className="flex-1 overflow-y-auto p-7">
        <div className="max-w-4xl mx-auto space-y-6 pb-8">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h1 className="text-2xl font-bold text-[#f3f6fb] tracking-tight">
                Settings
              </h1>
              <p className="text-xs text-[#8792a7] mt-1">
                Configure model storage paths, backend installs, llama-swap, and
                Hugging Face credentials.
              </p>
            </div>
            <button
              onClick={() => handleSave(false)}
              disabled={!isDirty || hasErrors || saving}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer shadow-[0_1px_12px_rgba(245,166,35,0.2)] disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {savedToast ? (
                <>
                  <Check className="w-3.5 h-3.5" />
                  <span>Saved</span>
                </>
              ) : (
                <>
                  <Save className="w-3.5 h-3.5" />
                  <span>{saving ? "Saving..." : "Save Settings"}</span>
                </>
              )}
            </button>
          </div>

          {/* Model Storage Directories */}
          <section className="rounded-xl bg-[#131822] border border-[#1e2636] p-5 space-y-4">
            <h2 className="text-xs font-bold uppercase tracking-wider text-[#c7d0e2]">
              Model Directories
            </h2>

            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1.5">
                Primary Download & Models Folder
              </label>
              <div className="flex gap-2">
                <input
                  value={draft.modelsDir}
                  onChange={(e) =>
                    setDraft((d) => ({ ...d, modelsDir: e.target.value }))
                  }
                  className={`flex-1 px-3 py-2 rounded-lg bg-[#0d1118] border text-xs font-mono text-[#e6ecf5] focus:outline-none ${
                    validationErrors.modelsDir
                      ? "border-rose-500/60"
                      : "border-[#232c3d] focus:border-[#f5a623]"
                  }`}
                />
                <button
                  onClick={() =>
                    handleBrowseFolder(
                      (p) => setDraft((d) => ({ ...d, modelsDir: p })),
                      "Choose Primary Models Folder"
                    )
                  }
                  className="px-3 py-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#e6ecf5] cursor-pointer"
                >
                  Browse
                </button>
                <button
                  onClick={() => onOpenFolder(draft.modelsDir)}
                  className="p-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-[#9aa4b8] cursor-pointer"
                  title="Open in Explorer"
                >
                  <FolderOpen className="w-4 h-4" />
                </button>
              </div>
              {validationErrors.modelsDir && (
                <p className="text-[11px] text-rose-400 mt-1">
                  {validationErrors.modelsDir}
                </p>
              )}
            </div>

            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label className="text-xs text-[#9aa4b8]">
                  Additional Scan Directories (reuse existing model folders)
                </label>
                <button
                  onClick={() =>
                    handleBrowseFolder(
                      addExtraDir,
                      "Add Existing Model Directory"
                    )
                  }
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-[11px] text-[#f5b038] cursor-pointer"
                >
                  <FolderPlus className="w-3.5 h-3.5" />
                  <span>Add Folder</span>
                </button>
              </div>

              {draft.extraModelDirs.length === 0 ? (
                <p className="text-xs text-[#687389]">
                  No extra scan folders added yet.
                </p>
              ) : (
                <div className="space-y-1.5">
                  {draft.extraModelDirs.map((dir) => (
                    <div
                      key={dir}
                      className="flex items-center justify-between px-3 py-2 rounded-lg bg-[#0d1118] border border-[#1d2534]"
                    >
                      <span className="text-xs font-mono text-[#b8c2d4] truncate">
                        {dir}
                      </span>
                      <button
                        onClick={() => removeExtraDir(dir)}
                        className="text-[#788399] hover:text-rose-400 cursor-pointer ml-2"
                        title="Remove scan folder"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {detectedDirs.some(
                (d) =>
                  d.exists &&
                  !d.alreadyAdded &&
                  !draft.extraModelDirs.includes(d.path)
              ) && (
                <div className="mt-3 pt-3 border-t border-[#1c2433]">
                  <div className="text-[11px] text-[#788399] mb-2">
                    Detected model folders on this PC (click to scan without
                    copying files):
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {detectedDirs
                      .filter(
                        (d) =>
                          d.exists &&
                          !d.alreadyAdded &&
                          !draft.extraModelDirs.includes(d.path)
                      )
                      .map((d) => (
                        <button
                          key={d.path}
                          onClick={() => addExtraDir(d.path)}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-[11px] text-[#cfd8e8] cursor-pointer"
                          title={d.path}
                        >
                          <Plus className="w-3 h-3 text-[#f5b038]" />
                          <span>{d.label}</span>
                        </button>
                      ))}
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Backends & llama-swap */}
          <section className="rounded-xl bg-[#131822] border border-[#1e2636] p-5 space-y-4">
            <h2 className="text-xs font-bold uppercase tracking-wider text-[#c7d0e2]">
              Backends & llama-swap Router
            </h2>

            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1.5">
                Backends Install Directory
              </label>
              <div className="flex gap-2">
                <input
                  value={draft.backendsDir}
                  onChange={(e) =>
                    setDraft((d) => ({ ...d, backendsDir: e.target.value }))
                  }
                  className={`flex-1 px-3 py-2 rounded-lg bg-[#0d1118] border text-xs font-mono text-[#e6ecf5] focus:outline-none ${
                    validationErrors.backendsDir
                      ? "border-rose-500/60"
                      : "border-[#232c3d] focus:border-[#f5a623]"
                  }`}
                />
                <button
                  onClick={() =>
                    handleBrowseFolder(
                      (p) => setDraft((d) => ({ ...d, backendsDir: p })),
                      "Choose Backends Folder"
                    )
                  }
                  className="px-3 py-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#e6ecf5] cursor-pointer"
                >
                  Browse
                </button>
                <button
                  onClick={() => onOpenFolder(draft.backendsDir)}
                  className="p-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-[#9aa4b8] cursor-pointer"
                  title="Open in Explorer"
                >
                  <FolderOpen className="w-4 h-4" />
                </button>
              </div>
              {validationErrors.backendsDir && (
                <p className="text-[11px] text-rose-400 mt-1">
                  {validationErrors.backendsDir}
                </p>
              )}
            </div>

            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1.5">
                llama-swap Binary Path{" "}
                <span className="text-[#657086]">
                  (leave blank to auto-detect)
                </span>
              </label>
              <div className="flex gap-2">
                <input
                  value={draft.llamaSwapPath}
                  onChange={(e) =>
                    setDraft((d) => ({ ...d, llamaSwapPath: e.target.value }))
                  }
                  placeholder={
                    routerStatus?.binaryPath ?? "Auto-detected from PATH / WinGet"
                  }
                  className="flex-1 px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                />
                <button
                  onClick={() =>
                    handleBrowseFile(
                      (p) => setDraft((d) => ({ ...d, llamaSwapPath: p })),
                      "Locate llama-swap.exe"
                    )
                  }
                  className="px-3 py-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#e6ecf5] cursor-pointer"
                >
                  Browse
                </button>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-4">
              <div>
                <label className="block text-xs text-[#9aa4b8] mb-1.5">
                  Listen Host
                </label>
                <input
                  value={draft.listenHost}
                  onChange={(e) =>
                    setDraft((d) => ({ ...d, listenHost: e.target.value }))
                  }
                  className={`w-full px-3 py-2 rounded-lg bg-[#0d1118] border text-xs font-mono text-[#e6ecf5] focus:outline-none ${
                    validationErrors.listenHost
                      ? "border-rose-500/60"
                      : "border-[#232c3d] focus:border-[#f5a623]"
                  }`}
                />
                {validationErrors.listenHost && (
                  <p className="text-[11px] text-rose-400 mt-1">
                    {validationErrors.listenHost}
                  </p>
                )}
              </div>
              <div>
                <label className="block text-xs text-[#9aa4b8] mb-1.5">
                  Listen Port
                </label>
                <input
                  type="number"
                  min={1}
                  max={65535}
                  value={draft.listenPort}
                  onChange={(e) =>
                    setDraft((d) => ({
                      ...d,
                      listenPort: Number(e.target.value),
                    }))
                  }
                  className={`w-full px-3 py-2 rounded-lg bg-[#0d1118] border text-xs font-mono text-[#e6ecf5] focus:outline-none ${
                    validationErrors.listenPort
                      ? "border-rose-500/60"
                      : "border-[#232c3d] focus:border-[#f5a623]"
                  }`}
                />
                {validationErrors.listenPort && (
                  <p className="text-[11px] text-rose-400 mt-1">
                    {validationErrors.listenPort}
                  </p>
                )}
              </div>
              <div>
                <label className="block text-xs text-[#9aa4b8] mb-1.5">
                  Default Idle Unload TTL (sec)
                </label>
                <input
                  type="number"
                  min={0}
                  value={draft.defaultTtlSecs}
                  onChange={(e) =>
                    setDraft((d) => ({
                      ...d,
                      defaultTtlSecs: Number(e.target.value),
                    }))
                  }
                  className={`w-full px-3 py-2 rounded-lg bg-[#0d1118] border text-xs font-mono text-[#e6ecf5] focus:outline-none ${
                    validationErrors.defaultTtlSecs
                      ? "border-rose-500/60"
                      : "border-[#232c3d] focus:border-[#f5a623]"
                  }`}
                />
                {validationErrors.defaultTtlSecs && (
                  <p className="text-[11px] text-rose-400 mt-1">
                    {validationErrors.defaultTtlSecs}
                  </p>
                )}
              </div>
            </div>

            <div className="pt-2 border-t border-[#1c2433] space-y-2">
              <div className="flex items-center justify-between gap-2">
                <label className="text-xs font-medium text-[#c7d0e2]">
                  Model Concurrency (Single Endpoint Routing)
                </label>
                <span className="text-[11px] text-[#6e798f]">
                  Hot-reloads via llama-swap groups
                </span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                {(
                  [
                    {
                      id: "single",
                      title: "Single Model",
                      desc: "Swap one model at a time. Safest for limited VRAM.",
                    },
                    {
                      id: "byTask",
                      title: "1 per Task",
                      desc: "Run Chat + Embed + Audio + Image side-by-side.",
                    },
                    {
                      id: "concurrent",
                      title: "Multi-Model",
                      desc: "Keep all requested models loaded until TTL or manual unload.",
                    },
                  ] as { id: ConcurrencyMode; title: string; desc: string }[]
                ).map((opt) => {
                  const active = draft.concurrencyMode === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() =>
                        setDraft((d) => ({ ...d, concurrencyMode: opt.id }))
                      }
                      className={`text-left p-3 rounded-lg border transition-colors cursor-pointer ${
                        active
                          ? "bg-[#261e12] border-[#f5a623]/50 text-[#f3f6fb]"
                          : "bg-[#0d1118] border-[#232c3d] text-[#9aa4b8] hover:border-[#34425c]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`text-xs font-semibold ${
                            active ? "text-[#f5b038]" : "text-[#e6ecf5]"
                          }`}
                        >
                          {opt.title}
                        </span>
                        <span
                          className={`w-2 h-2 rounded-full ${
                            active ? "bg-[#f5a623]" : "bg-[#263042]"
                          }`}
                        />
                      </div>
                      <p className="text-[11px] text-[#7c879c] mt-1 leading-snug">
                        {opt.desc}
                      </p>
                    </button>
                  );
                })}
              </div>
              <p className="text-[11px] text-[#687389]">
                You can override individual models to <strong className="text-[#9aa4b8]">Co-exist (Pinned)</strong> or <strong className="text-[#9aa4b8]">Exclusive</strong> in Models → Configuration.
              </p>
            </div>

            <div className="pt-2 border-t border-[#1c2433] space-y-4">
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold text-[#e6ecf5]">
                    Router lifecycle
                  </h3>
                  <span className="text-[11px] text-[#687389]">
                    When Tonic closes
                  </span>
                </div>
                <div className="grid gap-2 sm:grid-cols-2">
                  {(
                    [
                      {
                        sessionOnly: false,
                        title: "Keep running",
                        desc: "Leave llama-swap running in the background after Tonic closes.",
                      },
                      {
                        sessionOnly: true,
                        title: "Stop on exit",
                        desc: "Stop the llama-swap process launched in this session when Tonic closes.",
                      },
                    ] as const
                  ).map((opt) => {
                    const active = draft.sessionOnly === opt.sessionOnly;
                    return (
                      <button
                        key={opt.title}
                        type="button"
                        aria-pressed={active}
                        onClick={() =>
                          setDraft((d) => ({
                            ...d,
                            sessionOnly: opt.sessionOnly,
                          }))
                        }
                        className={`text-left p-3 rounded-lg border transition-colors cursor-pointer ${
                          active
                            ? "bg-[#261e12] border-[#f5a623]/50 text-[#f3f6fb]"
                            : "bg-[#0d1118] border-[#232c3d] text-[#9aa4b8] hover:border-[#34425c]"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className={`text-xs font-semibold ${
                              active ? "text-[#f5b038]" : "text-[#e6ecf5]"
                            }`}
                          >
                            {opt.title}
                          </span>
                          <span
                            className={`w-2 h-2 rounded-full ${
                              active ? "bg-[#f5a623]" : "bg-[#263042]"
                            }`}
                          />
                        </div>
                        <p className="text-[11px] text-[#7c879c] mt-1 leading-snug">
                          {opt.desc}
                        </p>
                      </button>
                    );
                  })}
                </div>
                {draft.sessionOnly && (
                  <p className="text-[11px] text-[#687389]">
                    A router already running before Tonic opened is left alone on exit. Manage external routers in{" "}
                    <strong className="text-[#9aa4b8]">Monitor → Processes</strong>.
                  </p>
                )}
              </div>

              <div className="space-y-2.5 pt-1">
                <div className="text-[11px] text-[#687389]">Auto-start</div>

                <button
                  type="button"
                  role="switch"
                  aria-checked={draft.autoStartRouter}
                  onClick={() =>
                    setDraft((d) => ({
                      ...d,
                      autoStartRouter: !d.autoStartRouter,
                    }))
                  }
                  className="w-full flex items-start gap-3 text-left cursor-pointer group"
                >
                  <span
                    className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center shrink-0 mt-0.5 ${
                      draft.autoStartRouter ? "bg-[#f5a623]" : "bg-[#242d3e]"
                    }`}
                  >
                    <span
                      className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                        draft.autoStartRouter ? "translate-x-4" : "translate-x-0"
                      }`}
                    />
                  </span>
                  <span className="space-y-0.5">
                    <span className="block text-xs text-[#c7d0e2] group-hover:text-[#f3f6fb] transition-colors">
                      Start llama-swap when Tonic opens
                    </span>
                    <span className="block text-[11px] text-[#687389]">
                      Launches the router on app startup if it isn&apos;t already running.
                    </span>
                  </span>
                </button>

                <button
                  type="button"
                  role="switch"
                  aria-checked={draft.startRouterOnWindowsStartup}
                  onClick={() =>
                    setDraft((d) => ({
                      ...d,
                      startRouterOnWindowsStartup:
                        !d.startRouterOnWindowsStartup,
                    }))
                  }
                  className="w-full flex items-start gap-3 text-left cursor-pointer group"
                >
                  <span
                    className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center shrink-0 mt-0.5 ${
                      draft.startRouterOnWindowsStartup
                        ? "bg-[#f5a623]"
                        : "bg-[#242d3e]"
                    }`}
                  >
                    <span
                      className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                        draft.startRouterOnWindowsStartup
                          ? "translate-x-4"
                          : "translate-x-0"
                      }`}
                    />
                  </span>
                  <span className="space-y-0.5">
                    <span className="block text-xs text-[#c7d0e2] group-hover:text-[#f3f6fb] transition-colors">
                      Start llama-swap at Windows sign-in
                    </span>
                    <span className="block text-[11px] text-[#687389]">
                      Starts llama-swap in the background when you log in, without opening Tonic.
                    </span>
                  </span>
                </button>
              </div>
            </div>
          </section>

          {/* Hugging Face Token */}
          <section className="rounded-xl bg-[#131822] border border-[#1e2636] p-5 space-y-3">
            <h2 className="text-xs font-bold uppercase tracking-wider text-[#c7d0e2]">
              Hugging Face Hub
            </h2>
            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1.5">
                Access Token (optional — required for gated models like Llama or
                Gemma)
              </label>
              <div className="flex gap-2">
                <input
                  type={showToken ? "text" : "password"}
                  value={draft.hfToken}
                  onChange={(e) => {
                    setDraft((d) => ({ ...d, hfToken: e.target.value }));
                    setTokenCheck(null);
                  }}
                  placeholder="hf_..."
                  className="flex-1 px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                />
                <button
                  type="button"
                  onClick={() => setShowToken((v) => !v)}
                  className="p-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-[#9aa4b8] cursor-pointer"
                  title={showToken ? "Hide token" : "Show token"}
                >
                  {showToken ? (
                    <EyeOff className="w-4 h-4" />
                  ) : (
                    <Eye className="w-4 h-4" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={handleTestToken}
                  disabled={testingToken || !draft.hfToken.trim()}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#e6ecf5] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  {testingToken ? (
                    <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#f5b038]" />
                  ) : (
                    <ShieldCheck className="w-3.5 h-3.5 text-[#f5b038]" />
                  )}
                  <span>Test Token</span>
                </button>
              </div>
              {tokenCheck && (
                <div
                  className={`mt-2 flex items-center gap-1.5 text-xs ${
                    tokenCheck.ok ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {tokenCheck.ok ? (
                    <CheckCircle2 className="w-3.5 h-3.5" />
                  ) : (
                    <AlertTriangle className="w-3.5 h-3.5" />
                  )}
                  <span>{tokenCheck.message}</span>
                </div>
              )}
            </div>
          </section>

          {/* Updates & About */}
          <section className="rounded-xl bg-[#131822] border border-[#1e2636] p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-bold uppercase tracking-wider text-[#c7d0e2]">
                Updates &amp; About
              </h2>
              <button
                type="button"
                onClick={() =>
                  openUrl(
                    appUpdate?.releasesUrl ??
                      "https://github.com/Zinkenite/tonic/releases"
                  ).catch(() => {})
                }
                className="inline-flex items-center gap-1 text-[11px] text-[#8e98ad] hover:text-[#f5b038] transition-colors cursor-pointer"
              >
                <span>GitHub Releases</span>
                <ExternalLink className="w-3 h-3" />
              </button>
            </div>

            <div className="rounded-lg bg-[#0d1118] border border-[#1d2534] p-3.5 flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-1 min-w-0">
                <div className="flex items-center flex-wrap gap-2">
                  <span className="text-xs font-semibold text-[#f3f6fb]">
                    Tonic
                  </span>
                  <span className="px-2 py-0.5 rounded-md bg-[#18202e] border border-[#253044] font-mono text-[11px] text-[#cfd8e8]">
                    v{appUpdate?.currentVersion ?? "0.1.0"}
                  </span>
                  {appUpdate?.isDevBuild && (
                    <span className="px-1.5 py-0.5 rounded bg-sky-500/12 border border-sky-500/25 text-[10px] font-medium text-sky-300">
                      Dev build
                    </span>
                  )}
                  {appUpdate?.phase === "up_to_date" && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/12 border border-emerald-500/25 text-[11px] font-medium text-emerald-300">
                      <CheckCircle2 className="w-3 h-3" />
                      <span>Up to date</span>
                    </span>
                  )}
                  {appUpdate?.phase === "available" && appUpdate.info && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#261e12] border border-[#f5a623]/30 text-[11px] font-medium text-[#f5b038]">
                      <ArrowUpCircle className="w-3 h-3" />
                      <span className="font-mono">
                        v{appUpdate.info.version} available
                      </span>
                    </span>
                  )}
                  {(appUpdate?.phase === "downloading" ||
                    appUpdate?.phase === "verifying") && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#261e12] border border-[#f5a623]/30 text-[11px] font-medium text-[#f5b038]">
                      <RefreshCw className="w-3 h-3 animate-spin" />
                      <span>
                        {appUpdate.phase === "verifying"
                          ? "Verifying..."
                          : appUpdate.totalBytes > 0
                            ? `Downloading ${Math.min(
                                100,
                                Math.round(
                                  (appUpdate.downloadedBytes /
                                    appUpdate.totalBytes) *
                                    100
                                )
                              )}%`
                            : "Downloading..."}
                      </span>
                    </span>
                  )}
                  {appUpdate?.phase === "ready" && appUpdate.info && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/12 border border-emerald-500/30 text-[11px] font-medium text-emerald-300">
                      <RotateCw className="w-3 h-3" />
                      <span className="font-mono">
                        v{appUpdate.info.version} ready
                      </span>
                    </span>
                  )}
                  {appUpdate?.phase === "error" && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-rose-500/12 border border-rose-500/30 text-[11px] font-medium text-rose-300">
                      <AlertTriangle className="w-3 h-3" />
                      <span>Update check failed</span>
                    </span>
                  )}
                </div>
                <p className="text-[11px] text-[#7c879c]">
                  {appUpdate?.phase === "error" && appUpdate.error
                    ? appUpdate.error
                    : appUpdate?.lastCheckedAt
                      ? `Last checked ${new Date(
                          appUpdate.lastCheckedAt
                        ).toLocaleString()}`
                      : "Pulls signed Windows installers directly from GitHub Releases."}
                </p>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                {appUpdate &&
                  (appUpdate.phase === "available" ||
                    appUpdate.phase === "downloading" ||
                    appUpdate.phase === "verifying" ||
                    appUpdate.phase === "ready") && (
                    <button
                      type="button"
                      onClick={onOpenUpdateDialog}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer"
                    >
                      {appUpdate.phase === "ready" ? (
                        <>
                          <RotateCw className="w-3.5 h-3.5" />
                          <span>Install &amp; Restart</span>
                        </>
                      ) : appUpdate.phase === "downloading" ||
                        appUpdate.phase === "verifying" ? (
                        <span>View Progress</span>
                      ) : (
                        <>
                          <ArrowUpCircle className="w-3.5 h-3.5" />
                          <span>View Update</span>
                        </>
                      )}
                    </button>
                  )}

                <button
                  type="button"
                  onClick={onCheckForUpdates}
                  disabled={
                    appUpdate?.phase === "checking" ||
                    appUpdate?.phase === "downloading" ||
                    appUpdate?.phase === "verifying" ||
                    appUpdate?.phase === "installing"
                  }
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#e6ecf5] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  <RefreshCw
                    className={`w-3.5 h-3.5 text-[#f5b038] ${
                      appUpdate?.phase === "checking" ? "animate-spin" : ""
                    }`}
                  />
                  <span>
                    {appUpdate?.phase === "checking"
                      ? "Checking..."
                      : "Check for Updates"}
                  </span>
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <button
                type="button"
                onClick={() =>
                  setDraft((d) => ({
                    ...d,
                    autoCheckUpdates: !d.autoCheckUpdates,
                  }))
                }
                className="flex items-center gap-3 text-xs text-[#b8c2d4] cursor-pointer"
              >
                <span
                  className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center shrink-0 ${
                    draft.autoCheckUpdates ? "bg-[#f5a623]" : "bg-[#242d3e]"
                  }`}
                >
                  <span
                    className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                      draft.autoCheckUpdates
                        ? "translate-x-4"
                        : "translate-x-0"
                    }`}
                  />
                </span>
                <span>Automatically check for updates on launch</span>
              </button>

              {settings.skippedUpdateVersion && (
                <div className="flex items-center gap-2 text-[11px] text-[#7c879c]">
                  <span>
                    Skipped{" "}
                    <span className="font-mono text-[#aeb8cb]">
                      v{settings.skippedUpdateVersion}
                    </span>
                  </span>
                  <button
                    type="button"
                    onClick={onClearSkippedUpdate}
                    className="text-[#f5b038] hover:underline cursor-pointer"
                  >
                    Reset
                  </button>
                </div>
              )}
            </div>
          </section>

          {/* MCP Server for External AI Editors */}
          <section className="rounded-xl bg-[#131822] border border-[#1e2636] p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Plug className="w-4 h-4 text-[#f5b038]" />
                <h2 className="text-xs font-bold uppercase tracking-wider text-[#c7d0e2]">
                  MCP Server (AI Editors)
                </h2>
                {mcpStatus?.running ? (
                  <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-emerald-500/12 border border-emerald-500/30 text-[11px] font-medium text-emerald-300">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                    <span>Listening</span>
                  </span>
                ) : mcpStatus?.error ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-rose-500/12 border border-rose-500/30 text-[11px] font-medium text-rose-300">
                    <AlertTriangle className="w-3 h-3" />
                    <span>Error</span>
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-[#1a2230] border border-[#2a3448] text-[11px] font-medium text-[#8792a7]">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#687389]" />
                    <span>Off</span>
                  </span>
                )}
              </div>
              <span className="text-[11px] font-mono text-[#7c879c]">
                {mcpEndpointUrl}
              </span>
            </div>

            <p className="text-xs text-[#8792a7]">
              Expose Tonic&apos;s models, hardware telemetry, router logs, config
              tuning, and model/backend installs to external AI editors (Codex,
              Cursor, Claude Code, VS Code) over localhost Streamable HTTP. Runs
              only while Tonic is open—no background process.
            </p>

            {mcpStatus?.error && (
              <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-300">
                {mcpStatus.error}
              </div>
            )}

            <button
              type="button"
              onClick={() =>
                setDraft((d) => ({ ...d, mcpEnabled: !d.mcpEnabled }))
              }
              className="flex items-center gap-3 text-xs text-[#b8c2d4] cursor-pointer"
            >
              <span
                className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center shrink-0 ${
                  draft.mcpEnabled ? "bg-[#f5a623]" : "bg-[#242d3e]"
                }`}
              >
                <span
                  className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                    draft.mcpEnabled ? "translate-x-4" : "translate-x-0"
                  }`}
                />
              </span>
              <span>Enable local MCP server while Tonic is open</span>
            </button>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <label className="block text-xs text-[#9aa4b8] mb-1.5">
                  Loopback Port (127.0.0.1)
                </label>
                <input
                  type="number"
                  min={1}
                  max={65535}
                  value={draft.mcpPort}
                  onChange={(e) =>
                    setDraft((d) => ({
                      ...d,
                      mcpPort: Number.parseInt(e.target.value, 10) || 0,
                    }))
                  }
                  className={`w-full px-3 py-2 rounded-lg bg-[#0d1118] border text-xs font-mono text-[#e6ecf5] focus:outline-none ${
                    validationErrors.mcpPort
                      ? "border-rose-500/60"
                      : "border-[#232c3d] focus:border-[#f5a623]"
                  }`}
                />
                {validationErrors.mcpPort && (
                  <p className="text-[11px] text-rose-400 mt-1">
                    {validationErrors.mcpPort}
                  </p>
                )}
              </div>

              <div className="md:col-span-2">
                <label className="block text-xs text-[#9aa4b8] mb-1.5">
                  Optional Bearer Token (leave blank for loopback-only access)
                </label>
                <div className="flex gap-2">
                  <div className="relative flex-1">
                    <input
                      type={showMcpToken ? "text" : "password"}
                      value={draft.mcpToken}
                      placeholder="Optional Authorization: Bearer token"
                      onChange={(e) =>
                        setDraft((d) => ({ ...d, mcpToken: e.target.value }))
                      }
                      className="w-full px-3 py-2 pr-9 rounded-lg bg-[#0d1118] border border-[#232c3d] focus:border-[#f5a623] text-xs font-mono text-[#e6ecf5] focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => setShowMcpToken((v) => !v)}
                      className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#687389] hover:text-[#cfd8e8] cursor-pointer"
                      title={showMcpToken ? "Hide token" : "Show token"}
                    >
                      {showMcpToken ? (
                        <EyeOff className="w-3.5 h-3.5" />
                      ) : (
                        <Eye className="w-3.5 h-3.5" />
                      )}
                    </button>
                  </div>
                  <button
                    type="button"
                    onClick={generateMcpToken}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#e6ecf5] cursor-pointer shrink-0"
                    title="Generate random Bearer token"
                  >
                    <KeyRound className="w-3.5 h-3.5 text-[#f5b038]" />
                    <span>Generate</span>
                  </button>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                onClick={() => copyMcpSnippet("url")}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#cfd8e8] cursor-pointer"
              >
                {copiedMcp === "url" ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5 text-[#9aa4b8]" />
                )}
                <span>{copiedMcp === "url" ? "Copied URL" : "Copy URL"}</span>
              </button>
              <button
                type="button"
                onClick={() => copyMcpSnippet("codex")}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#cfd8e8] cursor-pointer"
              >
                {copiedMcp === "codex" ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5 text-[#f5b038]" />
                )}
                <span>
                  {copiedMcp === "codex"
                    ? "Copied Codex TOML"
                    : "Copy Codex Config"}
                </span>
              </button>
              <button
                type="button"
                onClick={() => copyMcpSnippet("json")}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#cfd8e8] cursor-pointer"
              >
                {copiedMcp === "json" ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5 text-[#9aa4b8]" />
                )}
                <span>
                  {copiedMcp === "json"
                    ? "Copied JSON Config"
                    : "Copy JSON Config"}
                </span>
              </button>
            </div>
          </section>

          {/* Compact link to Active Config YAML in Monitor */}
          <section className="rounded-xl bg-[#111620] border border-[#1e2636] px-5 py-3.5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 min-w-0">
              <FileCode2 className="w-4 h-4 text-[#f5b038] shrink-0" />
              <div className="min-w-0">
                <div className="text-xs font-medium text-[#e6ecf5]">
                  Generated llama-swap configuration
                </div>
                {routerStatus?.configPath && (
                  <div className="text-[11px] font-mono text-[#6c778c] truncate">
                    {routerStatus.configPath}
                  </div>
                )}
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {routerStatus?.configPath && (
                <button
                  onClick={() => onOpenFolder(routerStatus.configPath)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#cfd8e8] cursor-pointer"
                >
                  <FolderOpen className="w-3.5 h-3.5" />
                  <span>Open Folder</span>
                </button>
              )}
              <button
                onClick={onGoToMonitor}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#f5b038] cursor-pointer"
              >
                <span>View in Monitor</span>
              </button>
            </div>
          </section>
        </div>
      </div>

      {/* Sticky Unsaved Changes Bar */}
      {isDirty && (
        <div className="shrink-0 border-t border-[#f5a623]/30 bg-[#17140e] px-7 py-3">
          <div className="max-w-4xl mx-auto flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs">
              <AlertTriangle className="w-4 h-4 text-[#f5b038] shrink-0" />
              <span className="text-[#f3f6fb] font-medium">
                You have unsaved changes.
              </span>
              {routerNeedsRestart && (
                <span className="text-amber-300/90">
                  Router restart required to apply host/port changes.
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={saving}
                onClick={() => setDraft(settings)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#cfd8e8] cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Discard</span>
              </button>
              {routerNeedsRestart ? (
                <button
                  type="button"
                  disabled={hasErrors || saving}
                  onClick={() => handleSave(true)}
                  className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer disabled:opacity-40"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>{saving ? "Restarting..." : "Save & Restart Router"}</span>
                </button>
              ) : (
                <button
                  type="button"
                  disabled={hasErrors || saving}
                  onClick={() => handleSave(false)}
                  className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer disabled:opacity-40"
                >
                  <Save className="w-3.5 h-3.5" />
                  <span>{saving ? "Saving..." : "Save Settings"}</span>
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
