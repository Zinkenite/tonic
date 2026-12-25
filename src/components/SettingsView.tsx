import React, { useEffect, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import {
  Check,
  Eye,
  EyeOff,
  FolderOpen,
  FolderPlus,
  Plus,
  Save,
  Trash2,
} from "lucide-react";
import { api } from "../api";
import type { AppSettings, DetectedModelDir, RouterStatus } from "../types";

interface SettingsViewProps {
  settings: AppSettings;
  routerStatus: RouterStatus | null;
  onSaveSettings: (next: AppSettings) => Promise<void>;
  onOpenFolder: (path: string) => void;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  settings,
  routerStatus,
  onSaveSettings,
  onOpenFolder,
}) => {
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [detectedDirs, setDetectedDirs] = useState<DetectedModelDir[]>([]);
  const [yamlPreview, setYamlPreview] = useState("");
  const [showToken, setShowToken] = useState(false);
  const [savedToast, setSavedToast] = useState(false);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  useEffect(() => {
    api.detectExistingModelDirs().then(setDetectedDirs).catch(() => {});
    api.getGeneratedConfigYaml().then(setYamlPreview).catch(() => {});
  }, [settings]);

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

  const handleSave = async () => {
    await onSaveSettings(draft);
    setSavedToast(true);
    setTimeout(() => setSavedToast(false), 1800);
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

  return (
    <div className="h-full overflow-y-auto p-7 bg-[#0b0e14]">
      <div className="max-w-4xl mx-auto space-y-6 pb-10">
        <div className="flex items-center justify-between">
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
            onClick={handleSave}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer shadow-[0_1px_12px_rgba(245,166,35,0.2)]"
          >
            {savedToast ? (
              <>
                <Check className="w-3.5 h-3.5" />
                <span>Saved</span>
              </>
            ) : (
              <>
                <Save className="w-3.5 h-3.5" />
                <span>Save Settings</span>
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
                className="flex-1 px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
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
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {detectedDirs.some((d) => d.exists && !d.alreadyAdded) && (
              <div className="mt-3 pt-3 border-t border-[#1c2433]">
                <div className="text-[11px] text-[#788399] mb-2">
                  Detected folders on this PC (click to scan without copying
                  files):
                </div>
                <div className="flex flex-wrap gap-2">
                  {detectedDirs
                    .filter((d) => d.exists && !d.alreadyAdded)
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
                className="flex-1 px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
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
            </div>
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
                className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5]"
              />
            </div>
            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1.5">
                Listen Port
              </label>
              <input
                type="number"
                value={draft.listenPort}
                onChange={(e) =>
                  setDraft((d) => ({
                    ...d,
                    listenPort: Number(e.target.value) || 8080,
                  }))
                }
                className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5]"
              />
            </div>
            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1.5">
                Default Idle Unload TTL (sec)
              </label>
              <input
                type="number"
                value={draft.defaultTtlSecs}
                onChange={(e) =>
                  setDraft((d) => ({
                    ...d,
                    defaultTtlSecs: Number(e.target.value) || 300,
                  }))
                }
                className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5]"
              />
            </div>
          </div>

          <button
            type="button"
            onClick={() =>
              setDraft((d) => ({ ...d, autoStartRouter: !d.autoStartRouter }))
            }
            className="flex items-center gap-3 text-xs text-[#b8c2d4] cursor-pointer pt-1"
          >
            <span
              className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center ${
                draft.autoStartRouter ? "bg-[#f5a623]" : "bg-[#242d3e]"
              }`}
            >
              <span
                className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                  draft.autoStartRouter ? "translate-x-4" : "translate-x-0"
                }`}
              />
            </span>
            <span>Automatically start llama-swap when Tonic launches</span>
          </button>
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
                onChange={(e) =>
                  setDraft((d) => ({ ...d, hfToken: e.target.value }))
                }
                placeholder="hf_..."
                className="flex-1 px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5]"
              />
              <button
                onClick={() => setShowToken((v) => !v)}
                className="p-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-[#9aa4b8] cursor-pointer"
              >
                {showToken ? (
                  <EyeOff className="w-4 h-4" />
                ) : (
                  <Eye className="w-4 h-4" />
                )}
              </button>
            </div>
          </div>
        </section>

        {/* Generated YAML Preview */}
        <section className="rounded-xl bg-[#131822] border border-[#1e2636] p-5 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-xs font-bold uppercase tracking-wider text-[#c7d0e2]">
                Generated llama-swap Config
              </h2>
              {routerStatus?.configPath && (
                <p className="text-[11px] font-mono text-[#6c778c] mt-0.5">
                  {routerStatus.configPath}
                </p>
              )}
            </div>
            {routerStatus?.configPath && (
              <button
                onClick={() => onOpenFolder(routerStatus.configPath)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#cfd8e8] cursor-pointer"
              >
                <FolderOpen className="w-3.5 h-3.5" />
                <span>Open Folder</span>
              </button>
            )}
          </div>
          <pre className="p-3.5 rounded-lg bg-[#0d1118] border border-[#1d2534] text-[11px] font-mono text-[#b8c2d4] overflow-x-auto max-h-64">
            {yamlPreview || "# No models configured yet."}
          </pre>
        </section>
      </div>
    </div>
  );
};
