import React, { useEffect, useMemo, useRef, useState } from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  Box,
  Download,
  ExternalLink,
  FolderOpen,
  Globe,
  Heart,
  Image as ImageIcon,
  Layers,
  MessageSquare,
  Mic,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Star,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../api";
import { Select } from "./Select";
import {
  formatBytes,
  formatCount,
  type BackendsPayload,
  type DownloadProgressEvent,
  type HfModelDetail,
  type HfModelSummary,
  type LocalModel,
  type ModelOverride,
  type RouterStatus,
  type SystemSnapshot,
} from "../types";

interface ModelsViewProps {
  localModels: LocalModel[];
  backends: BackendsPayload | null;
  routerStatus: RouterStatus | null;
  system: SystemSnapshot | null;
  downloads: Record<string, DownloadProgressEvent>;
  searchFocusTick: number;
  onRefreshModels: () => void;
  onSaveOverride: (ov: ModelOverride) => Promise<void>;
  onDeleteModel: (modelId: string, filePath: string) => Promise<void>;
  onLoadModel: (modelId: string) => Promise<void>;
  onUnloadModel: (modelId: string) => Promise<void>;
  onDownloadHfFile: (
    repoId: string,
    filename: string,
    expectedSize: number
  ) => Promise<void>;
  onCancelDownload: (id: string) => void;
  onOpenFolder: (path: string) => void;
  onGoToBackends: () => void;
}

type ScopeFilter = "all" | "downloaded" | "running" | "favorites";
type TaskFilter = "all" | "chat" | "audio" | "image" | "embed" | "vision";
type HfFormatFilter = "gguf" | "whisper" | "onnx" | "all";
type DetailTab = "config" | "details" | "yaml";

export const ModelsView: React.FC<ModelsViewProps> = ({
  localModels,
  backends,
  routerStatus,
  system,
  downloads,
  searchFocusTick,
  onRefreshModels,
  onSaveOverride,
  onDeleteModel,
  onLoadModel,
  onUnloadModel,
  onDownloadHfFile,
  onCancelDownload,
  onOpenFolder,
  onGoToBackends,
}) => {
  const searchInputRef = useRef<HTMLInputElement>(null);

  const [scope, setScope] = useState<ScopeFilter>("all");
  const [taskFilter, setTaskFilter] = useState<TaskFilter>("all");
  const [backendFilter, setBackendFilter] = useState<string>("all");
  const [showHuggingFace, setShowHuggingFace] = useState(true);
  const [hfFormat, setHfFormat] = useState<HfFormatFilter>("gguf");
  const [query, setQuery] = useState("");
  const [sortBy, setSortBy] = useState<"name" | "size" | "downloads">("name");

  const [hfResults, setHfResults] = useState<HfModelSummary[]>([]);
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);

  const [selectedLocalId, setSelectedLocalId] = useState<string | null>(null);
  const [selectedHfRepoId, setSelectedHfRepoId] = useState<string | null>(null);
  const [hfDetail, setHfDetail] = useState<HfModelDetail | null>(null);
  const [hfDetailLoading, setHfDetailLoading] = useState(false);

  const [detailTab, setDetailTab] = useState<DetailTab>("config");
  const [yamlPreview, setYamlPreview] = useState<string>("");
  const [actionBusy, setActionBusy] = useState(false);

  // Form state for selected local model
  const [formBackend, setFormBackend] = useState("llama.cpp");
  const [formVariant, setFormVariant] = useState("");
  const [formCtx, setFormCtx] = useState("");
  const [formGpuLayers, setFormGpuLayers] = useState("99");
  const [formTtl, setFormTtl] = useState("");
  const [formExtraArgs, setFormExtraArgs] = useState("");
  const [formCustomCmd, setFormCustomCmd] = useState("");

  useEffect(() => {
    if (searchFocusTick > 0) {
      searchInputRef.current?.focus();
    }
  }, [searchFocusTick]);

  // Auto-select first local model if nothing selected
  useEffect(() => {
    if (!selectedLocalId && !selectedHfRepoId && localModels.length > 0) {
      setSelectedLocalId(localModels[0].id);
    }
  }, [localModels, selectedLocalId, selectedHfRepoId]);

  const runningSet = useMemo(
    () => new Set(routerStatus?.runningModels ?? []),
    [routerStatus]
  );

  // Sync form when selected local model changes
  const selectedLocal = useMemo(
    () => localModels.find((m) => m.id === selectedLocalId) ?? null,
    [localModels, selectedLocalId]
  );

  useEffect(() => {
    if (!selectedLocal) return;
    setFormBackend(selectedLocal.backendId);
    setFormVariant(selectedLocal.variantId ?? "");
    setFormCtx(selectedLocal.ctxSize ? String(selectedLocal.ctxSize) : "");
    setFormGpuLayers(
      selectedLocal.gpuLayers !== null && selectedLocal.gpuLayers !== undefined
        ? String(selectedLocal.gpuLayers)
        : "99"
    );
    setFormTtl(selectedLocal.ttlSecs ? String(selectedLocal.ttlSecs) : "");
    setFormExtraArgs(selectedLocal.extraArgs ?? "");
    setFormCustomCmd(selectedLocal.customCmd ?? "");
  }, [selectedLocal]);

  useEffect(() => {
    if (detailTab === "yaml") {
      api
        .getGeneratedConfigYaml()
        .then(setYamlPreview)
        .catch(() => setYamlPreview("# Failed to load config preview"));
    }
  }, [detailTab, localModels, selectedLocalId]);

  // Live Hugging Face search (debounced)
  useEffect(() => {
    if (!showHuggingFace || scope === "downloaded" || scope === "running" || scope === "favorites") {
      return;
    }
    const timer = setTimeout(async () => {
      setHfLoading(true);
      setHfError(null);
      try {
        const res = await api.searchHuggingFace(
          query,
          hfFormat,
          sortBy === "downloads" ? "downloads" : "downloads",
          24
        );
        setHfResults(res);
      } catch (err) {
        setHfError(String(err));
      } finally {
        setHfLoading(false);
      }
    }, 320);
    return () => clearTimeout(timer);
  }, [query, hfFormat, showHuggingFace, scope, sortBy]);

  // Fetch HF repo detail when selected
  useEffect(() => {
    if (!selectedHfRepoId) {
      setHfDetail(null);
      return;
    }
    let cancelled = false;
    setHfDetailLoading(true);
    api
      .getHfModelDetail(selectedHfRepoId)
      .then((d) => {
        if (!cancelled) setHfDetail(d);
      })
      .catch(() => {
        if (!cancelled) setHfDetail(null);
      })
      .finally(() => {
        if (!cancelled) setHfDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedHfRepoId]);

  const filteredLocal = useMemo(() => {
    const q = query.trim().toLowerCase();
    return localModels
      .filter((m) => {
        if (scope === "running" && !runningSet.has(m.id)) return false;
        if (scope === "favorites" && !m.favorite) return false;
        if (taskFilter !== "all" && m.task !== taskFilter) return false;
        if (backendFilter !== "all" && m.backendId !== backendFilter)
          return false;
        if (
          q &&
          !m.name.toLowerCase().includes(q) &&
          !m.backendId.toLowerCase().includes(q)
        )
          return false;
        return true;
      })
      .sort((a, b) => {
        const aRun = runningSet.has(a.id) ? 1 : 0;
        const bRun = runningSet.has(b.id) ? 1 : 0;
        if (aRun !== bRun) return bRun - aRun;
        if (sortBy === "size") return b.sizeBytes - a.sizeBytes;
        return a.name.localeCompare(b.name);
      });
  }, [localModels, scope, taskFilter, backendFilter, query, sortBy, runningSet]);

  const filteredHf = useMemo(() => {
    if (!showHuggingFace || scope !== "all") return [];
    return hfResults.filter((m) => {
      if (taskFilter !== "all" && m.inferredTask !== taskFilter) return false;
      if (backendFilter !== "all" && m.inferredBackend !== backendFilter)
        return false;
      return true;
    });
  }, [hfResults, showHuggingFace, scope, taskFilter, backendFilter]);

  const backendCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const m of localModels) {
      counts[m.backendId] = (counts[m.backendId] ?? 0) + 1;
    }
    return counts;
  }, [localModels]);

  const availableBackendOptions = useMemo(() => {
    const list: { id: string; name: string; variants: string[] }[] = [];
    for (const c of backends?.catalog ?? []) {
      if (c.category === "router") continue;
      list.push({
        id: c.id,
        name: c.name,
        variants: c.variants.filter((v) => v.installed).map((v) => v.id),
      });
    }
    for (const cb of backends?.custom ?? []) {
      list.push({ id: cb.id, name: cb.name, variants: [] });
    }
    return list;
  }, [backends]);

  const selectedBackendVariants =
    availableBackendOptions.find((b) => b.id === formBackend)?.variants ?? [];

  const handleSaveConfig = async () => {
    if (!selectedLocal) return;
    await onSaveOverride({
      id: selectedLocal.id,
      favorite: selectedLocal.favorite,
      backendId: formBackend || null,
      variantId: formVariant || null,
      ctxSize: formCtx ? Number(formCtx) : null,
      gpuLayers: formGpuLayers !== "" ? Number(formGpuLayers) : null,
      extraArgs: formExtraArgs,
      ttlSecs: formTtl ? Number(formTtl) : null,
      customCmd: formCustomCmd.trim() ? formCustomCmd.trim() : null,
      task: selectedLocal.task,
    });
  };

  const handleToggleFavorite = async (m: LocalModel) => {
    await onSaveOverride({
      id: m.id,
      favorite: !m.favorite,
      backendId: m.backendId,
      variantId: m.variantId,
      ctxSize: m.ctxSize,
      gpuLayers: m.gpuLayers,
      extraArgs: m.extraArgs,
      ttlSecs: m.ttlSecs,
      customCmd: m.customCmd,
      task: m.task,
    });
  };

  const storagePct =
    system && system.storage.totalBytes > 0
      ? Math.min(
          100,
          Math.round((system.storage.usedBytes / system.storage.totalBytes) * 100)
        )
      : 0;

  return (
    <div className="flex h-full min-h-0">
      {/* Left Sidebar */}
      <aside className="w-56 shrink-0 bg-[#0f131b] border-r border-[#1c2332] p-3.5 flex flex-col justify-between overflow-y-auto">
        <div className="space-y-5">
          {/* Top Scope Filters */}
          <div>
            <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086] mb-2 px-2">
              Filters
            </div>
            <div className="space-y-0.5">
              {(
                [
                  {
                    id: "all",
                    label: "All Models",
                    count: localModels.length + filteredHf.length,
                  },
                  {
                    id: "downloaded",
                    label: "Downloaded",
                    count: localModels.length,
                  },
                  {
                    id: "running",
                    label: "Running",
                    count: runningSet.size,
                  },
                  {
                    id: "favorites",
                    label: "Favorites",
                    count: localModels.filter((m) => m.favorite).length,
                  },
                ] as { id: ScopeFilter; label: string; count: number }[]
              ).map((item) => {
                const active = scope === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => setScope(item.id)}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                      active
                        ? "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30"
                        : "text-[#9aa4b8] hover:bg-[#161d29] border border-transparent"
                    }`}
                  >
                    <span>{item.label}</span>
                    <span className="text-[11px] font-mono text-[#687389]">
                      {item.count}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Task Pills */}
          <div>
            <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086] mb-2 px-2">
              Task
            </div>
            <div className="flex flex-wrap gap-1.5 px-1">
              {(
                [
                  { id: "all", label: "All", icon: null },
                  {
                    id: "chat",
                    label: "Chat",
                    icon: <MessageSquare className="w-3 h-3" />,
                  },
                  {
                    id: "audio",
                    label: "Audio",
                    icon: <Mic className="w-3 h-3" />,
                  },
                  {
                    id: "image",
                    label: "Image",
                    icon: <ImageIcon className="w-3 h-3" />,
                  },
                  {
                    id: "embed",
                    label: "Embed",
                    icon: <Layers className="w-3 h-3" />,
                  },
                  {
                    id: "vision",
                    label: "Vision",
                    icon: <Sparkles className="w-3 h-3" />,
                  },
                ] as { id: TaskFilter; label: string; icon: React.ReactNode }[]
              ).map((t) => {
                const active = taskFilter === t.id;
                return (
                  <button
                    key={t.id}
                    onClick={() => setTaskFilter(t.id)}
                    className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] transition-colors cursor-pointer ${
                      active
                        ? "bg-[#1d273b] text-[#f3f6fb] border border-[#384c70]"
                        : "bg-[#141a24] text-[#848fa4] border border-[#1e2636] hover:text-[#e6ecf5]"
                    }`}
                  >
                    {t.icon}
                    <span>{t.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Backends Filter */}
          <div>
            <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086] mb-2 px-2">
              Backends
            </div>
            <div className="flex flex-wrap gap-1.5 px-1">
              {[
                { id: "all", label: "Any" },
                { id: "llama.cpp", label: "llama.cpp" },
                { id: "ik_llama.cpp", label: "ik_llama" },
                { id: "whisper.cpp", label: "Whisper" },
                { id: "sherpa-onnx", label: "Sherpa" },
                { id: "piper", label: "Piper" },
                { id: "stable-diffusion.cpp", label: "SD.cpp" },
                { id: "onnxruntime-genai", label: "ONNX" },
              ].map((b) => {
                const active = backendFilter === b.id;
                return (
                  <button
                    key={b.id}
                    onClick={() => setBackendFilter(b.id)}
                    className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] transition-colors cursor-pointer ${
                      active
                        ? "bg-[#1d273b] text-[#f3f6fb] border border-[#384c70]"
                        : "bg-[#141a24] text-[#848fa4] border border-[#1e2636] hover:text-[#e6ecf5]"
                    }`}
                  >
                    <span>{b.label}</span>
                    {b.id !== "all" && backendCounts[b.id] ? (
                      <span className="text-[10px] text-[#657086]">
                        {backendCounts[b.id]}
                      </span>
                    ) : null}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Online Catalog Toggle */}
          <div>
            <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086] mb-2 px-2">
              Online Catalog
            </div>
            <button
              type="button"
              onClick={() => setShowHuggingFace(!showHuggingFace)}
              className="w-full flex items-center justify-between px-2 py-1 text-xs text-[#9aa4b8] hover:text-[#e6ecf5] cursor-pointer select-none"
            >
              <span>Hugging Face Hub</span>
              <span
                className={`w-8 h-4.5 rounded-full transition-colors p-0.5 flex items-center ${
                  showHuggingFace ? "bg-[#f5a623]" : "bg-[#242d3e]"
                }`}
              >
                <span
                  className={`w-3.5 h-3.5 rounded-full bg-white shadow-sm transition-transform ${
                    showHuggingFace ? "translate-x-3.5" : "translate-x-0"
                  }`}
                />
              </span>
            </button>
          </div>
        </div>

        {/* Storage Footer */}
        <div className="pt-4 mt-4 border-t border-[#1c2332] px-1">
          <div className="flex items-center justify-between text-[11px] mb-1.5">
            <span className="text-[#808ba0]">Storage</span>
            <span className="font-mono text-[#aeb8cb]">
              {system
                ? `${formatBytes(system.storage.usedBytes)} / ${formatBytes(system.storage.totalBytes)}`
                : "—"}
            </span>
          </div>
          <div className="h-1.5 w-full bg-[#1c2433] rounded-full overflow-hidden">
            <div
              className={`h-full transition-all ${
                storagePct > 90 ? "bg-rose-500" : "bg-[#f5a623]"
              }`}
              style={{ width: `${storagePct}%` }}
            />
          </div>
        </div>
      </aside>

      {/* Middle Model List Pane */}
      <section className="w-[380px] shrink-0 bg-[#0d1119] border-r border-[#1c2332] flex flex-col min-h-0">
        <div className="p-4 border-b border-[#1c2332] space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-[#f3f6fb]">Models</h2>
              <p className="text-[11px] text-[#6e798f]">
                {localModels.length} local · {filteredHf.length} online
              </p>
            </div>
            <button
              onClick={onRefreshModels}
              className="p-1.5 rounded-lg bg-[#141a24] hover:bg-[#1c2536] border border-[#222c3e] text-[#8e98ad] hover:text-[#e6ecf5] cursor-pointer"
              title="Rescan local model folders"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#687389] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              ref={searchInputRef}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search local & Hugging Face models..."
              className="w-full pl-8 pr-8 py-2 rounded-lg bg-[#131822] border border-[#222c3e] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#384c70]"
            />
            {query && (
              <button
                onClick={() => setQuery("")}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#687389] hover:text-[#e6ecf5] cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1">
              {(["gguf", "whisper", "onnx", "all"] as HfFormatFilter[]).map(
                (fmt) => (
                  <button
                    key={fmt}
                    onClick={() => setHfFormat(fmt)}
                    className={`px-2 py-1 rounded-md text-[10px] font-medium uppercase tracking-wide transition-colors cursor-pointer ${
                      hfFormat === fmt
                        ? "bg-[#1d273b] text-[#f3f6fb] border border-[#384c70]"
                        : "bg-[#131822] text-[#7e8ba3] border border-[#1e2636] hover:text-[#cfd8e8]"
                    }`}
                  >
                    {fmt}
                  </button>
                )
              )}
            </div>
            <Select
              value={sortBy}
              onChange={(val) =>
                setSortBy(val as "name" | "size" | "downloads")
              }
              size="sm"
              align="right"
              className="w-[118px]"
              options={[
                { value: "name", label: "Name (A–Z)" },
                { value: "size", label: "Size" },
                { value: "downloads", label: "Popular" },
              ]}
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-3 space-y-5">
          {/* Local Downloaded Section */}
          <div>
            <div className="text-[10px] font-semibold tracking-wider uppercase text-[#667186] px-2 mb-1.5">
              Downloaded ({filteredLocal.length})
            </div>

            {filteredLocal.length === 0 ? (
              <div className="px-3 py-4 rounded-lg bg-[#131822] border border-dashed border-[#242e40] text-xs text-[#687389]">
                No local models found yet. Pick a model from Hugging Face below
                to download, or add an existing model folder in Settings.
              </div>
            ) : (
              <div className="space-y-1">
                {filteredLocal.map((m) => {
                  const isRunning = runningSet.has(m.id);
                  const isSelected =
                    selectedLocalId === m.id && !selectedHfRepoId;
                  return (
                    <button
                      key={m.id}
                      onClick={() => {
                        setSelectedHfRepoId(null);
                        setSelectedLocalId(m.id);
                      }}
                      className={`w-full text-left px-3 py-2.5 rounded-lg transition-colors cursor-pointer border ${
                        isSelected
                          ? "bg-[#162033] border-[#33486b]"
                          : "bg-transparent hover:bg-[#131a27] border-transparent"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="text-xs font-medium text-[#f3f6fb] truncate flex items-center gap-1.5">
                            {m.favorite && (
                              <Star className="w-3 h-3 text-[#f5a623] fill-[#f5a623] shrink-0" />
                            )}
                            <span className="truncate">{m.name}</span>
                          </div>
                          <div className="flex items-center gap-2 mt-1 text-[11px] text-[#7c879c]">
                            {isRunning ? (
                              <span className="inline-flex items-center gap-1 text-emerald-400 font-medium">
                                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                                Running
                              </span>
                            ) : (
                              <span>{formatBytes(m.sizeBytes)}</span>
                            )}
                            {m.quantization && (
                              <span className="font-mono text-[10px] px-1.5 py-0.2 rounded bg-[#1a2232] text-[#a5b0c4]">
                                {m.quantization}
                              </span>
                            )}
                          </div>
                        </div>
                        <span className="text-[11px] text-[#737e94] shrink-0 font-mono">
                          {m.backendId}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Hugging Face Hub Results */}
          {showHuggingFace && scope === "all" && (
            <div>
              <div className="flex items-center justify-between px-2 mb-1.5">
                <span className="text-[10px] font-semibold tracking-wider uppercase text-[#667186]">
                  Hugging Face Hub ({filteredHf.length})
                </span>
                {hfLoading && (
                  <RefreshCw className="w-3 h-3 text-[#f5a623] animate-spin" />
                )}
              </div>

              {hfError ? (
                <div className="px-3 py-3 rounded-lg bg-rose-500/10 border border-rose-500/25 text-xs text-rose-300">
                  {hfError}
                </div>
              ) : (
                <div className="space-y-1">
                  {filteredHf.map((m) => {
                    const isSelected = selectedHfRepoId === m.id;
                    return (
                      <button
                        key={m.id}
                        onClick={() => {
                          setSelectedLocalId(null);
                          setSelectedHfRepoId(m.id);
                        }}
                        className={`w-full text-left px-3 py-2.5 rounded-lg transition-colors cursor-pointer border ${
                          isSelected
                            ? "bg-[#162033] border-[#33486b]"
                            : "bg-transparent hover:bg-[#131a27] border-transparent"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-[#e6ecf5] truncate">
                              {m.id}
                            </div>
                            <div className="flex items-center gap-3 mt-1 text-[11px] text-[#737e94]">
                              <span className="inline-flex items-center gap-1">
                                <Download className="w-3 h-3" />
                                {formatCount(m.downloads)}
                              </span>
                              <span className="inline-flex items-center gap-1">
                                <Heart className="w-3 h-3" />
                                {formatCount(m.likes)}
                              </span>
                            </div>
                          </div>
                          <span className="text-[11px] text-[#737e94] shrink-0 font-mono">
                            {m.inferredBackend}
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {/* Right Detail Pane */}
      <main className="flex-1 overflow-y-auto p-6 bg-[#0b0e14]">
        {selectedLocal && !selectedHfRepoId ? (
          <div className="max-w-3xl">
            {/* Header */}
            <div className="flex items-start justify-between gap-4">
              <div>
                <h1 className="text-xl font-semibold text-[#f3f6fb] break-all">
                  {selectedLocal.name}
                </h1>
                <div className="flex items-center flex-wrap gap-2 mt-2 text-xs">
                  {runningSet.has(selectedLocal.id) ? (
                    <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-medium">
                      Running
                    </span>
                  ) : selectedLocal.hasInstalledBackend ? (
                    <span className="px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300/90 border border-emerald-500/20">
                      Ready
                    </span>
                  ) : (
                    <button
                      onClick={onGoToBackends}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30 cursor-pointer hover:bg-amber-500/25"
                    >
                      <AlertTriangle className="w-3 h-3" />
                      Install {selectedLocal.backendId} backend
                    </button>
                  )}
                  <span className="px-2 py-0.5 rounded bg-[#171e2b] border border-[#232c3d] text-[#aeb8cb] font-mono">
                    {selectedLocal.backendId}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-[#171e2b] border border-[#232c3d] text-[#8e98ad] capitalize">
                    {selectedLocal.task}
                  </span>
                  <span className="text-[#808ba0] font-mono">
                    {formatBytes(selectedLocal.sizeBytes)}
                  </span>
                </div>
              </div>
            </div>

            {/* Primary Actions */}
            <div className="flex items-center flex-wrap gap-2.5 mt-5">
              {runningSet.has(selectedLocal.id) ? (
                <button
                  disabled={actionBusy}
                  onClick={async () => {
                    setActionBusy(true);
                    try {
                      await onUnloadModel(selectedLocal.id);
                    } finally {
                      setActionBusy(false);
                    }
                  }}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-200 text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  <span>{actionBusy ? "Unloading..." : "Unload"}</span>
                </button>
              ) : (
                <button
                  disabled={actionBusy || !selectedLocal.hasInstalledBackend}
                  onClick={async () => {
                    setActionBusy(true);
                    try {
                      await onLoadModel(selectedLocal.id);
                    } finally {
                      setActionBusy(false);
                    }
                  }}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0f131b] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>{actionBusy ? "Loading..." : "Load"}</span>
                </button>
              )}

              <button
                onClick={() => handleToggleFavorite(selectedLocal)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-xs text-[#c5cfe0] cursor-pointer"
              >
                <Star
                  className={`w-3.5 h-3.5 ${
                    selectedLocal.favorite
                      ? "text-[#f5a623] fill-[#f5a623]"
                      : ""
                  }`}
                />
                <span>{selectedLocal.favorite ? "Favorited" : "Favorite"}</span>
              </button>

              <button
                onClick={() => onOpenFolder(selectedLocal.filePath)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-xs text-[#c5cfe0] cursor-pointer"
              >
                <FolderOpen className="w-3.5 h-3.5" />
                <span>Folder</span>
              </button>

              <button
                onClick={async () => {
                  if (
                    window.confirm(
                      `Delete ${selectedLocal.name} from disk? This cannot be undone.`
                    )
                  ) {
                    await onDeleteModel(
                      selectedLocal.id,
                      selectedLocal.filePath
                    );
                    setSelectedLocalId(null);
                  }
                }}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#161d29] hover:bg-rose-500/15 hover:text-rose-300 hover:border-rose-500/30 border border-[#242e40] text-xs text-[#c5cfe0] cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Delete</span>
              </button>
            </div>

            {/* Detail Sub-tabs */}
            <div className="flex items-center gap-5 border-b border-[#1c2332] mt-6">
              {(
                [
                  { id: "config", label: "Configuration" },
                  { id: "details", label: "Files & Info" },
                  { id: "yaml", label: "llama-swap YAML" },
                ] as { id: DetailTab; label: string }[]
              ).map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setDetailTab(tab.id)}
                  className={`pb-2.5 text-xs font-medium border-b-2 transition-colors cursor-pointer ${
                    detailTab === tab.id
                      ? "border-[#f5a623] text-[#f3f6fb]"
                      : "border-transparent text-[#737e94] hover:text-[#c5cfe0]"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {detailTab === "config" && (
              <div className="mt-5 space-y-4">
                <div>
                  <h3 className="text-sm font-semibold text-[#e6ecf5]">
                    Load settings
                  </h3>
                  <p className="text-xs text-[#6e798f] mt-0.5">
                    Saved directly into{" "}
                    <span className="font-mono">llama-swap-config.yaml</span>{" "}
                    and hot-reloaded.
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      Backend Engine
                    </label>
                    <Select
                      value={formBackend}
                      onChange={(val) => {
                        setFormBackend(val);
                        setFormVariant("");
                      }}
                      options={availableBackendOptions.map((b) => ({
                        value: b.id,
                        label: b.name,
                      }))}
                    />
                  </div>

                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      Installed Variant
                    </label>
                    <Select
                      value={formVariant}
                      onChange={(val) => setFormVariant(val)}
                      options={[
                        { value: "", label: "Auto (first installed)" },
                        ...selectedBackendVariants.map((v) => ({
                          value: v,
                          label: v,
                        })),
                      ]}
                    />
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-4">
                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      Context Size (-c)
                    </label>
                    <input
                      type="number"
                      value={formCtx}
                      onChange={(e) => setFormCtx(e.target.value)}
                      placeholder="e.g. 8192"
                      className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      GPU Layers (-ngl)
                    </label>
                    <input
                      type="number"
                      value={formGpuLayers}
                      onChange={(e) => setFormGpuLayers(e.target.value)}
                      placeholder="99"
                      className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      Idle Unload TTL (sec)
                    </label>
                    <input
                      type="number"
                      value={formTtl}
                      onChange={(e) => setFormTtl(e.target.value)}
                      placeholder="Default"
                      className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-xs text-[#8b95aa] mb-1.5">
                    Additional backend CLI arguments
                  </label>
                  <input
                    value={formExtraArgs}
                    onChange={(e) => setFormExtraArgs(e.target.value)}
                    placeholder="Example: --flash-attn on --threads 8"
                    className="w-full px-3 py-2.5 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                  />
                </div>

                <div>
                  <label className="block text-xs text-[#8b95aa] mb-1.5">
                    Full custom command override{" "}
                    <span className="text-[#5d687e]">(optional)</span>
                  </label>
                  <input
                    value={formCustomCmd}
                    onChange={(e) => setFormCustomCmd(e.target.value)}
                    placeholder="Leave blank to auto-generate command from backend"
                    className="w-full px-3 py-2.5 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                  />
                </div>

                <div className="flex items-center gap-2.5 pt-1">
                  <button
                    onClick={handleSaveConfig}
                    className="px-4 py-2 rounded-lg bg-[#1a2436] hover:bg-[#233047] border border-[#2e3e5c] text-xs font-medium text-[#f3f6fb] transition-colors cursor-pointer"
                  >
                    Save
                  </button>
                  <button
                    onClick={() => {
                      setFormCtx("");
                      setFormGpuLayers("99");
                      setFormTtl("");
                      setFormExtraArgs("");
                      setFormCustomCmd("");
                    }}
                    className="px-4 py-2 rounded-lg bg-transparent hover:bg-[#151b26] border border-[#20293a] text-xs text-[#8b95aa] hover:text-[#e6ecf5] transition-colors cursor-pointer"
                  >
                    Reset to defaults
                  </button>
                </div>
              </div>
            )}

            {detailTab === "details" && (
              <div className="mt-5 rounded-xl bg-[#131822] border border-[#1e2636] p-4 space-y-3 text-xs">
                <div className="grid grid-cols-[120px_1fr] gap-2">
                  <span className="text-[#6e798f]">Model ID</span>
                  <span className="font-mono text-[#e6ecf5]">
                    {selectedLocal.id}
                  </span>
                </div>
                <div className="grid grid-cols-[120px_1fr] gap-2">
                  <span className="text-[#6e798f]">Format</span>
                  <span className="font-mono text-[#e6ecf5]">
                    {selectedLocal.format}{" "}
                    {selectedLocal.quantization
                      ? `(${selectedLocal.quantization})`
                      : ""}
                  </span>
                </div>
                <div className="grid grid-cols-[120px_1fr] gap-2">
                  <span className="text-[#6e798f]">File Path</span>
                  <span className="font-mono text-[#b4bed1] break-all">
                    {selectedLocal.filePath}
                  </span>
                </div>
                <div className="grid grid-cols-[120px_1fr] gap-2">
                  <span className="text-[#6e798f]">API Model Name</span>
                  <span className="font-mono text-[#f5a623]">
                    {selectedLocal.id}
                  </span>
                </div>
              </div>
            )}

            {detailTab === "yaml" && (
              <pre className="mt-5 p-4 rounded-xl bg-[#10141d] border border-[#1e2636] text-[11px] font-mono text-[#c9c7bd] overflow-x-auto leading-relaxed">
                {yamlPreview || "# No runnable models configured yet."}
              </pre>
            )}
          </div>
        ) : selectedHfRepoId ? (
          <div className="max-w-3xl">
            {hfDetailLoading ? (
              <div className="flex items-center gap-2 text-xs text-[#808ba0] py-12">
                <RefreshCw className="w-4 h-4 animate-spin text-[#f5a623]" />
                <span>Loading Hugging Face repository...</span>
              </div>
            ) : hfDetail ? (
              <div>
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <h1 className="text-xl font-semibold text-[#f3f6fb] break-all">
                      {hfDetail.id}
                    </h1>
                    <div className="flex items-center flex-wrap gap-2 mt-2 text-xs text-[#8b95aa]">
                      <span className="px-2 py-0.5 rounded bg-[#171e2b] border border-[#232c3d] font-mono text-[#cfd8e8]">
                        {hfDetail.inferredBackend}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-[#171e2b] border border-[#232c3d] capitalize">
                        {hfDetail.inferredTask}
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Download className="w-3.5 h-3.5" />
                        {formatCount(hfDetail.downloads)}
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Heart className="w-3.5 h-3.5" />
                        {formatCount(hfDetail.likes)}
                      </span>
                      <button
                        onClick={() =>
                          openUrl(`https://huggingface.co/${hfDetail.id}`)
                        }
                        className="inline-flex items-center gap-1 text-[#f5a623] hover:underline cursor-pointer"
                      >
                        <Globe className="w-3.5 h-3.5" />
                        <span>Hugging Face</span>
                        <ExternalLink className="w-3 h-3" />
                      </button>
                    </div>
                  </div>
                </div>

                {/* Files / Quantizations */}
                <div className="mt-6">
                  <h2 className="text-sm font-semibold text-[#e6ecf5] mb-1">
                    Downloadable Model Files ({hfDetail.files.length})
                  </h2>
                  <p className="text-xs text-[#6e798f] mb-4">
                    Pick a quantization to download directly into your Tonic
                    models directory.
                  </p>

                  {hfDetail.files.length === 0 ? (
                    <div className="rounded-xl border border-dashed border-[#232c3d] bg-[#111620] p-6 text-xs text-[#8a8880]">
                      No directly downloadable <code>.gguf</code>,{" "}
                      <code>.bin</code>, or <code>.onnx</code> files were found
                      at the top level of this repository.
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {hfDetail.files.map((f) => {
                        const dlKey = `model:${hfDetail.id}/${f.rfilename}`;
                        const dl = downloads[dlKey];
                        const isBusy =
                          dl &&
                          (dl.status === "downloading" ||
                            dl.status === "extracting");
                        const pct =
                          dl && dl.totalBytes > 0
                            ? Math.min(
                                100,
                                Math.round(
                                  (dl.downloadedBytes / dl.totalBytes) * 100
                                )
                              )
                            : 0;

                        return (
                          <div
                            key={f.rfilename}
                            className="p-3.5 rounded-xl bg-[#131822] border border-[#1e2636] flex flex-col gap-2"
                          >
                            <div className="flex items-center justify-between gap-3">
                              <div className="min-w-0">
                                <div className="flex items-center gap-2 flex-wrap">
                                  <span className="text-xs font-mono text-[#f3f6fb] break-all">
                                    {f.rfilename}
                                  </span>
                                  {f.quantization && (
                                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#1c2433] text-[#cfcdc3]">
                                      {f.quantization}
                                    </span>
                                  )}
                                  {f.recommended && (
                                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#f5a623]/15 text-[#f5b038] border border-[#f5a623]/30">
                                      Recommended
                                    </span>
                                  )}
                                </div>
                                <div className="text-[11px] text-[#838178] mt-1 font-mono">
                                  {f.size > 0
                                    ? formatBytes(f.size)
                                    : "Size unknown"}
                                </div>
                              </div>

                              {isBusy ? (
                                <button
                                  onClick={() => onCancelDownload(dlKey)}
                                  className="px-3 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-xs text-rose-300 shrink-0 cursor-pointer"
                                >
                                  Cancel ({pct}%)
                                </button>
                              ) : (
                                <button
                                  onClick={() =>
                                    onDownloadHfFile(
                                      hfDetail.id,
                                      f.rfilename,
                                      f.size
                                    )
                                  }
                                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0f131b] text-xs font-semibold shrink-0 cursor-pointer"
                                >
                                  <Download className="w-3.5 h-3.5" />
                                  <span>Download</span>
                                </button>
                              )}
                            </div>

                            {isBusy && (
                              <div>
                                <div className="h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
                                  <div
                                    className="h-full bg-[#f5a623] transition-all"
                                    style={{ width: `${pct}%` }}
                                  />
                                </div>
                                <div className="flex justify-between text-[10px] text-[#808ba0] mt-1 font-mono">
                                  <span>{pct}%</span>
                                  <span>
                                    {formatBytes(dl.downloadedBytes)} /{" "}
                                    {formatBytes(dl.totalBytes)}
                                  </span>
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            ) : (
              <div className="text-xs text-[#8a8880]">
                Could not load repository details.
              </div>
            )}
          </div>
        ) : (
          <div className="h-full flex flex-col items-center justify-center text-center text-[#687389] gap-3">
            <Box className="w-10 h-10 text-[#2d394f]" />
            <div className="text-sm text-[#9aa4b8] font-medium">
              Select a model to inspect or download
            </div>
            <p className="text-xs max-w-sm">
              Browse local models across your folders or search Hugging Face to
              download GGUF, Whisper, and ONNX weights.
            </p>
          </div>
        )}
      </main>
    </div>
  );
};
