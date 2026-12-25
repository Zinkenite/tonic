import React, { useMemo, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  AudioLines,
  CheckCircle2,
  Cpu,
  Download,
  ExternalLink,
  FolderOpen,
  Image as ImageIcon,
  Layers,
  Mic,
  Plus,
  RefreshCw,
  Server,
  Sparkles,
  Trash2,
  Volume2,
  X,
  Zap,
} from "lucide-react";
import {
  formatBytes,
  type BackendCardView,
  type BackendsPayload,
  type CustomBackend,
  type DownloadProgressEvent,
  type SystemSnapshot,
} from "../types";

interface BackendsViewProps {
  backends: BackendsPayload | null;
  loading: boolean;
  system: SystemSnapshot | null;
  downloads: Record<string, DownloadProgressEvent>;
  showTechnicalDetails: boolean;
  onToggleTechnicalDetails: (val: boolean) => void;
  onRefresh: () => void;
  onInstallVariant: (backendId: string, variantId: string) => void;
  onUninstallVariant: (backendId: string, variantId: string) => void;
  onAddCustomBackend: (backend: CustomBackend) => Promise<void>;
  onRemoveCustomBackend: (backendId: string) => Promise<void>;
  onOpenFolder: (path: string) => void;
}

type BackendFilter = "all" | "installed" | "available" | "updates" | "custom";

const CATEGORY_META: Record<
  string,
  { title: string; subtitle: string; order: number }
> = {
  router: {
    title: "Model Router",
    subtitle: "Unified OpenAI/Anthropic proxy and on-demand hot-swapper.",
    order: 0,
  },
  llm: {
    title: "Language Models",
    subtitle: "Chat, completion, embedding, vision, and reranking runtimes.",
    order: 1,
  },
  audio: {
    title: "Audio",
    subtitle: "Speech-to-text transcription and text-to-speech runtimes.",
    order: 2,
  },
  image: {
    title: "Image Generation",
    subtitle: "Local diffusion and image generation runtimes.",
    order: 3,
  },
};

function renderBanner(card: BackendCardView) {
  switch (card.id) {
    case "llama.cpp":
      return (
        <div className="h-12 rounded-lg bg-[#f4f3ee] text-[#141412] flex items-center justify-center gap-2 font-bold text-lg tracking-tight px-4">
          <Cpu className="w-5 h-5 text-[#141412]" />
          <span className="font-mono">llama.cpp</span>
        </div>
      );
    case "ik_llama.cpp":
      return (
        <div className="h-12 rounded-lg bg-[#1d1712] border border-amber-500/35 text-[#fde68a] flex items-center justify-center gap-2 font-bold text-lg tracking-tight px-4">
          <Zap className="w-5 h-5 text-amber-400" />
          <span className="font-mono">ik_llama.cpp</span>
        </div>
      );
    case "sherpa-onnx":
      return (
        <div className="h-12 rounded-lg bg-[#0e1920] border border-cyan-500/35 text-[#e0f2fe] flex items-center justify-center gap-2 font-bold text-base tracking-tight px-4">
          <AudioLines className="w-5 h-5 text-cyan-400" />
          <span className="font-mono">sherpa-onnx</span>
        </div>
      );
    case "piper":
      return (
        <div className="h-12 rounded-lg bg-[#161a14] border border-lime-500/35 text-[#ecfccb] flex items-center justify-center gap-2 font-bold text-base tracking-tight px-4">
          <Volume2 className="w-5 h-5 text-lime-400" />
          <span className="font-mono">Piper TTS</span>
        </div>
      );
    case "onnxruntime-genai":
      return (
        <div className="h-12 rounded-lg bg-[#f4f3ee] text-[#141412] flex items-center justify-center gap-2 font-semibold text-base tracking-tight px-4">
          <Layers className="w-5 h-5 text-[#2d6cdf]" />
          <span>ONNX Runtime</span>
          <span className="text-[11px] font-mono uppercase px-1.5 py-0.5 rounded bg-[#141412]/10">
            GenAI
          </span>
        </div>
      );
    case "whisper.cpp":
      return (
        <div className="h-12 rounded-lg bg-[#090908] border border-[#2a2925] text-[#f4f3ee] flex items-center justify-center gap-2 font-bold text-lg tracking-tight px-4">
          <Mic className="w-5 h-5 text-emerald-400" />
          <span className="font-mono">whisper.cpp</span>
        </div>
      );
    case "stable-diffusion.cpp":
      return (
        <div className="h-12 rounded-lg bg-[#161822] border border-[#2d3247] text-[#eef1ff] flex items-center justify-center gap-2 font-bold text-base tracking-tight px-4">
          <ImageIcon className="w-5 h-5 text-violet-400" />
          <span className="font-mono">stable-diffusion.cpp</span>
        </div>
      );
    case "llama-swap":
      return (
        <div className="h-12 rounded-lg bg-[#1c1a12] border border-[#d8b44c]/40 text-[#f5d77a] flex items-center justify-center gap-2 font-bold text-base tracking-tight px-4">
          <Server className="w-5 h-5 text-[#e5c158]" />
          <span className="font-mono">llama-swap</span>
        </div>
      );
    default:
      return (
        <div className="h-12 rounded-lg bg-[#1d1d1a] border border-[#2d2c27] text-[#ecebe4] flex items-center justify-center gap-2 font-semibold text-base px-4">
          <Server className="w-4 h-4 text-[#e5c158]" />
          <span>{card.name}</span>
        </div>
      );
  }
}

export const BackendsView: React.FC<BackendsViewProps> = ({
  backends,
  loading,
  system,
  downloads,
  showTechnicalDetails,
  onToggleTechnicalDetails,
  onRefresh,
  onInstallVariant,
  onUninstallVariant,
  onAddCustomBackend,
  onRemoveCustomBackend,
  onOpenFolder,
}) => {
  const [filter, setFilter] = useState<BackendFilter>("all");
  const [showCustomModal, setShowCustomModal] = useState(false);

  const [customForm, setCustomForm] = useState({
    name: "",
    category: "llm",
    executablePath: "",
    argsTemplate: "--port {port} --model {model}",
    checkEndpoint: "/health",
    supportedExtensions: ".onnx,.gguf",
    description: "",
  });

  const primaryGpuVendor = system?.gpus[0]?.vendor ?? null;

  const stats = useMemo(() => {
    const catalog = backends?.catalog ?? [];
    let total = 0;
    let installed = 0;
    let available = 0;
    let updates = 0;
    for (const c of catalog) {
      for (const v of c.variants) {
        total++;
        if (v.installed) installed++;
        else available++;
        if (v.updateAvailable) updates++;
      }
    }
    return {
      total,
      installed,
      available,
      updates,
      custom: backends?.custom.length ?? 0,
    };
  }, [backends]);

  const groupedCatalog = useMemo(() => {
    const catalog = backends?.catalog ?? [];
    const groups: Record<string, BackendCardView[]> = {};

    for (const card of catalog) {
      const matchingVariants = card.variants.filter((v) => {
        if (filter === "installed") return v.installed;
        if (filter === "available") return !v.installed;
        if (filter === "updates") return v.updateAvailable;
        if (filter === "custom") return false;
        return true;
      });
      if (matchingVariants.length === 0) continue;
      if (!groups[card.category]) groups[card.category] = [];
      groups[card.category].push({ ...card, variants: matchingVariants });
    }

    return Object.entries(groups).sort(
      ([a], [b]) =>
        (CATEGORY_META[a]?.order ?? 99) - (CATEGORY_META[b]?.order ?? 99)
    );
  }, [backends, filter]);

  const handleBrowseCustomExe = async () => {
    const selected = await openDialog({
      multiple: false,
      directory: false,
      title: "Select Server Executable",
    });
    if (typeof selected === "string") {
      setCustomForm((f) => ({ ...f, executablePath: selected }));
    }
  };

  const handleCreateCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customForm.name.trim() || !customForm.executablePath.trim()) return;
    const id =
      "custom-" +
      customForm.name
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "");
    await onAddCustomBackend({
      id,
      name: customForm.name.trim(),
      category: customForm.category,
      executablePath: customForm.executablePath.trim(),
      argsTemplate: customForm.argsTemplate.trim(),
      checkEndpoint: customForm.checkEndpoint.trim(),
      supportedExtensions: customForm.supportedExtensions
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
      description: customForm.description.trim(),
    });
    setShowCustomModal(false);
    setCustomForm({
      name: "",
      category: "llm",
      executablePath: "",
      argsTemplate: "--port {port} --model {model}",
      checkEndpoint: "/health",
      supportedExtensions: ".onnx,.gguf",
      description: "",
    });
  };

  const filterButtons: {
    id: BackendFilter;
    label: string;
    count: number;
  }[] = [
    { id: "all", label: "All Backends", count: stats.total },
    { id: "installed", label: "Installed", count: stats.installed },
    { id: "available", label: "Available", count: stats.available },
    { id: "updates", label: "Updates", count: stats.updates },
    { id: "custom", label: "Custom Servers", count: stats.custom },
  ];

  return (
    <div className="flex h-full min-h-0">
      {/* Left Filter Sidebar */}
      <aside className="w-60 shrink-0 bg-[#111110] border-r border-[#22221f] p-4 flex flex-col justify-between">
        <div>
          <div className="text-[11px] font-semibold tracking-wider uppercase text-[#7d7b73] mb-3 px-2">
            Filters
          </div>
          <div className="space-y-1">
            {filterButtons.map((btn) => {
              const active = filter === btn.id;
              return (
                <button
                  key={btn.id}
                  onClick={() => setFilter(btn.id)}
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                    active
                      ? "bg-[#262317] text-[#f0cd66] border border-[#e5c158]/30"
                      : "text-[#b6b4aa] hover:bg-[#1a1a17] hover:text-[#ecebe4] border border-transparent"
                  }`}
                >
                  <span>{btn.label}</span>
                  <span
                    className={`text-[11px] font-mono ${
                      active ? "text-[#e5c158]" : "text-[#75736b]"
                    }`}
                  >
                    {btn.count}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="mt-6 pt-5 border-t border-[#22221f] space-y-3 px-1">
            <label className="flex items-center gap-2 text-xs text-[#a5a399] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={showTechnicalDetails}
                onChange={(e) => onToggleTechnicalDetails(e.target.checked)}
                className="accent-[#e5c158] rounded"
              />
              <span>Show technical details</span>
            </label>

            <button
              onClick={() => setShowCustomModal(true)}
              className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-[#1a1a17] hover:bg-[#24231e] border border-[#2d2c27] text-xs font-medium text-[#ecebe4] transition-colors cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5 text-[#e5c158]" />
              <span>Add Custom Server</span>
            </button>
          </div>
        </div>

        {/* System Footer */}
        <div className="pt-4 border-t border-[#22221f] text-[11px] text-[#7c7a72] space-y-1 px-1">
          <div className="font-semibold text-[#b8b6ac]">Tonic 0.1.0</div>
          <div>{system?.osName || "Windows"}</div>
          {system?.gpus.map((g, i) => (
            <div key={i} className="truncate text-[#9c9a90]" title={g.name}>
              {g.name}
            </div>
          ))}
        </div>
      </aside>

      {/* Main Catalog Area */}
      <main className="flex-1 overflow-y-auto p-6">
        <div className="max-w-6xl mx-auto">
          <div className="flex items-start justify-between gap-4 mb-6">
            <div>
              <h1 className="text-xl font-semibold text-[#f4f3ec] tracking-tight">
                Inference Backends
              </h1>
              <p className="text-xs text-[#8e8c83] mt-1">
                Install official upstream server binaries straight from GitHub
                Releases, or register your own local servers.
              </p>
            </div>
            <button
              onClick={onRefresh}
              disabled={loading}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#181816] hover:bg-[#22221e] border border-[#2b2a25] text-xs text-[#d8d6cc] transition-colors cursor-pointer disabled:opacity-50"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`}
              />
              <span>Check Releases</span>
            </button>
          </div>

          {groupedCatalog.map(([category, cards]) => (
            <section key={category} className="mb-9">
              <div className="mb-3">
                <h2 className="text-sm font-semibold text-[#ecebe4]">
                  {CATEGORY_META[category]?.title ?? category}
                </h2>
                <p className="text-xs text-[#7e7c74]">
                  {CATEGORY_META[category]?.subtitle ?? ""}
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4 items-start">
                {cards.map((card) => (
                  <div
                    key={card.id}
                    className="rounded-xl bg-[#151513] border border-[#252521] p-4 flex flex-col gap-4"
                  >
                    {renderBanner(card)}

                    <div className="divide-y divide-[#232320] space-y-4">
                      {card.variants.map((variant, idx) => {
                        const dlKey = `backend:${card.id}:${variant.id}`;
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
                        const isRecommended =
                          primaryGpuVendor &&
                          variant.recommendedVendor === primaryGpuVendor;

                        return (
                          <div
                            key={variant.id}
                            className={idx > 0 ? "pt-4" : ""}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <div className="flex items-center gap-2 flex-wrap">
                                <span className="text-sm font-semibold text-[#f1f0e8]">
                                  {variant.label}
                                </span>
                                {isRecommended && !variant.installed && (
                                  <span className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded bg-[#e5c158]/15 text-[#f0cd66] border border-[#e5c158]/30">
                                    <Sparkles className="w-2.5 h-2.5" />
                                    Fits GPU
                                  </span>
                                )}
                              </div>
                              {variant.installed && (
                                <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-400">
                                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                                  {variant.externalDetected
                                    ? "Detected"
                                    : "Installed"}
                                </span>
                              )}
                            </div>

                            {/* Metadata badges row */}
                            <div className="flex items-center flex-wrap gap-2 mt-1.5 text-[11px] text-[#9b998f]">
                              <span className="px-1.5 py-0.5 rounded bg-[#1f1f1c] border border-[#2c2b26] font-mono text-[10px] text-[#c8c6bc]">
                                {variant.runtimeKind}
                              </span>
                              <button
                                onClick={() =>
                                  openUrl(
                                    card.releaseUrl ??
                                      `https://github.com/${card.repo}/releases`
                                  )
                                }
                                className="inline-flex items-center gap-1 hover:text-[#f0cd66] transition-colors cursor-pointer"
                              >
                                <span>{card.repo.split("/")[0]}</span>
                                <ExternalLink className="w-2.5 h-2.5" />
                              </button>
                              <span className="font-mono text-[#c5c3b9]">
                                {variant.installedVersion ??
                                  variant.latestVersion ??
                                  "—"}
                              </span>
                              {variant.updateAvailable &&
                                variant.latestVersion && (
                                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
                                    → {variant.latestVersion}
                                  </span>
                                )}
                            </div>

                            <p className="text-xs text-[#918f86] mt-2 leading-relaxed">
                              {variant.description}
                            </p>

                            <div className="text-[11px] text-[#6d6b64] mt-1.5 flex items-center flex-wrap gap-2">
                              <span>Upstream · License: {card.license}</span>
                              {variant.assetSize && (
                                <span>· {formatBytes(variant.assetSize)}</span>
                              )}
                            </div>

                            {showTechnicalDetails && (
                              <div className="mt-2 p-2 rounded-lg bg-[#10100f] border border-[#22221e] text-[10px] font-mono text-[#8b8980] space-y-1 break-all">
                                <div>
                                  Asset: {variant.assetName ?? "Not in latest release"}
                                </div>
                                {variant.companionAssetName && (
                                  <div>
                                    Runtime: {variant.companionAssetName}
                                  </div>
                                )}
                                {variant.executablePath && (
                                  <div className="text-emerald-400/80">
                                    Bin: {variant.executablePath}
                                  </div>
                                )}
                              </div>
                            )}

                            {/* Inline Download Progress */}
                            {isBusy && (
                              <div className="mt-3">
                                <div className="h-1.5 w-full bg-[#242420] rounded-full overflow-hidden">
                                  <div
                                    className="h-full bg-[#e5c158] transition-all"
                                    style={{ width: `${pct}%` }}
                                  />
                                </div>
                                <div className="flex justify-between text-[10px] text-[#9b998f] mt-1">
                                  <span>
                                    {dl.status === "extracting"
                                      ? "Extracting..."
                                      : `Downloading ${pct}%`}
                                  </span>
                                  <span>
                                    {formatBytes(dl.downloadedBytes)} /{" "}
                                    {formatBytes(dl.totalBytes)}
                                  </span>
                                </div>
                              </div>
                            )}

                            {/* Action Buttons */}
                            <div className="flex items-center gap-2 mt-3">
                              {variant.installed ? (
                                <>
                                  {variant.updateAvailable && (
                                    <button
                                      onClick={() =>
                                        onInstallVariant(card.id, variant.id)
                                      }
                                      disabled={Boolean(isBusy)}
                                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#e5c158] hover:bg-[#efd073] text-[#121210] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50"
                                    >
                                      <Download className="w-3.5 h-3.5" />
                                      <span>Update</span>
                                    </button>
                                  )}
                                  {!variant.externalDetected && (
                                    <button
                                      onClick={() =>
                                        onUninstallVariant(card.id, variant.id)
                                      }
                                      disabled={Boolean(isBusy)}
                                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1d1d1a] hover:bg-rose-500/15 hover:text-rose-300 hover:border-rose-500/30 border border-[#2c2b26] text-xs text-[#d6d4ca] transition-colors cursor-pointer"
                                    >
                                      <Trash2 className="w-3.5 h-3.5" />
                                      <span>Uninstall</span>
                                    </button>
                                  )}
                                  {variant.externalDetected && (
                                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#1b1b18] border border-[#292824] text-xs text-[#a9a79d]">
                                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                                      System PATH
                                    </span>
                                  )}
                                  {variant.installDir && (
                                    <button
                                      onClick={() =>
                                        onOpenFolder(variant.installDir!)
                                      }
                                      className="p-1.5 rounded-lg bg-[#1d1d1a] hover:bg-[#262621] border border-[#2c2b26] text-[#a9a79d] hover:text-[#ecebe4] transition-colors cursor-pointer"
                                      title="Open install folder"
                                    >
                                      <FolderOpen className="w-3.5 h-3.5" />
                                    </button>
                                  )}
                                </>
                              ) : (
                                <button
                                  onClick={() =>
                                    onInstallVariant(card.id, variant.id)
                                  }
                                  disabled={
                                    Boolean(isBusy) || !variant.assetName
                                  }
                                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1f1f1c] hover:bg-[#2a2924] border border-[#32312b] text-xs font-medium text-[#ecebe4] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                                >
                                  <Download className="w-3.5 h-3.5 text-[#e5c158]" />
                                  <span>
                                    {isBusy
                                      ? "Installing..."
                                      : variant.assetName
                                        ? "Install"
                                        : "Unavailable"}
                                  </span>
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          ))}

          {/* Custom Backends Section */}
          {(filter === "all" || filter === "custom") && (
            <section className="mb-8">
              <div className="flex items-center justify-between mb-3">
                <div>
                  <h2 className="text-sm font-semibold text-[#ecebe4]">
                    Custom Servers
                  </h2>
                  <p className="text-xs text-[#7e7c74]">
                    Bring any local HTTP server (ONNX server, Moonshine,
                    Lemonade, Python scripts) and manage it through llama-swap.
                  </p>
                </div>
                <button
                  onClick={() => setShowCustomModal(true)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a1a17] hover:bg-[#24231e] border border-[#2d2c27] text-xs font-medium text-[#ecebe4] cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5 text-[#e5c158]" />
                  <span>Add Custom Server</span>
                </button>
              </div>

              {(backends?.custom.length ?? 0) === 0 ? (
                <div className="rounded-xl border border-dashed border-[#2b2a25] bg-[#131311] p-6 text-center text-xs text-[#7f7d75]">
                  No custom servers registered yet. Add any local executable to
                  wire it into Tonic and{" "}
                  <span className="font-mono text-[#b5b3a8]">llama-swap</span>.
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
                  {backends!.custom.map((cb) => (
                    <div
                      key={cb.id}
                      className="rounded-xl bg-[#151513] border border-[#252521] p-4 flex flex-col justify-between gap-3"
                    >
                      <div>
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-semibold text-[#f1f0e8]">
                            {cb.name}
                          </span>
                          <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-[#23221d] text-[#c7c5bb]">
                            {cb.category}
                          </span>
                        </div>
                        {cb.description && (
                          <p className="text-xs text-[#918f86] mt-1.5">
                            {cb.description}
                          </p>
                        )}
                        <div className="mt-2 p-2 rounded-lg bg-[#10100f] border border-[#22221e] text-[10px] font-mono text-[#8b8980] space-y-1 break-all">
                          <div>{cb.executablePath}</div>
                          <div className="text-[#c8b574]">
                            {cb.argsTemplate}
                          </div>
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          onClick={() => onRemoveCustomBackend(cb.id)}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#1d1d1a] hover:bg-rose-500/15 hover:text-rose-300 border border-[#2c2b26] text-xs text-[#d6d4ca] cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                          <span>Remove</span>
                        </button>
                        <button
                          onClick={() => onOpenFolder(cb.executablePath)}
                          className="p-1.5 rounded-lg bg-[#1d1d1a] hover:bg-[#262621] border border-[#2c2b26] text-[#a9a79d] cursor-pointer"
                        >
                          <FolderOpen className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}
        </div>
      </main>

      {/* Add Custom Backend Modal */}
      {showCustomModal && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-xs flex items-center justify-center z-50 p-4">
          <form
            onSubmit={handleCreateCustom}
            className="w-full max-w-lg rounded-2xl bg-[#161614] border border-[#2d2c27] p-5 shadow-2xl space-y-4"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#f4f3ec]">
                Register Custom Server Binary
              </h3>
              <button
                type="button"
                onClick={() => setShowCustomModal(false)}
                className="text-[#8e8c83] hover:text-[#ecebe4] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-[#9c9a90] mb-1">
                  Display Name
                </label>
                <input
                  required
                  value={customForm.name}
                  onChange={(e) =>
                    setCustomForm((f) => ({ ...f, name: e.target.value }))
                  }
                  placeholder="e.g. ONNX Server"
                  className="w-full px-3 py-2 rounded-lg bg-[#10100f] border border-[#2a2924] text-xs text-[#ecebe4] focus:outline-none focus:border-[#e5c158]"
                />
              </div>
              <div>
                <label className="block text-xs text-[#9c9a90] mb-1">
                  Category
                </label>
                <select
                  value={customForm.category}
                  onChange={(e) =>
                    setCustomForm((f) => ({ ...f, category: e.target.value }))
                  }
                  className="w-full px-3 py-2 rounded-lg bg-[#10100f] border border-[#2a2924] text-xs text-[#ecebe4] focus:outline-none focus:border-[#e5c158]"
                >
                  <option value="llm">Language Model</option>
                  <option value="audio">Audio</option>
                  <option value="image">Image</option>
                </select>
              </div>
            </div>

            <div>
              <label className="block text-xs text-[#9c9a90] mb-1">
                Executable Path
              </label>
              <div className="flex gap-2">
                <input
                  required
                  value={customForm.executablePath}
                  onChange={(e) =>
                    setCustomForm((f) => ({
                      ...f,
                      executablePath: e.target.value,
                    }))
                  }
                  placeholder="C:\path\to\server.exe"
                  className="flex-1 px-3 py-2 rounded-lg bg-[#10100f] border border-[#2a2924] text-xs font-mono text-[#ecebe4] focus:outline-none focus:border-[#e5c158]"
                />
                <button
                  type="button"
                  onClick={handleBrowseCustomExe}
                  className="px-3 py-2 rounded-lg bg-[#22221e] hover:bg-[#2c2b26] text-xs text-[#ecebe4] cursor-pointer"
                >
                  Browse
                </button>
              </div>
            </div>

            <div>
              <label className="block text-xs text-[#9c9a90] mb-1">
                Arguments Template{" "}
                <span className="text-[#6e6c64] font-mono">
                  (use {"{port}"} and {"{model}"})
                </span>
              </label>
              <input
                value={customForm.argsTemplate}
                onChange={(e) =>
                  setCustomForm((f) => ({
                    ...f,
                    argsTemplate: e.target.value,
                  }))
                }
                className="w-full px-3 py-2 rounded-lg bg-[#10100f] border border-[#2a2924] text-xs font-mono text-[#ecebe4] focus:outline-none focus:border-[#e5c158]"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-[#9c9a90] mb-1">
                  Health Check Endpoint
                </label>
                <input
                  value={customForm.checkEndpoint}
                  onChange={(e) =>
                    setCustomForm((f) => ({
                      ...f,
                      checkEndpoint: e.target.value,
                    }))
                  }
                  placeholder="/health"
                  className="w-full px-3 py-2 rounded-lg bg-[#10100f] border border-[#2a2924] text-xs font-mono text-[#ecebe4] focus:outline-none focus:border-[#e5c158]"
                />
              </div>
              <div>
                <label className="block text-xs text-[#9c9a90] mb-1">
                  Description
                </label>
                <input
                  value={customForm.description}
                  onChange={(e) =>
                    setCustomForm((f) => ({
                      ...f,
                      description: e.target.value,
                    }))
                  }
                  placeholder="Optional note"
                  className="w-full px-3 py-2 rounded-lg bg-[#10100f] border border-[#2a2924] text-xs text-[#ecebe4] focus:outline-none focus:border-[#e5c158]"
                />
              </div>
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowCustomModal(false)}
                className="px-3.5 py-2 rounded-lg bg-[#1d1d1a] text-xs text-[#b7b5ab] hover:text-[#ecebe4] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-lg bg-[#e5c158] hover:bg-[#efd073] text-[#111110] text-xs font-semibold cursor-pointer"
              >
                Save Server
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
