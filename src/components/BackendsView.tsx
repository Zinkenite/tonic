import React, { useMemo, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ExternalLink,
  FolderOpen,
  HardDrive,
  Info,
  LayoutGrid,
  List,
  Pencil,
  Plus,
  RefreshCw,
  Scale,
  Search,
  Sparkles,
  Star,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { ConfirmDialog } from "./ConfirmDialog";
import { Select } from "./Select";
import {
  formatBytes,
  formatEta,
  formatSpeed,
  type BackendCardView,
  type BackendVariantView,
  type BackendsPayload,
  type CustomBackend,
  type SystemSnapshot,
  type TrackedDownload,
} from "../types";

interface BackendsViewProps {
  preferredVariants: Record<string,string>;
  onDefault: (backend: string, variant: string) => void;
  onProbe: (backend: string, variant: string) => void;
  onSetupBasaltRuntime?: () => Promise<void>;
  backends: BackendsPayload | null;
  loading: boolean;
  system: SystemSnapshot | null;
  downloads: Record<string, TrackedDownload>;
  showTechnicalDetails: boolean;
  onToggleTechnicalDetails: (val: boolean) => void;
  onRefresh: () => void;
  onInstallVariant: (backendId: string, variantId: string) => void;
  onUninstallVariant: (backendId: string, variantId: string) => Promise<void>;
  onCancelDownload: (id: string) => void;
  onAddCustomBackend: (backend: CustomBackend) => Promise<void>;
  onRemoveCustomBackend: (backendId: string) => Promise<void>;
  onOpenFolder: (path: string) => void;
}

type BackendFilter = "all" | "installed" | "available" | "updates" | "custom";
type CategoryFilter = "all" | "router" | "llm" | "tts" | "stt" | "image";
type SortMode = "recommended" | "name" | "variants";

const CATEGORY_META: Record<
  string,
  { title: string; subtitle: string; order: number }
> = {
  router: {
    title: "MODEL ROUTER (CORE)",
    subtitle:
      "Required unified OpenAI/Anthropic proxy and on-demand hot-swapper powering Tonic.",
    order: 0,
  },
  llm: {
    title: "LLMS & TEXT",
    subtitle: "Chat, completion, embedding, vision, and reranking engines.",
    order: 1,
  },
  tts: {
    title: "TEXT-TO-SPEECH & AUDIO",
    subtitle:
      "Neural voice synthesis, voice cloning, and unified local audio runtimes.",
    order: 2,
  },
  stt: {
    title: "SPEECH-TO-TEXT",
    subtitle: "High-speed local speech recognition and transcription engines.",
    order: 3,
  },
  audio: {
    title: "AUDIO & SPEECH",
    subtitle: "General audio and speech runtimes.",
    order: 4,
  },
  image: {
    title: "IMAGE GENERATION",
    subtitle: "Native local diffusion and image synthesis runtimes.",
    order: 5,
  },
};

const EMPTY_CUSTOM_FORM = {
  id: "",
  name: "",
  category: "llm",
  executablePath: "",
  argsTemplate: "--port {port} --model {model}",
  checkEndpoint: "/health",
  supportedExtensions: ".onnx, .gguf",
  description: "",
};

export const BackendsView: React.FC<BackendsViewProps> = ({
  backends,
  loading,
  system,
  downloads,
  showTechnicalDetails,
  onToggleTechnicalDetails,
  onRefresh, preferredVariants, onDefault, onProbe, onSetupBasaltRuntime,
  onInstallVariant,
  onUninstallVariant,
  onCancelDownload,
  onAddCustomBackend,
  onRemoveCustomBackend,
  onOpenFolder,
}) => {
  const [filter, setFilter] = useState<BackendFilter>("all");
  const [categoryFilter, setCategoryFilter] = useState<CategoryFilter>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [sortBy, setSortBy] = useState<SortMode>("recommended");
  const [viewMode, setViewMode] = useState<"grid" | "list">("grid");
  const [selectedVariants, setSelectedVariants] = useState<
    Record<string, string>
  >({});

  const [showCustomModal, setShowCustomModal] = useState(false);
  const [editingCustomId, setEditingCustomId] = useState<string | null>(null);
  const [customForm, setCustomForm] = useState(EMPTY_CUSTOM_FORM);

  // Confirm dialogs for destructive removals
  const [uninstallTarget, setUninstallTarget] = useState<{
    backendId: string;
    backendName: string;
    variantId: string;
    variantLabel: string;
  } | null>(null);
  const [removeCustomTarget, setRemoveCustomTarget] =
    useState<CustomBackend | null>(null);
  const [confirmBusy, setConfirmBusy] = useState(false);
  const [basaltSetupBusy, setBasaltSetupBusy] = useState(false);

  const primaryGpu = system?.gpus[0] ?? null;
  const primaryGpuVendor = primaryGpu?.vendor ?? null;

  const parseVersionTuple = (
    raw: string | null | undefined
  ): [number, number] | null => {
    if (!raw) return null;
    const match = raw.match(/(\d+)(?:\.(\d+))?/);
    if (!match) return null;
    return [Number(match[1]), Number(match[2] ?? "0")];
  };

  const compareVersionTuple = (
    a: [number, number],
    b: [number, number]
  ): number => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]);

  const extractVariantCudaVersion = (
    variant: BackendVariantView
  ): [number, number] | null => {
    const match = variant.id.toLowerCase().match(/^cuda-(\d+)(?:\.(\d+))?/);
    if (!match) return null;
    return [Number(match[1]), Number(match[2] ?? "0")];
  };

  const getRecommendedVariantId = (card: BackendCardView): string | null => {
    if (!primaryGpuVendor) return null;
    const vendorMatches = card.variants.filter(
      (v) => v.recommendedVendor === primaryGpuVendor
    );
    if (vendorMatches.length === 0) return null;

    const availableMatches = vendorMatches.filter(
      (v) => Boolean(v.assetName) || v.installed
    );
    const candidates =
      availableMatches.length > 0 ? availableMatches : vendorMatches;

    if (candidates.length === 1) return candidates[0].id;

    if (primaryGpuVendor === "NVIDIA") {
      const gpuCuda = parseVersionTuple(primaryGpu?.cudaVersion);
      if (gpuCuda) {
        const versioned = candidates
          .map((v) => ({ variant: v, cuda: extractVariantCudaVersion(v) }))
          .filter(
            (entry): entry is { variant: BackendVariantView; cuda: [number, number] } =>
              entry.cuda !== null
          );

        if (versioned.length > 0) {
          const compatible = versioned.filter(
            (entry) => compareVersionTuple(entry.cuda, gpuCuda) <= 0
          );
          if (compatible.length > 0) {
            compatible.sort((a, b) => compareVersionTuple(b.cuda, a.cuda));
            return compatible[0].variant.id;
          }
          versioned.sort((a, b) => compareVersionTuple(a.cuda, b.cuda));
          return versioned[0].variant.id;
        }
      }
    }

    return candidates[0].id;
  };

  const getOrderedVariants = (card: BackendCardView): BackendVariantView[] => {
    const recId = getRecommendedVariantId(card);
    if (!recId) return card.variants;
    const recVariant = card.variants.find((v) => v.id === recId);
    if (!recVariant) return card.variants;
    return [recVariant, ...card.variants.filter((v) => v.id !== recId)];
  };

  const pickActiveVariant = (card: BackendCardView): BackendVariantView => {
    const ordered = getOrderedVariants(card);
    const manualId = selectedVariants[card.id];
    if (manualId) {
      const found = ordered.find((v) => v.id === manualId);
      if (found) return found;
    }
    if (filter === "updates") {
      const upd = ordered.find((v) => v.updateAvailable);
      if (upd) return upd;
    }
    const installed = ordered.find((v) => v.installed);
    if (installed) return installed;
    return ordered[0];
  };

  const stats = useMemo(() => {
    const catalog = backends?.catalog ?? [];
    let totalBackends = catalog.length;
    let installedBackends = 0;
    let availableBackends = 0;
    let updates = 0;

    for (const c of catalog) {
      const instCount = c.variants.filter((v) => v.installed).length;
      if (instCount > 0) installedBackends++;
      else availableBackends++;
      if (c.variants.some((v) => v.updateAvailable)) updates++;
    }

    return {
      totalBackends,
      installedBackends,
      availableBackends,
      updates,
      custom: backends?.custom.length ?? 0,
    };
  }, [backends]);

  const groupedCatalog = useMemo(() => {
    const catalog = backends?.catalog ?? [];
    const groups: Record<string, BackendCardView[]> = {};
    const q = searchQuery.trim().toLowerCase();

    for (const card of catalog) {
      if (categoryFilter !== "all" && card.category !== categoryFilter) {
        continue;
      }
      const hasInstalled = card.variants.some((v) => v.installed);
      const hasUpdate = card.variants.some((v) => v.updateAvailable);

      if (filter === "installed" && !hasInstalled) continue;
      if (filter === "available" && hasInstalled) continue;
      if (filter === "updates" && !hasUpdate) continue;
      if (filter === "custom") continue;

      if (
        q &&
        !card.name.toLowerCase().includes(q) &&
        !card.subtitle.toLowerCase().includes(q) &&
        !card.repo.toLowerCase().includes(q)
      ) {
        continue;
      }

      if (!groups[card.category]) groups[card.category] = [];
      groups[card.category].push(card);
    }

    for (const key of Object.keys(groups)) {
      groups[key].sort((a, b) => {
        if (sortBy === "name") return a.name.localeCompare(b.name);
        if (sortBy === "variants") return b.variants.length - a.variants.length;
        const aInst = a.variants.some((v) => v.installed) ? 2 : 0;
        const bInst = b.variants.some((v) => v.installed) ? 2 : 0;
        const aGpu =
          primaryGpuVendor &&
          a.variants.some((v) => v.recommendedVendor === primaryGpuVendor)
            ? 1
            : 0;
        const bGpu =
          primaryGpuVendor &&
          b.variants.some((v) => v.recommendedVendor === primaryGpuVendor)
            ? 1
            : 0;
        return bInst + bGpu - (aInst + aGpu);
      });
    }

    return Object.entries(groups).sort(
      ([a], [b]) =>
        (CATEGORY_META[a]?.order ?? 99) - (CATEGORY_META[b]?.order ?? 99)
    );
  }, [backends, filter, categoryFilter, searchQuery, sortBy, primaryGpuVendor]);

  const filteredCustom = useMemo(() => {
    const list = backends?.custom ?? [];
    const q = searchQuery.trim().toLowerCase();
    return list.filter((cb) => {
      if (categoryFilter !== "all" && cb.category !== categoryFilter)
        return false;
      if (
        q &&
        !cb.name.toLowerCase().includes(q) &&
        !cb.description.toLowerCase().includes(q) &&
        !cb.executablePath.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [backends, categoryFilter, searchQuery]);

  const openNewCustomModal = () => {
    setEditingCustomId(null);
    setCustomForm(EMPTY_CUSTOM_FORM);
    setShowCustomModal(true);
  };

  const openEditCustomModal = (cb: CustomBackend) => {
    setEditingCustomId(cb.id);
    setCustomForm({
      id: cb.id,
      name: cb.name,
      category: cb.category,
      executablePath: cb.executablePath,
      argsTemplate: cb.argsTemplate,
      checkEndpoint: cb.checkEndpoint,
      supportedExtensions: cb.supportedExtensions.join(", "),
      description: cb.description,
    });
    setShowCustomModal(true);
  };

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

  const handleSaveCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customForm.name.trim() || !customForm.executablePath.trim()) return;
    const id =
      editingCustomId ??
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
    setEditingCustomId(null);
    setCustomForm(EMPTY_CUSTOM_FORM);
  };

  const filterButtons: {
    id: BackendFilter;
    label: string;
    count: number;
    dot?: boolean;
  }[] = [
    { id: "all", label: "All Backends", count: stats.totalBackends },
    {
      id: "installed",
      label: "Installed",
      count: stats.installedBackends,
      dot: stats.installedBackends > 0,
    },
    { id: "available", label: "Available", count: stats.availableBackends },
    { id: "updates", label: "Updates", count: stats.updates },
    { id: "custom", label: "Custom Servers", count: stats.custom },
  ];

  const categoryTabs: { id: CategoryFilter; label: string }[] =
    filter === "custom"
      ? [
          { id: "all", label: "All" },
          { id: "llm", label: "LLMs & Text" },
          { id: "tts", label: "TTS & Audio" },
          { id: "stt", label: "Speech-to-Text" },
          { id: "image", label: "Image Gen" },
        ]
      : [
          { id: "all", label: "All" },
          { id: "router", label: "Router" },
          { id: "llm", label: "LLMs & Text" },
          { id: "tts", label: "TTS & Audio" },
          { id: "stt", label: "Speech-to-Text" },
          { id: "image", label: "Image Gen" },
        ];

  const renderBackendCard = (card: BackendCardView) => {
    const orderedVariants = getOrderedVariants(card);
    const recommendedVariantId = getRecommendedVariantId(card);
    const active = pickActiveVariant(card);
    const installedVariants = orderedVariants.filter((v) => v.installed);
    const dlKey = `backend:${card.id}:${active.id}`;
    const dl = downloads[dlKey];
    const isBusy =
      dl && (dl.status === "downloading" || dl.status === "extracting");
    const pct =
      dl && dl.totalBytes > 0
        ? Math.min(100, Math.round((dl.downloadedBytes / dl.totalBytes) * 100))
        : 0;
    const isRecommended =
      recommendedVariantId !== null && active.id === recommendedVariantId;
    const versionTag = active.installedVersion ?? active.latestVersion ?? "—";
    const isLibraryOrCli = card.category !== "router" && !card.routable;
    const speed = formatSpeed(dl?.speedBps);
    const eta = formatEta(dl?.etaSecs);

    const selectVariant = (variantId: string) => {
      setSelectedVariants((prev) => ({ ...prev, [card.id]: variantId }));
    };

    const installedSummaryBadge = () => {
      if (installedVariants.length === 0) return null;
      if (active.installed) {
        const badgeText = active.externalDetected
          ? "Detected"
          : orderedVariants.length === 1
            ? "Installed"
            : `${active.label} installed`;
        return (
          <span
            title={
              active.externalDetected
                ? "Detected on PATH"
                : `${active.label} installed`
            }
            className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-emerald-500/12 border border-emerald-500/25 text-[11px] font-medium text-emerald-400 max-w-[55%] shrink-0"
          >
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0" />
            <span className="truncate">{badgeText}</span>
          </span>
        );
      }
      // Active variant is NOT installed, but another variant of this card is
      const otherText =
        installedVariants.length === 1
          ? `${installedVariants[0].label} installed`
          : `${installedVariants.length} builds installed`;
      return (
        <span
          title={`Installed build(s): ${installedVariants.map((v) => v.label).join(", ")}`}
          className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#1a2232] border border-[#2b3850] text-[11px] font-medium text-[#aeb8cb] max-w-[55%] shrink-0"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0" />
          <span className="truncate">{otherText}</span>
        </span>
      );
    };

    if (viewMode === "list") {
      return (
        <div
          key={card.id}
          className="rounded-xl bg-[#131822] border border-[#1e2636] hover:border-[#2c384e] transition-colors px-4 py-3.5 flex flex-wrap items-center justify-between gap-4"
        >
          <div className="min-w-0 flex-1 space-y-2">
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="text-sm font-semibold text-[#f3f6fb]">
                {card.name}
              </h3>
              <span className="px-2 py-0.5 rounded-md bg-[#1a2130] border border-[#252f42] font-mono text-[10px] text-[#9aa4b8]">
                {active.runtimeKind}
              </span>
              <span className="px-2 py-0.5 rounded-md bg-[#1a2130] border border-[#252f42] font-mono text-[10px] text-[#c5cfe0]">
                {versionTag}
              </span>
              {isLibraryOrCli && (
                <span
                  title={card.runtimeNote ?? "Not directly routable via llama-swap"}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-amber-500/10 border border-amber-500/25 text-[10px] text-amber-300"
                >
                  <AlertTriangle className="w-2.5 h-2.5" />
                  Not directly routable
                </span>
              )}
              {active.runtimeStatus && (
                <span
                  title={active.runtimeStatus.message}
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10px] ${
                    active.runtimeStatus.level === "ready"
                      ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-300"
                      : "bg-amber-500/10 border-amber-500/25 text-amber-300"
                  }`}
                >
                  {active.runtimeStatus.level === "ready" ? (
                    <CheckCircle2 className="w-2.5 h-2.5" />
                  ) : (
                    <AlertTriangle className="w-2.5 h-2.5" />
                  )}
                  {active.runtimeStatus.level === "ready"
                    ? "GPU ready"
                    : "Check runtime"}
                </span>
              )}
              {installedSummaryBadge()}
              {isRecommended && !active.installed && (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#261e12] border border-[#f5a623]/30 text-[10px] font-medium text-[#f5b038]">
                  <Sparkles className="w-2.5 h-2.5" />
                  Fits GPU
                </span>
              )}
            </div>

            {orderedVariants.length > 1 && (
              <div className="flex items-center flex-wrap gap-1.5">
                {orderedVariants.map((v) => {
                  const isActive = v.id === active.id;
                  return (
                    <button
                      key={v.id}
                      type="button"
                      onClick={() => selectVariant(v.id)}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium border transition-colors cursor-pointer ${
                        isActive
                          ? "bg-[#1e293d] text-[#f3f6fb] border-[#394d70]"
                          : "bg-[#0e131c] text-[#7f8ca4] border-[#1c2434] hover:text-[#d5deed] hover:border-[#2a364d]"
                      }`}
                    >
                      {v.installed && (
                        <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                      )}
                      <span>{v.label}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {active.assetSize && (
              <span className="text-[11px] font-mono text-[#6b768c] mr-1">
                {formatBytes(active.assetSize)}
              </span>
            )}
            {isBusy ? (
              <button
                onClick={() => onCancelDownload(dlKey)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-xs text-rose-300 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                <span>
                  {dl.status === "extracting"
                    ? `Extracting… ${pct}%`
                    : `Cancel (${pct}%)`}
                </span>
              </button>
            ) : active.installed ? (
              <>
                {active.updateAvailable && (
                  <button
                    onClick={() => onInstallVariant(card.id, active.id)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Update</span>
                  </button>
                )}
                {!active.externalDetected && (
                  <button
                    onClick={() =>
                      setUninstallTarget({
                        backendId: card.id,
                        backendName: card.name,
                        variantId: active.id,
                        variantLabel: active.label,
                      })
                    }
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-rose-500/15 hover:text-rose-300 hover:border-rose-500/30 border border-[#253044] text-xs text-[#c5cfe0] cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    <span>Remove</span>
                  </button>
                )}
                {active.installDir && (
                  <button
                    onClick={() => onOpenFolder(active.installDir!)}
                    className="p-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-[#9aa4b8] hover:text-[#f3f6fb] cursor-pointer"
                    title="Open install folder"
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                  </button>
                )}
              </>
            ) : (
              <button
                onClick={() => onInstallVariant(card.id, active.id)}
                disabled={!active.assetName}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2b364a] text-xs font-medium text-[#e6ecf5] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <Download className="w-3.5 h-3.5 text-[#f5b038]" />
                <span>{active.assetName ? "Install" : "Unavailable"}</span>
              </button>
            )}
          </div>
        </div>
      );
    }

    return (
      <div
        key={card.id}
        className="rounded-xl bg-[#131822] border border-[#1e2636] hover:border-[#2c384e] transition-colors p-4 flex flex-col justify-between gap-3.5"
      >
        <div className="space-y-3">
          {/* Card Header */}
          <div>
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-[#f3f6fb] tracking-tight truncate min-w-0">
                {card.name}
              </h3>
              {installedSummaryBadge()}
            </div>
            <p className="text-[11px] text-[#78849b] mt-0.5 line-clamp-1">
              {card.subtitle}
            </p>
          </div>

          {/* Variant Selector Pills (only when multiple variants exist) */}
          {orderedVariants.length > 1 && (
            <div className="flex items-center flex-wrap gap-1.5">
              {orderedVariants.map((v) => {
                const isSelected = v.id === active.id;
                const vDl = downloads[`backend:${card.id}:${v.id}`];
                const vBusy =
                  vDl &&
                  (vDl.status === "downloading" || vDl.status === "extracting");
                return (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => selectVariant(v.id)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-colors cursor-pointer ${
                      isSelected
                        ? "bg-[#1d273b] text-[#f3f6fb] border-[#384c70] shadow-xs"
                        : "bg-[#0e131c] text-[#7e8ba3] border-[#1b2332] hover:text-[#d5deed] hover:border-[#2a364d]"
                    }`}
                  >
                    {vBusy ? (
                      <span className="w-1.5 h-1.5 rounded-full bg-[#f5a623] animate-pulse" />
                    ) : v.installed ? (
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                    ) : null}
                    <span>{v.label}</span>
                  </button>
                );
              })}
            </div>
          )}

          {/* Selected Variant Metadata Chips */}
          <div className="flex items-center flex-wrap gap-1.5">
            <span className="px-2 py-0.5 rounded-md bg-[#1a2130] border border-[#252f42] font-mono text-[11px] text-[#aeb8cb]">
              {active.runtimeKind}
            </span>
            {isRecommended && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#261e12] border border-[#f5a623]/30 text-[10px] font-medium text-[#f5b038]">
                <Sparkles className="w-2.5 h-2.5" />
                Fits GPU
              </span>
            )}
            <button
              onClick={() =>
                openUrl(
                  card.releaseUrl ?? `https://github.com/${card.repo}/releases`
                )
              }
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#1a2130] hover:bg-[#222b3e] border border-[#252f42] font-mono text-[11px] text-[#9aa4b8] hover:text-[#f5b038] transition-colors cursor-pointer"
              title={`Open ${card.repo} releases`}
            >
              <span>{card.repo.split("/")[0]}</span>
              <ExternalLink className="w-2.5 h-2.5 opacity-70" />
            </button>
            <span className="px-2 py-0.5 rounded-md bg-[#1a2130] border border-[#252f42] font-mono text-[11px] text-[#c5cfe0]">
              {versionTag}
            </span>
            {active.updateAvailable && active.latestVersion && (
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
                → {active.latestVersion}
              </span>
            )}
          </div>

          {/* Selected Variant Description */}
          <p className="text-xs text-[#8792a7] leading-relaxed">
            {active.description}
          </p>

          {/* Honest Runtime Capability Note */}
          {card.runtimeNote && (
            <div
              className={`flex items-start gap-2 p-2 rounded-lg border text-[11px] leading-snug ${
                isLibraryOrCli
                  ? "bg-amber-500/8 border-amber-500/25 text-amber-200/90"
                  : "bg-[#0e141f] border-[#1f293b] text-[#9aa4b8]"
              }`}
            >
              {isLibraryOrCli ? (
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
              ) : (
                <Info className="w-3.5 h-3.5 text-sky-400 shrink-0 mt-0.5" />
              )}
              <span>{card.runtimeNote}</span>
            </div>
          )}

          {active.installed && !active.externalDetected && (
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center gap-1.5">
                {card.routable && card.variants.length > 1 && (
                  <button
                    type="button"
                    onClick={() =>
                      onDefault(
                        card.id,
                        preferredVariants[card.id] === active.id
                          ? ""
                          : active.id
                      )
                    }
                    title={
                      preferredVariants[card.id] === active.id
                        ? "Reset to automatic variant selection"
                        : `Pin ${active.label} as the default build for ${card.name}`
                    }
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-medium transition-colors cursor-pointer ${
                      preferredVariants[card.id] === active.id
                        ? "bg-[#261e12] hover:bg-[#312616] border-[#f5a623]/30 text-[#f5b038]"
                        : "bg-[#161d2b] hover:bg-[#1e2738] border-[#243044] hover:border-[#33486b] text-[#c5cfe0] hover:text-[#f3f6fb]"
                    }`}
                  >
                    <Star
                      className={`w-3 h-3 ${
                        preferredVariants[card.id] === active.id
                          ? "fill-[#f5b038] text-[#f5b038]"
                          : "text-[#f5b038]"
                      }`}
                    />
                    <span>
                      {preferredVariants[card.id] === active.id
                        ? "Default · Reset"
                        : "Use as default"}
                    </span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onProbe(card.id, active.id)}
                  title={`Verify ${active.label} executable`}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#161d2b] hover:bg-[#1e2738] border border-[#243044] hover:border-[#33486b] text-[11px] font-medium text-[#c5cfe0] hover:text-[#f3f6fb] transition-colors cursor-pointer"
                >
                  <Terminal className="w-3 h-3 text-[#8b95aa]" />
                  <span>Check executable</span>
                </button>
                {card.id === "basalt-ampere" &&
                  onSetupBasaltRuntime &&
                  active.runtimeStatus?.level !== "ready" && (
                    <button
                      type="button"
                      disabled={basaltSetupBusy}
                      onClick={async () => {
                        setBasaltSetupBusy(true);
                        try {
                          await onSetupBasaltRuntime();
                        } finally {
                          setBasaltSetupBusy(false);
                        }
                      }}
                      title="Install missing CUDA 13 cuBLAS DLLs and run uv sync for the Basalt server .venv"
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] disabled:opacity-60 text-[#0b0e14] text-[11px] font-semibold transition-colors cursor-pointer"
                    >
                      <RefreshCw
                        className={`w-3 h-3 ${basaltSetupBusy ? "animate-spin" : ""}`}
                      />
                      <span>
                        {basaltSetupBusy ? "Setting up…" : "Setup Runtime"}
                      </span>
                    </button>
                  )}
              </div>
              {card.variants.length > 1 && card.autoVariant && (
                <div className="text-[11px] text-[#6d788e]">
                  Auto uses{" "}
                  <span className="font-mono text-[#8f9ab0]">
                    {card.autoVariant}
                  </span>
                </div>
              )}
            </div>
          )}
          {preferredVariants[card.id] &&
            preferredVariants[card.id] !== card.autoVariant && (
              <div className="flex items-start gap-2 p-2 rounded-lg border bg-amber-500/8 border-amber-500/25 text-[11px] leading-snug text-amber-200/90">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                <span>
                  Default{" "}
                  <span className="font-mono">
                    {preferredVariants[card.id]}
                  </span>{" "}
                  is unavailable. Auto uses{" "}
                  <span className="font-mono">
                    {card.autoVariant ?? "no variant"}
                  </span>
                  .
                </span>
              </div>
            )}
          {/* Live Variant Runtime Readiness (e.g. CUDA + cuDNN 9 DLL check) */}
          {active.runtimeStatus && (
            <div
              className={`flex items-start gap-2 p-2 rounded-lg border text-[11px] leading-snug ${
                active.runtimeStatus.level === "ready"
                  ? "bg-emerald-500/8 border-emerald-500/25 text-emerald-200/90"
                  : "bg-amber-500/8 border-amber-500/25 text-amber-200/90"
              }`}
            >
              {active.runtimeStatus.level === "ready" ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
              )}
              <span>{active.runtimeStatus.message}</span>
            </div>
          )}

          {/* Optional Technical Details */}
          {showTechnicalDetails && (
            <div className="p-2.5 rounded-lg bg-[#0d1118] border border-[#1d2534] text-[10px] font-mono text-[#7f8a9f] space-y-1 break-all">
              <div>Asset: {active.assetName ?? "Not in latest release"}</div>
              {active.companionAssetName && (
                <div>Runtime: {active.companionAssetName}</div>
              )}
              {active.executablePath && (
                <div className="text-emerald-400/85">
                  Bin: {active.executablePath}
                </div>
              )}
            </div>
          )}

          {/* Inline Download Progress with Cancel */}
          {isBusy && (
            <div className="pt-0.5 space-y-1.5">
              <div className="h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
                <div
                  className="h-full bg-[#f5a623] transition-all"
                  style={{ width: `${pct}%` }}
                />
              </div>
              <div className="flex items-center justify-between text-[10px] text-[#8b95aa] font-mono">
                <span>
                  {dl.status === "extracting"
                    ? `Extracting… ${pct}%`
                    : `${pct}%${speed ? ` · ${speed}` : ""}${eta ? ` · ${eta}` : ""}`}
                </span>
                <span>
                  {formatBytes(dl.downloadedBytes)} /{" "}
                  {formatBytes(dl.totalBytes)}
                </span>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="pt-3 border-t border-[#1c2433] flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
          <div className="flex items-center gap-2.5 text-[11px] text-[#6d788e] min-w-0">
            <span className="inline-flex items-center gap-1 min-w-0">
              <Scale className="w-3 h-3 opacity-70 shrink-0" />
              <span className="truncate">{card.license}</span>
            </span>
            {active.assetSize && (
              <span className="inline-flex items-center gap-1 font-mono shrink-0">
                <HardDrive className="w-3 h-3 opacity-70 shrink-0" />
                {formatBytes(active.assetSize)}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0 ml-auto">
            {isBusy ? (
              <button
                onClick={() => onCancelDownload(dlKey)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-[11px] font-medium text-rose-300 cursor-pointer"
              >
                <X className="w-3 h-3" />
                <span>Cancel</span>
              </button>
            ) : active.installed ? (
              <>
                {active.updateAvailable && (
                  <button
                    onClick={() => onInstallVariant(card.id, active.id)}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-[11px] font-semibold cursor-pointer"
                  >
                    <Download className="w-3 h-3" />
                    <span>Update</span>
                  </button>
                )}
                {!active.externalDetected && (
                  <button
                    onClick={() =>
                      setUninstallTarget({
                        backendId: card.id,
                        backendName: card.name,
                        variantId: active.id,
                        variantLabel: active.label,
                      })
                    }
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-rose-500/15 hover:text-rose-300 hover:border-rose-500/30 border border-[#253044] text-[11px] text-[#c5cfe0] transition-colors cursor-pointer"
                  >
                    <Trash2 className="w-3 h-3" />
                    <span>Remove</span>
                  </button>
                )}
                {active.externalDetected && (
                  <span className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#171e2b] border border-[#232d40] text-[11px] text-[#9aa4b8]">
                    <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                    PATH
                  </span>
                )}
                {active.installDir && (
                  <button
                    onClick={() => onOpenFolder(active.installDir!)}
                    className="p-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-[#9aa4b8] hover:text-[#f3f6fb] transition-colors cursor-pointer"
                    title="Open install folder"
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                  </button>
                )}
              </>
            ) : (
              <button
                onClick={() => onInstallVariant(card.id, active.id)}
                disabled={!active.assetName}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#242f42] border border-[#2b374c] text-xs font-medium text-[#e6ecf5] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <Download className="w-3 h-3 text-[#f5b038]" />
                <span>
                  {active.assetName
                    ? `Install ${card.variants.length > 1 ? active.label.split(" ")[0] : ""}`.trim()
                    : "Unavailable"}
                </span>
              </button>
            )}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="flex h-full min-h-0 bg-[#0b0e14]">
      {/* Left Filter Sidebar */}
      <aside className="w-60 shrink-0 bg-[#0f131b] border-r border-[#1c2332] p-4 flex flex-col justify-between">
        <div>
          <div className="text-[11px] font-semibold tracking-wider uppercase text-[#667186] mb-3 px-2">
            Filters
          </div>
          <div className="space-y-1">
            {filterButtons.map((btn) => {
              const active = filter === btn.id;
              return (
                <button
                  key={btn.id}
                  onClick={() => {
                    setFilter(btn.id);
                    if (btn.id === "custom" && categoryFilter === "router") {
                      setCategoryFilter("all");
                    }
                  }}
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                    active
                      ? "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/25"
                      : "text-[#9aa4b8] hover:bg-[#161c28] hover:text-[#e6ecf5] border border-transparent"
                  }`}
                >
                  <span>{btn.label}</span>
                  <span className="inline-flex items-center gap-1.5 font-mono text-[11px]">
                    {btn.dot && (
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                    )}
                    <span
                      className={active ? "text-[#f5b038]" : "text-[#687389]"}
                    >
                      {btn.count}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>

          <div className="mt-6 pt-5 border-t border-[#1c2332] px-1">
            <button
              type="button"
              onClick={() => onToggleTechnicalDetails(!showTechnicalDetails)}
              className="w-full flex items-center justify-between text-xs text-[#a3adc2] hover:text-[#e6ecf5] cursor-pointer select-none"
            >
              <span>Show technical details</span>
              <span
                className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center ${
                  showTechnicalDetails ? "bg-[#f5a623]" : "bg-[#242d3e]"
                }`}
              >
                <span
                  className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                    showTechnicalDetails ? "translate-x-4" : "translate-x-0"
                  }`}
                />
              </span>
            </button>
          </div>
        </div>

        {/* System Footer */}
        <div className="pt-4 border-t border-[#1c2332] text-[11px] text-[#667186] space-y-1 px-1">
          <div className="font-semibold text-[#9aa4b8]">Tonic 0.1.0</div>
          <div>{system?.osName || "Windows"}</div>
          {system?.gpus.map((g, i) => (
            <div key={i} className="truncate text-[#838fa4]" title={g.name}>
              {g.name}
            </div>
          ))}
        </div>
      </aside>

      {/* Main Catalog Area */}
      <main className="flex-1 overflow-y-auto p-7">
        <div className="max-w-6xl mx-auto">
          {/* Page Header */}
          <div className="flex flex-wrap items-start justify-between gap-4 mb-5">
            <div>
              <h1 className="text-2xl font-bold text-[#f3f6fb] tracking-tight">
                Backends
              </h1>
              <p className="text-xs text-[#8792a7] mt-1">
                Install and manage local inference engines from GitHub Releases.
                Select a hardware build inside each card.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <div className="px-3 py-1.5 rounded-full bg-[#141a24] border border-[#212a3b] text-xs text-[#8f9ab0] font-medium">
                <span className="text-[#e6ecf5]">
                  {stats.installedBackends}
                </span>{" "}
                Installed ·{" "}
                <span className="text-[#e6ecf5]">{stats.totalBackends}</span>{" "}
                Catalog
              </div>
              <button
                onClick={openNewCustomModal}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs font-medium text-[#e6ecf5] transition-colors cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5 text-[#f5b038]" />
                <span>Add Custom Server</span>
              </button>
              <button
                onClick={onRefresh}
                disabled={loading}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#141a24] hover:bg-[#1c2433] border border-[#222c3e] text-xs text-[#cfd8e8] transition-colors cursor-pointer disabled:opacity-50"
                title="Refresh upstream GitHub Releases"
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`}
                />
                <span>Refresh</span>
              </button>
            </div>
          </div>

          {/* Search + Category Pill Bar + Sort + Grid/List Toggle */}
          <div className="flex flex-wrap items-center justify-between gap-3 mb-7">
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex items-center gap-1 bg-[#111620] border border-[#1e2636] rounded-xl p-1">
                {categoryTabs.map((tab) => {
                  const active = categoryFilter === tab.id;
                  return (
                    <button
                      key={tab.id}
                      onClick={() => setCategoryFilter(tab.id)}
                      className={`px-3 py-1 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                        active
                          ? "bg-[#222b3c] text-[#f3f6fb] shadow-xs"
                          : "text-[#848fa4] hover:text-[#e6ecf5]"
                      }`}
                    >
                      {tab.label}
                    </button>
                  );
                })}
              </div>

              <div className="relative w-52">
                <Search className="w-3.5 h-3.5 text-[#687389] absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Filter backends..."
                  className="w-full pl-8 pr-7 py-1.5 rounded-lg bg-[#111620] border border-[#1e2636] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#384c70]"
                />
                {searchQuery && (
                  <button
                    onClick={() => setSearchQuery("")}
                    className="absolute right-2 top-1/2 -translate-y-1/2 text-[#687389] hover:text-[#e6ecf5] cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                )}
              </div>
            </div>

            <div className="flex items-center gap-2">
              {filter !== "custom" && (
                <Select
                  value={sortBy}
                  onChange={(v) => setSortBy(v as SortMode)}
                  prefix="Sort by:"
                  size="sm"
                  align="right"
                  className="w-[185px]"
                  options={[
                    { value: "recommended", label: "Recommended" },
                    { value: "name", label: "Name (A–Z)" },
                    { value: "variants", label: "Most Builds" },
                  ]}
                />
              )}

              <div className="inline-flex items-center bg-[#121721] border border-[#1e2636] rounded-lg p-0.5">
                <button
                  onClick={() => setViewMode("grid")}
                  className={`p-1.5 rounded-md transition-colors cursor-pointer ${
                    viewMode === "grid"
                      ? "bg-[#222b3c] text-[#f3f6fb]"
                      : "text-[#7c879c] hover:text-[#e6ecf5]"
                  }`}
                  title="Grid view"
                >
                  <LayoutGrid className="w-3.5 h-3.5" />
                </button>
                <button
                  onClick={() => setViewMode("list")}
                  className={`p-1.5 rounded-md transition-colors cursor-pointer ${
                    viewMode === "list"
                      ? "bg-[#222b3c] text-[#f3f6fb]"
                      : "text-[#7c879c] hover:text-[#e6ecf5]"
                  }`}
                  title="List view"
                >
                  <List className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>

          {/* Backend Category Sections */}
          {groupedCatalog.map(([category, cards]) => {
            const installedInGroup = cards.filter((c) =>
              c.variants.some((v) => v.installed)
            ).length;
            const meta = CATEGORY_META[category];

            return (
              <section key={category} className="mb-9">
                <div className="flex items-end justify-between gap-4 mb-3.5">
                  <div>
                    <h2 className="text-xs font-bold tracking-wider uppercase text-[#c7d0e2]">
                      {meta?.title ?? category}
                    </h2>
                    <p className="text-xs text-[#737e94] mt-0.5">
                      {meta?.subtitle ?? ""}
                    </p>
                  </div>
                  <span className="px-2.5 py-1 rounded-full bg-[#131822] border border-[#1f2838] text-[11px] text-[#8b95aa] shrink-0">
                    {installedInGroup > 0
                      ? `${installedInGroup} of ${cards.length} installed`
                      : `${cards.length} engine${cards.length === 1 ? "" : "s"}`}
                  </span>
                </div>

                <div
                  className={
                    viewMode === "grid"
                      ? "grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4"
                      : "space-y-2.5"
                  }
                >
                  {cards.map(renderBackendCard)}
                </div>
              </section>
            );
          })}

          {filter !== "custom" && groupedCatalog.length === 0 && (
            <div className="rounded-xl border border-dashed border-[#242e40] bg-[#10141d] p-8 text-center text-xs text-[#737e94] mb-8">
              No backends match the current filter criteria.
            </div>
          )}

          {/* Custom Backends Section */}
          {(filter === "all" || filter === "custom") && (
            <section className="mb-8">
              <div className="flex items-end justify-between mb-3.5">
                <div>
                  <h2 className="text-xs font-bold tracking-wider uppercase text-[#c7d0e2]">
                    CUSTOM SERVERS
                  </h2>
                  <p className="text-xs text-[#737e94] mt-0.5">
                    Bring any local HTTP server (ONNX server, Lemonade, Python
                    scripts) and route it through llama-swap.
                  </p>
                </div>
                <span className="px-2.5 py-1 rounded-full bg-[#131822] border border-[#1f2838] text-[11px] text-[#8b95aa] shrink-0">
                  {filteredCustom.length} server
                  {filteredCustom.length === 1 ? "" : "s"}
                </span>
              </div>

              {filteredCustom.length === 0 ? (
                <div className="rounded-xl border border-dashed border-[#242e40] bg-[#10141d] p-6 text-center space-y-3">
                  <p className="text-xs text-[#737e94]">
                    {(backends?.custom.length ?? 0) === 0
                      ? "No custom servers registered yet. Add any local executable to wire it into Tonic and llama-swap."
                      : "No custom servers match the current category or search query."}
                  </p>
                  {(backends?.custom.length ?? 0) === 0 && (
                    <button
                      onClick={openNewCustomModal}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#161d29] hover:bg-[#1f2839] border border-[#253044] text-xs font-medium text-[#e6ecf5] cursor-pointer"
                    >
                      <Plus className="w-3.5 h-3.5 text-[#f5b038]" />
                      <span>Add Custom Server</span>
                    </button>
                  )}
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
                  {filteredCustom.map((cb) => (
                    <div
                      key={cb.id}
                      className="rounded-xl bg-[#131822] border border-[#1e2636] p-4 flex flex-col justify-between gap-3"
                    >
                      <div>
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-sm font-semibold text-[#f3f6fb] truncate">
                            {cb.name}
                          </span>
                          <span className="text-[10px] uppercase px-2 py-0.5 rounded-md bg-[#1a2130] border border-[#252f42] text-[#a3adc2] font-mono shrink-0">
                            {cb.category}
                          </span>
                        </div>
                        {cb.description && (
                          <p className="text-xs text-[#8792a7] mt-1.5">
                            {cb.description}
                          </p>
                        )}
                        <div className="mt-2.5 p-2.5 rounded-lg bg-[#0d1118] border border-[#1d2534] text-[10px] font-mono text-[#7f8a9f] space-y-1 break-all">
                          <div>{cb.executablePath}</div>
                          <div className="text-[#f5b038]">
                            {cb.argsTemplate}
                          </div>
                          {cb.supportedExtensions.length > 0 && (
                            <div className="text-[#687389]">
                              Extensions: {cb.supportedExtensions.join(", ")}
                            </div>
                          )}
                        </div>
                      </div>
                      <div className="flex items-center gap-2 pt-2 border-t border-[#1c2433]">
                        <button
                          onClick={() => openEditCustomModal(cb)}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#c5cfe0] cursor-pointer"
                        >
                          <Pencil className="w-3 h-3" />
                          <span>Edit</span>
                        </button>
                        <button
                          onClick={() => setRemoveCustomTarget(cb)}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-rose-500/15 hover:text-rose-300 border border-[#253044] text-xs text-[#c5cfe0] cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                          <span>Remove</span>
                        </button>
                        <button
                          onClick={() => onOpenFolder(cb.executablePath)}
                          className="p-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-[#9aa4b8] cursor-pointer ml-auto"
                          title="Open executable folder"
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

      {/* Add / Edit Custom Backend Modal */}
      {showCustomModal && (
        <div
          className="fixed inset-0 bg-black/75 backdrop-blur-xs flex items-center justify-center z-50 p-4"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setShowCustomModal(false);
          }}
        >
          <form
            onSubmit={handleSaveCustom}
            className="w-full max-w-lg rounded-2xl bg-[#121721] border border-[#242e40] p-5 shadow-2xl space-y-4"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#f3f6fb]">
                {editingCustomId
                  ? "Edit Custom Server Binary"
                  : "Register Custom Server Binary"}
              </h3>
              <button
                type="button"
                onClick={() => setShowCustomModal(false)}
                className="text-[#808ba0] hover:text-[#f3f6fb] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-[#9aa4b8] mb-1">
                  Display Name
                </label>
                <input
                  required
                  value={customForm.name}
                  onChange={(e) =>
                    setCustomForm((f) => ({ ...f, name: e.target.value }))
                  }
                  placeholder="e.g. ONNX Server"
                  className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                />
              </div>
              <div>
                <label className="block text-xs text-[#9aa4b8] mb-1">
                  Category
                </label>
                <Select
                  value={customForm.category}
                  onChange={(val) =>
                    setCustomForm((f) => ({ ...f, category: val }))
                  }
                  options={[
                    { value: "llm", label: "LLMs & Text" },
                    { value: "tts", label: "TTS & Audio" },
                    { value: "stt", label: "Speech-to-Text" },
                    { value: "image", label: "Image Gen" },
                  ]}
                />
              </div>
            </div>

            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1">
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
                  className="flex-1 px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                />
                <button
                  type="button"
                  onClick={handleBrowseCustomExe}
                  className="px-3 py-2 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#e6ecf5] cursor-pointer"
                >
                  Browse
                </button>
              </div>
            </div>

            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1">
                Arguments Template{" "}
                <span className="text-[#667186] font-mono">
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
                className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-[#9aa4b8] mb-1">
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
                  className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                />
              </div>
              <div>
                <label className="block text-xs text-[#9aa4b8] mb-1">
                  Supported Extensions
                </label>
                <input
                  value={customForm.supportedExtensions}
                  onChange={(e) =>
                    setCustomForm((f) => ({
                      ...f,
                      supportedExtensions: e.target.value,
                    }))
                  }
                  placeholder=".onnx, .gguf"
                  className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs text-[#9aa4b8] mb-1">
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
                placeholder="Optional note about this server"
                className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
              />
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowCustomModal(false)}
                className="px-3.5 py-2 rounded-lg bg-[#18202e] text-xs text-[#9aa4b8] hover:text-[#f3f6fb] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer"
              >
                {editingCustomId ? "Update Server" : "Save Server"}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Confirm Uninstall Backend Variant */}
      <ConfirmDialog
        open={Boolean(uninstallTarget)}
        title="Remove installed backend?"
        description={
          uninstallTarget ? (
            <>
              This will delete{" "}
              <span className="font-mono text-[#e6ecf5]">
                {uninstallTarget.backendName} ({uninstallTarget.variantLabel})
              </span>{" "}
              from your backends directory. Models assigned exclusively to this
              build will stop loading until reinstalled.
            </>
          ) : null
        }
        confirmLabel="Remove Backend"
        destructive
        busy={confirmBusy}
        onConfirm={async () => {
          if (!uninstallTarget) return;
          setConfirmBusy(true);
          try {
            await onUninstallVariant(
              uninstallTarget.backendId,
              uninstallTarget.variantId
            );
            setUninstallTarget(null);
          } finally {
            setConfirmBusy(false);
          }
        }}
        onCancel={() => setUninstallTarget(null)}
      />

      {/* Confirm Remove Custom Server */}
      <ConfirmDialog
        open={Boolean(removeCustomTarget)}
        title="Remove custom server?"
        description={
          removeCustomTarget ? (
            <>
              Unregister{" "}
              <span className="font-mono text-[#e6ecf5]">
                {removeCustomTarget.name}
              </span>{" "}
              from Tonic? Your local executable file will not be deleted.
            </>
          ) : null
        }
        confirmLabel="Remove Server"
        destructive
        busy={confirmBusy}
        onConfirm={async () => {
          if (!removeCustomTarget) return;
          setConfirmBusy(true);
          try {
            await onRemoveCustomBackend(removeCustomTarget.id);
            setRemoveCustomTarget(null);
          } finally {
            setConfirmBusy(false);
          }
        }}
        onCancel={() => setRemoveCustomTarget(null)}
      />
    </div>
  );
};
