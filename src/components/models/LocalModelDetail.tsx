import React, { useEffect, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronRight,
  Copy,
  FolderOpen,
  Info,
  MessageSquare,
  Play,
  RotateCcw,
  Sparkles,
  Square,
  Star,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../../api";
import {
  budget,
  estimateModelMemory,
  getEffectiveMmprojInfo,
  LLM_FLAG_BACKENDS,
  placedBytes,
} from "../../lib/advisor/memory";
import { plan } from "../../lib/advisor/plan";
import {
  assessModelForHardware,
  describeModelArchitecture,
} from "../../lib/modelAdvisor";
import { AdvisorTools } from "../AdvisorTools";
import { Select } from "../Select";
import {
  buildBenchmarkCacheKey,
  getDropdownSpeedHints,
  readBenchmarkSuite,
  type BenchmarkSuiteResult,
} from "../../lib/advisor/benchmark";
import {
  FIT_BADGE_CLASSES,
  GLOBAL_MODE_LABELS,
  formatCtxShort,
  getFitAssessment,
  modelsWillCoexist,
} from "./modelUtils";
import {
  formatBytes,
  type BackendsPayload,
  type ConcurrencyMode,
  type GpuFitMode,
  type KvCachePreset,
  type LocalModel,
  type ModelConcurrency,
  type ModelOverride,
  type RouterStatus,
  type SystemSnapshot,
} from "../../types";

export type DetailTab = "config" | "details" | "yaml";
export type GpuOffloadUiMode = "auto-fit" | "all" | "cpu" | "manual";

export interface LocalModelFormState {
  formBackend: string;
  formVariant: string;
  slots: string;
  profile: string;
  formCtx: string;
  formGpuOffloadMode: GpuOffloadUiMode;
  formGpuLayers: string;
  formKvCache: "" | KvCachePreset;
  formMmproj: string;
  formTtl: string;
  formConcurrency: ModelConcurrency;
  formPreloadOnStart: boolean;
  formExtraArgs: string;
  formCustomCmd: string;
}

export function deriveGpuOffloadMode(m: LocalModel): GpuOffloadUiMode {
  if (m.gpuLayers === null || m.gpuLayers === undefined) return "auto-fit";
  if (m.gpuLayers === 0) return "cpu";
  if (
    m.gpuLayers >= 99 &&
    (!m.ggufMeta?.blockCount || m.gpuLayers >= m.ggufMeta.blockCount)
  ) {
    return "all";
  }
  return "manual";
}

export function buildFormFromModel(m: LocalModel): LocalModelFormState {
  return {
    formBackend: m.backendId,
    formVariant: m.variantId ?? "",
    slots: m.parallelSlots?.toString() ?? "",
    profile: /edit|dictat|whispr|s1-mini/i.test(m.id)
      ? "edit"
      : /cod(e|ing)/i.test(m.id)
        ? "code"
        : "chat",
    formCtx: m.ctxSize ? String(m.ctxSize) : "",
    formGpuOffloadMode: deriveGpuOffloadMode(m),
    formGpuLayers:
      m.gpuLayers !== null && m.gpuLayers !== undefined
        ? String(m.gpuLayers)
        : "",
    formKvCache: m.kvCachePreset ?? "",
    formMmproj:
      m.mmprojPath === null || m.mmprojPath === undefined
        ? "__auto__"
        : m.mmprojPath === ""
          ? "__disabled__"
          : m.mmprojPath,
    formTtl:
      m.ttlSecs !== null && m.ttlSecs !== undefined ? String(m.ttlSecs) : "",
    formConcurrency: m.concurrency ?? "auto",
    formPreloadOnStart: Boolean(m.preloadOnStart),
    formExtraArgs: m.extraArgs ?? "",
    formCustomCmd: m.customCmd ?? "",
  };
}

export function computeGpuLayersAndFit(
  mode: GpuOffloadUiMode,
  layers: string,
): { gpuLayers: number | null; gpuFitMode: GpuFitMode } {
  if (mode === "auto-fit") return { gpuLayers: null, gpuFitMode: "auto" };
  if (mode === "all") return { gpuLayers: 99, gpuFitMode: "off" };
  if (mode === "cpu") return { gpuLayers: 0, gpuFitMode: "off" };
  return {
    gpuLayers: layers !== "" ? Number(layers) : null,
    gpuFitMode: layers !== "" ? "off" : "auto",
  };
}

export function isModelFormDirty(
  model: LocalModel | null,
  form: LocalModelFormState,
): boolean {
  if (!model) return false;
  const origCtx = model.ctxSize ? String(model.ctxSize) : "";
  const origNgl =
    model.gpuLayers !== null && model.gpuLayers !== undefined
      ? String(model.gpuLayers)
      : "";
  const origTtl =
    model.ttlSecs !== null && model.ttlSecs !== undefined
      ? String(model.ttlSecs)
      : "";
  const origMmproj =
    model.mmprojPath === null || model.mmprojPath === undefined
      ? "__auto__"
      : model.mmprojPath === ""
        ? "__disabled__"
        : model.mmprojPath;
  const nextGpu = computeGpuLayersAndFit(
    form.formGpuOffloadMode,
    form.formGpuLayers,
  );
  const nextNgl = nextGpu.gpuLayers !== null ? String(nextGpu.gpuLayers) : "";
  return (
    form.formBackend !== model.backendId ||
    form.formVariant !== (model.variantId ?? "") ||
    form.slots !== (model.parallelSlots?.toString() ?? "") ||
    form.formCtx !== origCtx ||
    nextNgl !== origNgl ||
    form.formKvCache !== (model.kvCachePreset ?? "") ||
    form.formMmproj !== origMmproj ||
    form.formTtl !== origTtl ||
    form.formConcurrency !== (model.concurrency ?? "auto") ||
    form.formPreloadOnStart !== Boolean(model.preloadOnStart) ||
    form.formExtraArgs !== (model.extraArgs ?? "") ||
    form.formCustomCmd.trim() !== (model.customCmd ?? "").trim()
  );
}

interface LocalModelDetailProps {
  isActive?: boolean;
  model: LocalModel;
  localModels: LocalModel[];
  backends: BackendsPayload | null;
  routerStatus: RouterStatus | null;
  system: SystemSnapshot | null;
  runningSet: Set<string>;
  concurrencyMode: ConcurrencyMode;
  form: LocalModelFormState;
  setForm: React.Dispatch<React.SetStateAction<LocalModelFormState>>;
  isDirty: boolean;
  savingConfig: boolean;
  isModelBusy: boolean;
  detailTab: DetailTab;
  onChangeDetailTab: (tab: DetailTab) => void;
  yamlPreview: string;
  onSaveConfig: () => Promise<void>;
  onResetForm: () => void;
  onToggleFavorite: (m: LocalModel) => Promise<void>;
  onLoadModel: (modelId: string) => Promise<void>;
  onUnloadModel: (modelId: string) => Promise<void>;
  onRequestDelete: (m: LocalModel) => void;
  onOpenFolder: (path: string) => void;
  onGoToBackends: () => void;
  onChatWithModel?: (modelId: string) => void;
  availableBackendOptions: { id: string; name: string; variants: string[] }[];
  onSaveOverride?: (ov: ModelOverride) => Promise<void>;
}

export const LocalModelDetail: React.FC<LocalModelDetailProps> = ({
  isActive = true,
  model,
  localModels,
  backends,
  routerStatus,
  system,
  runningSet,
  concurrencyMode,
  form,
  setForm,
  isDirty,
  savingConfig,
  isModelBusy,
  detailTab,
  onChangeDetailTab,
  yamlPreview,
  onSaveConfig,
  onResetForm,
  onToggleFavorite,
  onLoadModel,
  onUnloadModel,
  onRequestDelete,
  onOpenFolder,
  onGoToBackends,
  onChatWithModel,
  availableBackendOptions,
}) => {
  const [cliOpen, setCliOpen] = useState(
    Boolean(form.formExtraArgs.trim() || form.formCustomCmd.trim()),
  );
  const [benchmarkSuite, setBenchmarkSuite] =
    useState<BenchmarkSuiteResult | null>(null);
  const [idCopied, setIdCopied] = useState(false);
  const [yamlCopied, setYamlCopied] = useState(false);

  useEffect(() => {
    setBenchmarkSuite(null);
  }, [model.id, form.formBackend]);

  const speedHints = getDropdownSpeedHints(
    LLM_FLAG_BACKENDS.has(form.formBackend) && !form.formCustomCmd.trim()
      ? benchmarkSuite
      : null,
  );

  const patch = (next: Partial<LocalModelFormState>) =>
    setForm((prev) => ({ ...prev, ...next }));

  const isRunning = runningSet.has(model.id);
  const selectedState = routerStatus?.runningModelStates?.find(
    (m) => m.id === model.id,
  )?.state;
  const selectedArch = describeModelArchitecture(model.ggufMeta);
  const tensorLayout = model.ggufMeta?.tensors;

  const supportsLlmFlags = LLM_FLAG_BACKENDS.has(form.formBackend);
  const selectedBackendMeta = backends?.catalog.find(
    (c) => c.id === form.formBackend,
  );
  const selectedBackendVariants =
    availableBackendOptions.find((b) => b.id === form.formBackend)?.variants ??
    [];
  const selectedVariantMeta = form.formVariant
    ? selectedBackendMeta?.variants.find((v) => v.id === form.formVariant)
    : selectedBackendMeta?.variants.find(
        (v) => v.id === selectedBackendMeta.autoVariant,
      );
  const effectiveBackendNote =
    selectedBackendMeta?.runtimeNote ??
    (form.formBackend === model.backendId ? model.backendNote : null);
  const activeVariantCliCaps = selectedVariantMeta?.cliCaps ?? null;
  const activeVariantRuntimeStatus = selectedVariantMeta?.runtimeStatus ?? null;
  const supportsFitFlag = Boolean(activeVariantCliCaps?.supportsFit);
  const supportsKvQuantFlag = activeVariantCliCaps
    ? activeVariantCliCaps.supportsKvQuant
    : true;
  const nativeCtx = model.ggufMeta?.contextLength ?? null;
  const blockCount = model.ggufMeta?.blockCount ?? null;
  const variant = selectedVariantMeta?.id ?? "";
  const draftParsedCtx = Number(form.formCtx) || null;
  const draftModel = {
    ...model,
    backendId: form.formBackend,
    extraArgs: form.formExtraArgs,
  };
  const draftMem = estimateModelMemory(draftModel, {
    ctx: draftParsedCtx,
    slots: Number(form.slots) || 1,
    kvPreset: form.formKvCache,
    mmprojOverride: form.formMmproj,
  });
  const quickAdvice = plan(
    draftModel,
    system,
    form.profile,
    "Balanced",
    activeVariantCliCaps,
    variant,
    form.formMmproj,
  );
  const cpuDraft =
    /(?:^|\s)(?:-dev|--device)[=\s]+none(?:\s|$)/.test(form.formExtraArgs) ||
    form.formGpuOffloadMode === "cpu" ||
    variant.startsWith("cpu") ||
    (form.formGpuOffloadMode === "manual" && form.formGpuLayers === "0");
  const live = budget(system, cpuDraft);
  const totalVramBytes = live.gpu;
  const targetCtx = quickAdvice.ctx ?? 8192;
  const targetSlots = quickAdvice.slots ?? 1;
  const profileRecommendedKv = quickAdvice.kvPreset ?? "";
  const tight = quickAdvice.tight ?? false;
  const draftExceedsNativeCtx =
    nativeCtx !== null && draftParsedCtx !== null && draftParsedCtx > nativeCtx;

  const showMmprojControl =
    supportsLlmFlags &&
    !form.formCustomCmd.trim() &&
    (model.task === "vision" ||
      model.availableMmprojFiles.length > 0 ||
      Boolean(model.detectedMmprojPath) ||
      (form.formMmproj !== "__auto__" && form.formMmproj !== "__disabled__"));
  const effectiveMmproj = getEffectiveMmprojInfo(model, form.formMmproj);

  const duplicateFlags =
    /(?:^|\s)(?:-fit|--n-gpu-layers|-np|--parallel|-c|--ctx-size|-ngl|--gpu-layers|--fit|-fa|--flash-attn|-ctk|--cache-type-k|-ctv|--cache-type-v|--mmproj)(?:=|\s|$)/.test(
      form.formExtraArgs,
    );
  const cacheConflict =
    supportsLlmFlags &&
    !form.formCustomCmd.trim() &&
    Boolean(form.formKvCache) &&
    /(?:^|\s)(?:-fa|--flash-attn)(?:=|\s+)off(?:\s|$)/.test(form.formExtraArgs);
  const invalidSlots =
    supportsLlmFlags &&
    form.slots !== "" &&
    (!Number.isInteger(Number(form.slots)) ||
      Number(form.slots) < 1 ||
      Number(form.slots) > 4294967295);

  // Auto-open CLI Overrides when switching to a model that has CLI overrides set
  useEffect(() => {
    setCliOpen(Boolean(model.extraArgs?.trim() || model.customCmd?.trim()));
  }, [model.id, model.extraArgs, model.customCmd]);

  useEffect(() => {
    if (cacheConflict || duplicateFlags) {
      setCliOpen(true);
    }
  }, [cacheConflict, duplicateFlags]);

  const preloadConflicts = form.formPreloadOnStart
    ? localModels.filter((other) => {
        if (other.id === model.id || !other.routable || !other.preloadOnStart) {
          return false;
        }
        return !modelsWillCoexist(
          { ...model, concurrency: form.formConcurrency },
          other,
          concurrencyMode,
        );
      })
    : [];

  const hasAnyOverride = Boolean(
    form.formVariant ||
      form.slots ||
      form.formCtx ||
      form.formGpuOffloadMode !== "auto-fit" ||
      form.formKvCache ||
      form.formMmproj !== "__auto__" ||
      form.formTtl.trim() !== "" ||
      form.formConcurrency !== "auto" ||
      form.formPreloadOnStart ||
      form.formExtraArgs.trim() !== "" ||
      form.formCustomCmd.trim() !== "",
  );

  const cliOverrideCount = [
    form.formExtraArgs.trim() !== "",
    form.formCustomCmd.trim() !== "",
  ].filter(Boolean).length;

  // Ctrl+S shortcut to save unsaved changes (only when Models tab is active)
  useEffect(() => {
    if (!isActive) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        (e.ctrlKey || e.metaKey) &&
        e.key.toLowerCase() === "s" &&
        isDirty &&
        !savingConfig &&
        !invalidSlots &&
        !cacheConflict
      ) {
        e.preventDefault();
        onSaveConfig();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isActive, isDirty, savingConfig, invalidSlots, cacheConflict, onSaveConfig]);

  // Header hardware fit summary (for saved model)
  const headerFit = (() => {
    const mem = estimateModelMemory(model);
    const coexistingBytes = isRunning
      ? 0
      : localModels
          .filter(
            (other) =>
              other.id !== model.id &&
              runningSet.has(other.id) &&
              modelsWillCoexist(model, other, concurrencyMode),
          )
          .reduce(
            (sum, other) => sum + estimateModelMemory(other).totalBytes,
            0,
          );
    const parts = [
      `Weights ${formatBytes(mem.weightsBytes)}`,
      ...(mem.kvBytes > 0
        ? [
            `KV ${formatBytes(mem.kvBytes)} @ ${mem.effectiveCtx.toLocaleString()} ctx`,
          ]
        : []),
      ...(mem.mmprojBytes > 0 ? [`Vision ${formatBytes(mem.mmprojBytes)}`] : []),
    ];
    return LLM_FLAG_BACKENDS.has(model.backendId)
      ? assessModelForHardware({
          cpuOnly: model.gpuLayers === 0 || model.variantId === "cpu",
          sizeBytes: model.sizeBytes,
          totalMemoryBytes: mem.totalBytes,
          coexistingRunningBytes: coexistingBytes,
          quantization: model.quantization,
          ggufMeta: model.ggufMeta,
          mmprojBytes: mem.mmprojBytes,
          system,
          detailSuffix: parts.join(" + "),
        })
      : getFitAssessment(model.sizeBytes, system, coexistingBytes, {
          precomputedTotalBytes: mem.totalBytes,
          detailSuffix: parts.join(" + "),
        });
  })();

  const activeBenchmark =
    LLM_FLAG_BACKENDS.has(form.formBackend) && !form.formCustomCmd.trim()
      ? (benchmarkSuite ??
        (form.formBackend === "llama.cpp" && variant
          ? readBenchmarkSuite(
              buildBenchmarkCacheKey({
                ctx: draftParsedCtx ?? quickAdvice.ctx,
                filePath: model.filePath,
                sizeBytes: model.sizeBytes,
                variant,
                version: selectedVariantMeta?.installedVersion ?? "",
                cpuName: system?.cpuName,
                gpuName: quickAdvice.hw.device?.name,
                threads: system?.physicalCores ?? 0,
              }),
            )
          : null))
      : null;

  const headerFitLabel = headerFit
    ? activeBenchmark
      ? `${headerFit.label.replace(/\s*·\s*~[\d.\u2013-]+\s*t\/s$/, "")} · ${activeBenchmark.bestDecode.toFixed(1)} t/s`
      : headerFit.label
    : null;

  const headerFitTitle = headerFit
    ? activeBenchmark
      ? `Benchmarked: ${activeBenchmark.bestDecode.toFixed(1)} t/s @ ${formatCtxShort(activeBenchmark.ctx)} ctx${activeBenchmark.depth > 0 ? ` (${formatCtxShort(activeBenchmark.depth)} depth)` : ""}\n${headerFit.title}`
      : `Estimated hardware fit\n${headerFit.title}`
    : "";

  const handleClearAllOverrides = () => {
    patch({
      formVariant: "",
      slots: "",
      formCtx: "",
      formGpuOffloadMode: "auto-fit",
      formGpuLayers: "",
      formKvCache: "",
      formMmproj: "__auto__",
      formTtl: "",
      formConcurrency: "auto",
      formPreloadOnStart: false,
      formExtraArgs: "",
      formCustomCmd: "",
    });
  };

  const specItems: string[] = [
    model.task === "vision"
      ? "Chat · Vision"
      : model.task.charAt(0).toUpperCase() + model.task.slice(1),
  ];
  if (model.quantization) specItems.push(model.quantization);
  if (selectedArch) {
    if (selectedArch.kindLabel) specItems.push(selectedArch.kindLabel);
    if (selectedArch.activeLabel) specItems.push(selectedArch.activeLabel);
    if (selectedArch.traits.length > 0) {
      specItems.push(...selectedArch.traits);
    }
  }
  if (model.concurrency === "coexist") specItems.push("Pinned");
  if (model.concurrency === "exclusive") specItems.push("Exclusive");
  if (model.preloadOnStart) specItems.push("Preload");

  return (
    <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
      <div className="flex-1 overflow-y-auto p-6">
        <div className="max-w-3xl">
          {/* Header: Clean, Scannable Core Signals */}
          <div className="space-y-2">
            <h1 className="text-lg font-semibold text-[#f3f6fb] break-words leading-snug">
              {model.name}
            </h1>

            <div className="flex items-center flex-wrap gap-2 text-xs">
              {isRunning ? (
                <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-medium">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                  Ready
                </span>
              ) : selectedState ? (
                <span className="px-2 py-0.5 rounded bg-amber-500/12 text-amber-300 border border-amber-500/30 capitalize font-medium">
                  {selectedState}
                </span>
              ) : model.routable ? (
                <span className="px-2 py-0.5 rounded bg-[#171e2b] text-[#9aa4b8] border border-[#232c3d]">
                  Unloaded
                </span>
              ) : model.hasInstalledBackend ? (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/12 text-amber-300 border border-amber-500/30">
                  <AlertTriangle className="w-3 h-3" />
                  Library / CLI only
                </span>
              ) : (
                <button
                  type="button"
                  onClick={onGoToBackends}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30 cursor-pointer hover:bg-amber-500/25 transition-colors"
                >
                  <AlertTriangle className="w-3 h-3" />
                  Install {model.backendId}
                </button>
              )}

              <span className="px-2 py-0.5 rounded bg-[#171e2b] border border-[#232c3d] text-[#aeb8cb] font-mono">
                {model.backendId}
              </span>

              <span className="text-[#9aa4b8] font-mono">
                {formatBytes(model.sizeBytes)}
              </span>

              {headerFit && headerFitLabel && (
                <span
                  title={headerFitTitle}
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[11px] font-medium cursor-help ${FIT_BADGE_CLASSES[headerFit.tone]}`}
                >
                  {!activeBenchmark && (
                    <Sparkles className="w-2.5 h-2.5 shrink-0 opacity-85" />
                  )}
                  <span>{headerFitLabel}</span>
                </span>
              )}
            </div>

            {/* Muted Secondary Spec Strip */}
            <div className="flex items-center flex-wrap gap-x-2 gap-y-0.5 text-[11px] text-[#7c879c]">
              {specItems.map((item, idx) => (
                <React.Fragment key={`${item}-${idx}`}>
                  {idx > 0 && <span className="text-[#3e485c]">·</span>}
                  <span
                    className={
                      item.startsWith("MoE")
                        ? "font-mono text-cyan-300/90"
                        : item === "Preload"
                          ? "text-[#f5b038]"
                          : item === "Pinned"
                            ? "text-sky-300"
                            : item === "Exclusive"
                              ? "text-violet-300"
                              : ""
                    }
                  >
                    {item}
                  </span>
                </React.Fragment>
              ))}
            </div>
          </div>

          {/* Primary Actions Bar with Clear Visual Grouping */}
          <div className="flex items-center flex-wrap gap-2 mt-4">
            {isRunning ? (
              <button
                type="button"
                disabled={isModelBusy}
                onClick={() => onUnloadModel(model.id)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-200 text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50"
              >
                <Square className="w-3 h-3 fill-current" />
                <span>{isModelBusy ? "Unloading…" : "Unload"}</span>
              </button>
            ) : (
              <button
                type="button"
                disabled={isModelBusy || !model.routable}
                title={
                  !model.hasInstalledBackend
                    ? `Install ${model.backendId} in Backends first`
                    : !model.routable
                      ? `${model.backendId} is not directly routable via llama-swap — set a Custom Command below`
                      : "Load model into memory via llama-swap"
                }
                onClick={() => onLoadModel(model.id)}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <Play className="w-3 h-3 fill-current" />
                <span>{isModelBusy ? "Loading…" : "Load"}</span>
              </button>
            )}

            {isModelBusy && !isRunning && (
              <button
                type="button"
                onClick={() => api.cancelModelLoad(model.id)}
                className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-amber-500/12 hover:bg-amber-500/20 border border-amber-500/30 text-xs font-medium text-amber-300 transition-colors cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                <span>Stop waiting</span>
              </button>
            )}

            {onChatWithModel &&
              model.routable &&
              (model.task === "chat" || model.task === "vision") && (
                <button
                  type="button"
                  onClick={() => onChatWithModel(model.id)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#261e12] hover:bg-[#332716] border border-[#f5a623]/35 text-xs font-medium text-[#f5b038] transition-colors cursor-pointer"
                  title="Open a chat with this model"
                >
                  <MessageSquare className="w-3.5 h-3.5" />
                  <span>Chat</span>
                </button>
              )}

            <div className="h-5 w-px bg-[#1f2838] mx-0.5 hidden sm:block" />

            <button
              type="button"
              onClick={() => {
                navigator.clipboard.writeText(model.id);
                setIdCopied(true);
                setTimeout(() => setIdCopied(false), 1500);
              }}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#151c28] hover:bg-[#1d2636] border border-[#222c3e] text-xs text-[#c5cfe0] transition-colors cursor-pointer"
              title="Copy OpenAI API model ID"
            >
              {idCopied ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <Copy className="w-3.5 h-3.5 text-[#8b95aa]" />
              )}
              <span>{idCopied ? "Copied" : "Copy ID"}</span>
            </button>

            <button
              type="button"
              onClick={() => onToggleFavorite(model)}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#151c28] hover:bg-[#1d2636] border border-[#222c3e] text-xs text-[#c5cfe0] transition-colors cursor-pointer"
              title={model.favorite ? "Remove from Favorites" : "Add to Favorites"}
            >
              <Star
                className={`w-3.5 h-3.5 ${
                  model.favorite
                    ? "text-[#f5a623] fill-[#f5a623]"
                    : "text-[#8b95aa]"
                }`}
              />
              <span>{model.favorite ? "Favorited" : "Favorite"}</span>
            </button>

            <button
              type="button"
              onClick={() => onOpenFolder(model.filePath)}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#151c28] hover:bg-[#1d2636] border border-[#222c3e] text-xs text-[#c5cfe0] transition-colors cursor-pointer"
              title="Reveal model file in Explorer"
            >
              <FolderOpen className="w-3.5 h-3.5 text-[#8b95aa]" />
              <span>Folder</span>
            </button>

            <button
              type="button"
              onClick={() => onRequestDelete(model)}
              className="sm:ml-auto inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-transparent hover:bg-rose-500/15 hover:text-rose-300 border border-[#222c3e] hover:border-rose-500/35 text-xs text-[#8b95aa] transition-colors cursor-pointer"
              title="Move model to Recycle Bin"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Delete</span>
            </button>
          </div>

          {/* Detail Sub-tabs */}
          <div className="flex items-center justify-between gap-4 border-b border-[#1c2332] mt-5">
            <div className="flex items-center gap-5">
              {(
                [
                  { id: "config", label: "Configuration" },
                  { id: "details", label: "Files & Info" },
                  { id: "yaml", label: "Model YAML" },
                ] as { id: DetailTab; label: string }[]
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => onChangeDetailTab(tab.id)}
                  className={`pb-2.5 text-xs font-medium border-b-2 transition-colors cursor-pointer flex items-center gap-1.5 ${
                    detailTab === tab.id
                      ? "border-[#f5a623] text-[#f3f6fb]"
                      : "border-transparent text-[#737e94] hover:text-[#c5cfe0]"
                  }`}
                >
                  <span>{tab.label}</span>
                  {tab.id === "config" && isDirty && (
                    <span
                      className="w-1.5 h-1.5 rounded-full bg-[#f5a623]"
                      title="Unsaved changes"
                    />
                  )}
                </button>
              ))}
            </div>

            {detailTab === "config" && hasAnyOverride && (
              <button
                type="button"
                onClick={handleClearAllOverrides}
                className="mb-2 inline-flex items-center gap-1 text-[11px] text-[#7c879c] hover:text-[#e6ecf5] transition-colors cursor-pointer"
                title="Reset all per-model overrides to defaults in draft"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset overrides</span>
              </button>
            )}
          </div>

          {/* CONFIGURATION TAB */}
          {detailTab === "config" && (
            <div className="mt-5 space-y-6">
              {/* Backend / Variant Advisory Banners */}
              {effectiveBackendNote && (
                <div className="flex items-start gap-2.5 p-3 rounded-xl bg-amber-500/8 border border-amber-500/25 text-xs text-amber-200/90">
                  <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                  <span>{effectiveBackendNote}</span>
                </div>
              )}

              {activeVariantRuntimeStatus && (
                <div
                  className={`flex items-start gap-2.5 p-3 rounded-xl border text-xs ${
                    activeVariantRuntimeStatus.level === "ready"
                      ? "bg-emerald-500/8 border-emerald-500/25 text-emerald-200/90"
                      : "bg-amber-500/8 border-amber-500/25 text-amber-200/90"
                  }`}
                >
                  {activeVariantRuntimeStatus.level === "ready" ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                  ) : (
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                  )}
                  <span>{activeVariantRuntimeStatus.message}</span>
                </div>
              )}

              {/* Quick Setup + Memory Fit + Benchmark Card */}
              {supportsLlmFlags && !form.formCustomCmd.trim() && (
                <section className="rounded-xl border border-[#222c3e] bg-[#101621] p-4 space-y-3 text-xs">
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center gap-2 flex-wrap">
                      <strong className="text-[#f3f6fb]">Quick setup</strong>
                      <Select
                        size="sm"
                        className="w-40"
                        aria-label="Workload profile"
                        value={form.profile}
                        onChange={(v) => patch({ profile: v })}
                        options={[
                          { value: "edit", label: "Dictation & editing" },
                          { value: "chat", label: "General chat" },
                          { value: "code", label: "Coding" },
                          { value: "long", label: "Long context" },
                          { value: "server", label: "Multi-client" },
                        ]}
                      />
                    </div>
                    <button
                      type="button"
                      disabled={
                        duplicateFlags ||
                        !system ||
                        quickAdvice.insufficient ||
                        !selectedVariantMeta?.installed
                      }
                      onClick={() =>
                        patch({
                          formCtx: String(targetCtx),
                          slots: String(targetSlots),
                          formGpuOffloadMode: "auto-fit",
                          formGpuLayers: "",
                          formKvCache: profileRecommendedKv,
                          formConcurrency: tight ? "exclusive" : "auto",
                        })
                      }
                      className="rounded-lg bg-[#f5a623] hover:bg-[#f7b643] px-3 py-1.5 text-xs font-semibold text-[#0b0e14] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                    >
                      Apply to draft
                    </button>
                  </div>

                  {/* Live Memory Fit Meter */}
                  {(() => {
                    const projectedBytes = live.capacity
                      ? placedBytes(
                          draftMem,
                          model.ggufMeta,
                          computeGpuLayersAndFit(
                            form.formGpuOffloadMode,
                            form.formGpuLayers,
                          ).gpuLayers,
                        )
                      : draftMem.totalBytes;
                    const budgetBytes =
                      live.capacity > 0 ? totalVramBytes : live.ram;
                    const budgetLabel =
                      live.capacity > 0
                        ? system && system.gpus.length > 1
                          ? "single GPU budget"
                          : "GPU budget"
                        : "system RAM";
                    const pct =
                      budgetBytes > 0
                        ? Math.min(
                            100,
                            Math.round((projectedBytes / budgetBytes) * 100),
                          )
                        : 0;
                    const overBudget =
                      budgetBytes > 0 && projectedBytes > budgetBytes;
                    const nearBudget =
                      budgetBytes > 0 &&
                      !overBudget &&
                      projectedBytes > budgetBytes * 0.8;
                    const barColor = overBudget
                      ? totalVramBytes > 0 &&
                        system &&
                        projectedBytes <= live.ram + live.gpu
                        ? "bg-amber-400"
                        : "bg-rose-400"
                      : nearBudget
                        ? "bg-amber-400"
                        : "bg-emerald-400";
                    return (
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between flex-wrap gap-x-3 gap-y-0.5 text-[11px]">
                          <span className="text-[#cfd8e8] font-mono">
                            Draft ~{formatBytes(projectedBytes)}
                            {budgetBytes > 0
                              ? ` / ${formatBytes(budgetBytes)} ${budgetLabel}`
                              : ""}
                          </span>
                          <span className="text-[#78849b] font-mono">
                            Weights {formatBytes(draftMem.weightsBytes)} + KV{" "}
                            {formatBytes(draftMem.kvBytes)}
                            {draftMem.mmprojBytes > 0
                              ? ` + Vision ${formatBytes(draftMem.mmprojBytes)}`
                              : ""}
                            {" + "}
                            {formatBytes(draftMem.overheadBytes)} overhead
                            {!draftParsedCtx
                              ? ` (@ ${draftMem.effectiveCtx.toLocaleString()} auto)`
                              : ""}
                            {!draftMem.exactKv ? " est." : ""}
                          </span>
                        </div>
                        {budgetBytes > 0 && (
                          <div className="h-1.5 w-full rounded-full bg-[#1a2230] overflow-hidden">
                            <div
                              className={`h-full rounded-full transition-all ${barColor}`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  <p className="text-[11px] text-[#7c879d]">
                    Applies{" "}
                    <span className="font-mono text-[#b8c2d4]">
                      {targetCtx.toLocaleString()}
                    </span>{" "}
                    ctx ·{" "}
                    <span className="text-[#b8c2d4]">
                      {profileRecommendedKv
                        ? `Flash Attn + ${profileRecommendedKv.toUpperCase()} KV`
                        : "Default KV"}
                    </span>{" "}
                    ·{" "}
                    <span className="text-[#b8c2d4]">
                      {supportsFitFlag ? "Auto-fit GPU" : "Auto GPU"}
                    </span>{" "}
                    · {targetSlots} slot{targetSlots > 1 ? "s" : ""} ·{" "}
                    {tight ? "Exclusive" : "Auto"}
                  </p>

                  <AdvisorTools
                    key={model.filePath + form.formBackend + variant}
                    model={model}
                    backend={form.formBackend}
                    version={selectedVariantMeta?.installedVersion ?? ""}
                    variant={variant}
                    installedVariants={selectedBackendVariants}
                    caps={activeVariantCliCaps}
                    advice={quickAdvice}
                    system={system}
                    draftCtx={draftParsedCtx}
                    formVariant={form.formVariant}
                    setFormVariant={(v) => patch({ formVariant: v })}
                    kvCache={form.formKvCache}
                    setKvCache={(v) => patch({ formKvCache: v })}
                    args={form.formExtraArgs}
                    setArgs={(v) => patch({ formExtraArgs: v })}
                    onSuiteChange={setBenchmarkSuite}
                  />

                  {quickAdvice.mmprojSavingsBytes > 0 && (
                    <p className="text-[11px] text-amber-300/90">
                      Tip: Vision projector uses{" "}
                      <span className="font-mono">
                        {formatBytes(quickAdvice.mmprojSavingsBytes)}
                      </span>{" "}
                      VRAM while layers spill to RAM. Disable Vision Projector
                      below if you only need text chat.
                    </p>
                  )}

                  {duplicateFlags && (
                    <p className="text-[11px] text-amber-300">
                      Additional CLI arguments already set inference flags.
                      Remove duplicates under CLI Overrides before applying a
                      profile.
                    </p>
                  )}
                </section>
              )}

              {/* Section 1: Runtime & Memory (Always Visible) */}
              <section className="space-y-3.5">
                <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                  Runtime &amp; Memory
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      Backend Engine
                    </label>
                    <Select
                      value={form.formBackend}
                      onChange={(val) =>
                        patch({ formBackend: val, formVariant: "" })
                      }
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
                      value={form.formVariant}
                      onChange={(val) => patch({ formVariant: val })}
                      options={[
                        {
                          value: "",
                          label: selectedBackendMeta?.autoVariant
                            ? `Auto · ${selectedBackendMeta.autoVariant}`
                            : "Auto",
                          hint: selectedBackendMeta?.autoVariant
                            ? speedHints.variant[selectedBackendMeta.autoVariant]
                            : undefined,
                        },
                        ...selectedBackendVariants.map((v) => ({
                          value: v,
                          label: v,
                          hint: speedHints.variant[v],
                        })),
                      ]}
                    />
                    {form.formVariant && !selectedVariantMeta?.installed && (
                      <p className="text-[11px] text-amber-300 mt-1">
                        Selected variant is missing — install it or switch to
                        Auto.
                      </p>
                    )}
                  </div>

                  {supportsLlmFlags && (
                    <>
                      <div>
                        <label className="block text-xs text-[#8b95aa] mb-1.5">
                          Context Size
                        </label>
                        <input
                          type="number"
                          value={form.formCtx}
                          onChange={(e) => patch({ formCtx: e.target.value })}
                          placeholder={
                            nativeCtx
                              ? `Auto (native ${nativeCtx.toLocaleString()})`
                              : "Default (model native)"
                          }
                          className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                        />
                        {draftExceedsNativeCtx && nativeCtx && (
                          <p className="text-[11px] text-amber-300 mt-1">
                            Exceeds model native context (
                            {nativeCtx.toLocaleString()}).
                          </p>
                        )}
                      </div>

                      <div>
                        <label className="block text-xs text-[#8b95aa] mb-1.5">
                          GPU Offload
                        </label>
                        <Select
                          value={form.formGpuOffloadMode}
                          onChange={(val) => {
                            const nextMode = val as GpuOffloadUiMode;
                            patch({
                              formGpuOffloadMode: nextMode,
                              formGpuLayers:
                                nextMode === "manual" &&
                                form.formGpuLayers === ""
                                  ? blockCount
                                    ? String(blockCount)
                                    : "32"
                                  : form.formGpuLayers,
                            });
                          }}
                          options={[
                            {
                              value: "auto-fit",
                              label: supportsFitFlag
                                ? "Auto (Fit at load)"
                                : "Auto (Backend default)",
                            },
                            {
                              value: "all",
                              label: blockCount
                                ? `All layers (${blockCount})`
                                : "All layers (99)",
                            },
                            { value: "cpu", label: "CPU only (0)" },
                            { value: "manual", label: "Manual layers…" },
                          ]}
                        />
                        {form.formGpuOffloadMode === "manual" && (
                          <input
                            type="number"
                            min={0}
                            value={form.formGpuLayers}
                            onChange={(e) =>
                              patch({ formGpuLayers: e.target.value })
                            }
                            placeholder={
                              blockCount
                                ? `0–${blockCount} layers`
                                : "GPU layer count"
                            }
                            className="mt-2 w-full px-3 py-1.5 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                          />
                        )}
                      </div>

                      <div>
                        <label className="block text-xs text-[#8b95aa] mb-1.5">
                          KV Cache
                        </label>
                        <Select
                          value={form.formKvCache}
                          onChange={(val) =>
                            patch({ formKvCache: val as "" | KvCachePreset })
                          }
                          options={[
                            {
                              value: "",
                              label: "Default (FP16)",
                              hint: speedHints.kv["f16"],
                            },
                            {
                              value: "q8_0",
                              label: "Balanced (Q8_0 + Flash Attn)",
                              hint: speedHints.kv["q8_0"],
                            },
                            {
                              value: "q4_0",
                              label: "Compact (Q4_0 + Flash Attn)",
                              hint: speedHints.kv["q4_0"],
                            },
                          ]}
                        />
                        {cacheConflict && (
                          <p className="text-[11px] text-amber-300 mt-1">
                            Remove Flash Attention off from CLI arguments or
                            reset KV cache before saving.
                          </p>
                        )}
                        {!supportsKvQuantFlag && form.formKvCache && (
                          <p className="text-[11px] text-amber-300 mt-1">
                            This backend does not support KV quantization; FP16
                            will be used.
                          </p>
                        )}
                      </div>

                      <div>
                        <label className="block text-xs text-[#8b95aa] mb-1.5">
                          Parallel Slots (--parallel)
                        </label>
                        <input
                          type="number"
                          min={1}
                          step={1}
                          value={form.slots}
                          onChange={(e) => patch({ slots: e.target.value })}
                          placeholder="Backend default"
                          className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                        />
                        {invalidSlots && (
                          <p className="text-[11px] text-rose-300 mt-1">
                            Enter a positive whole number.
                          </p>
                        )}
                      </div>
                    </>
                  )}
                </div>

                {showMmprojControl && (
                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      Vision Projector (--mmproj)
                    </label>
                    <div className="flex items-center gap-2">
                      <div className="flex-1 min-w-0">
                        <Select
                          value={form.formMmproj}
                          onChange={(val) => patch({ formMmproj: val })}
                          options={[
                            {
                              value: "__auto__",
                              label: model.detectedMmprojPath
                                ? `Auto · ${model.detectedMmprojPath.split(/[\\/]/).pop()} (${formatBytes(model.detectedMmprojSizeBytes)})`
                                : "Auto (none detected)",
                            },
                            ...model.availableMmprojFiles.map((f) => ({
                              value: f.path,
                              label: `${f.fileName} (${formatBytes(f.sizeBytes)})`,
                            })),
                            ...(form.formMmproj !== "__auto__" &&
                            form.formMmproj !== "__disabled__" &&
                            !model.availableMmprojFiles.some(
                              (f) => f.path === form.formMmproj,
                            )
                              ? [
                                  {
                                    value: form.formMmproj,
                                    label:
                                      form.formMmproj.split(/[\\/]/).pop() ||
                                      form.formMmproj,
                                  },
                                ]
                              : []),
                            {
                              value: "__disabled__",
                              label: "Disabled (text only)",
                            },
                          ]}
                        />
                      </div>
                      <button
                        type="button"
                        onClick={async () => {
                          const picked = await openDialog({
                            multiple: false,
                            filters: [
                              { name: "GGUF Projector", extensions: ["gguf"] },
                            ],
                          });
                          if (typeof picked === "string" && picked.trim()) {
                            patch({ formMmproj: picked.trim() });
                          }
                        }}
                        className="px-3 py-2 rounded-lg bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-xs text-[#c5cfe0] shrink-0 cursor-pointer transition-colors"
                      >
                        Browse
                      </button>
                    </div>
                    {model.task === "vision" && !effectiveMmproj.path && (
                      <p className="text-[11px] text-amber-300 mt-1">
                        No mmproj file paired — vision input requires a matching
                        projector.
                      </p>
                    )}
                  </div>
                )}
              </section>

              {/* Section 2: Router & Lifecycle (Always Visible) */}
              <section className="space-y-3.5 pt-4 border-t border-[#18202e]">
                <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                  Router &amp; Lifecycle
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      Concurrency / Slot Behavior
                    </label>
                    <Select
                      value={form.formConcurrency}
                      onChange={(val) =>
                        patch({ formConcurrency: val as ModelConcurrency })
                      }
                      options={[
                        {
                          value: "auto",
                          label: `Auto (${GLOBAL_MODE_LABELS[concurrencyMode]})`,
                        },
                        {
                          value: "coexist",
                          label: "Co-exist / Pinned (never evicted)",
                        },
                        {
                          value: "exclusive",
                          label: "Exclusive (evict other models)",
                        },
                      ]}
                    />
                    {form.formConcurrency === "coexist" && (
                      <p className="text-[11px] text-[#6e798f] mt-1">
                        Stays loaded alongside other models. Set TTL to{" "}
                        <span className="font-mono">0</span> to prevent idle
                        unload.
                      </p>
                    )}
                  </div>

                  <div>
                    <label className="block text-xs text-[#8b95aa] mb-1.5">
                      Idle Unload TTL (seconds)
                    </label>
                    <input
                      type="number"
                      min={0}
                      value={form.formTtl}
                      onChange={(e) => patch({ formTtl: e.target.value })}
                      placeholder="Global default"
                      className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                    />
                    <p className="text-[11px] text-[#6e798f] mt-1">
                      <span className="font-mono text-[#9aa4b8]">0</span> keeps
                      loaded indefinitely; blank uses global default.
                    </p>
                  </div>
                </div>

                {/* Preload Toggle Card */}
                <div className="rounded-xl bg-[#111620] border border-[#1e2636] p-3.5 space-y-2.5">
                  <button
                    type="button"
                    role="switch"
                    aria-checked={form.formPreloadOnStart}
                    onClick={() =>
                      patch({ formPreloadOnStart: !form.formPreloadOnStart })
                    }
                    className="w-full flex items-center justify-between gap-3 text-left cursor-pointer"
                  >
                    <div>
                      <div className="text-xs font-medium text-[#e6ecf5]">
                        Preload when router starts
                      </div>
                      <p className="text-[11px] text-[#6e798f] mt-0.5">
                        Loads automatically on startup so the first request has
                        no cold-start wait.
                      </p>
                    </div>
                    <span
                      className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center shrink-0 ${
                        form.formPreloadOnStart
                          ? "bg-[#f5a623]"
                          : "bg-[#242d3e]"
                      }`}
                    >
                      <span
                        className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                          form.formPreloadOnStart
                            ? "translate-x-4"
                            : "translate-x-0"
                        }`}
                      />
                    </span>
                  </button>

                  {preloadConflicts.length > 0 && (
                    <div className="flex items-start gap-2 p-2.5 rounded-lg bg-amber-500/10 border border-amber-500/25 text-[11px] text-amber-200 leading-snug">
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                      <span>
                        Preloading alongside{" "}
                        <span className="font-mono">
                          {preloadConflicts.map((c) => c.id).join(", ")}
                        </span>{" "}
                        will swap one out under{" "}
                        <strong>{GLOBAL_MODE_LABELS[concurrencyMode]}</strong>.
                        Set one to <strong>Co-exist / Pinned</strong> above to
                        keep both loaded.
                      </span>
                    </div>
                  )}
                </div>
              </section>

              {/* Section 3: CLI & Command Overrides (Collapsed only when empty) */}
              <div className="rounded-xl border border-[#1e2636] bg-[#0e131d] overflow-hidden">
                <button
                  type="button"
                  aria-expanded={cliOpen}
                  onClick={() => setCliOpen((v) => !v)}
                  className="w-full flex items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[#131a27] transition-colors cursor-pointer"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <Terminal className="w-3.5 h-3.5 text-[#7c879c] shrink-0" />
                    <span className="text-xs font-medium text-[#dce4f2]">
                      CLI &amp; command overrides
                    </span>
                    <span className="text-[11px] text-[#687389] truncate">
                      Extra backend flags or custom launch command
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {cliOverrideCount > 0 && (
                      <span className="px-1.5 py-0.5 rounded bg-[#261e12] border border-[#f5a623]/30 text-[10px] font-mono text-[#f5b038]">
                        {cliOverrideCount} active
                      </span>
                    )}
                    <ChevronRight
                      className={`w-4 h-4 text-[#7c879c] transition-transform ${
                        cliOpen ? "rotate-90 text-[#f5b038]" : ""
                      }`}
                    />
                  </div>
                </button>

                {cliOpen && (
                  <div className="px-4 pb-4 pt-2 border-t border-[#1c2332] space-y-4">
                    <div>
                      <label className="block text-xs text-[#8b95aa] mb-1.5">
                        Additional Backend CLI Arguments
                      </label>
                      <input
                        value={form.formExtraArgs}
                        onChange={(e) =>
                          patch({ formExtraArgs: e.target.value })
                        }
                        placeholder={
                          supportsLlmFlags
                            ? "Example: --flash-attn on --threads 8"
                            : "Optional CLI flags passed to the backend binary"
                        }
                        className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                      />
                    </div>

                    <div>
                      <label className="block text-xs text-[#8b95aa] mb-1.5">
                        Full Custom Command Override{" "}
                        <span className="text-[#5d687e]">
                          (optional, supports ${"{PORT}"})
                        </span>
                      </label>
                      <input
                        value={form.formCustomCmd}
                        onChange={(e) =>
                          patch({ formCustomCmd: e.target.value })
                        }
                        placeholder="Leave blank to auto-generate command from backend"
                        className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                      />
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* FILES & INFO TAB */}
          {detailTab === "details" && (
            <div className="mt-5 rounded-xl bg-[#131822] border border-[#1e2636] p-4 space-y-3 text-xs">
              <div className="grid grid-cols-[120px_1fr] gap-2">
                <span className="text-[#6e798f]">API Model ID</span>
                <span className="font-mono text-[#f5b038] break-all">
                  {model.id}
                </span>
              </div>
              <div className="grid grid-cols-[120px_1fr] gap-2">
                <span className="text-[#6e798f]">Format</span>
                <span className="font-mono text-[#e6ecf5]">
                  {model.format}{" "}
                  {model.quantization ? `(${model.quantization})` : ""}
                </span>
              </div>
              <div className="grid grid-cols-[120px_1fr] gap-2">
                <span className="text-[#6e798f]">Size</span>
                <span className="font-mono text-[#e6ecf5]">
                  {formatBytes(model.sizeBytes)}
                </span>
              </div>
              {selectedArch && (
                <>
                  <div className="grid grid-cols-[120px_1fr] gap-2">
                    <span className="text-[#6e798f]">Architecture</span>
                    <span className="font-mono text-[#e6ecf5]">
                      {[
                        selectedArch.architecture ?? "Unknown",
                        selectedArch.kindLabel,
                        ...selectedArch.traits,
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  </div>
                  {selectedArch.activeLabel && (
                    <div className="grid grid-cols-[120px_1fr] gap-2">
                      <span className="text-[#6e798f]">Parameters</span>
                      <span className="font-mono text-[#e6ecf5]">
                        {selectedArch.activeLabel} per token
                      </span>
                    </div>
                  )}
                </>
              )}
              {tensorLayout && (
                <div className="grid grid-cols-[120px_1fr] gap-2">
                  <span className="text-[#6e798f]">Tensors</span>
                  <span className="font-mono text-[#e6ecf5]">
                    {(tensorLayout.elements / 1e9).toFixed(2)}B weights ·{" "}
                    {((tensorLayout.bytes * 8) / tensorLayout.elements).toFixed(
                      2,
                    )}{" "}
                    bits/weight
                    {tensorLayout.expertBytes > 0
                      ? ` · ${formatBytes(tensorLayout.expertBytes)} experts`
                      : ""}
                    {tensorLayout.lookupBytes > 0
                      ? ` · ${formatBytes(tensorLayout.lookupBytes)} lookup tables`
                      : ""}
                  </span>
                </div>
              )}
              {LLM_FLAG_BACKENDS.has(model.backendId) &&
                (() => {
                  const mem = estimateModelMemory(model);
                  const est = assessModelForHardware({
                    cpuOnly: model.gpuLayers === 0 || model.variantId === "cpu",
                    sizeBytes: model.sizeBytes,
                    totalMemoryBytes: mem.totalBytes,
                    quantization: model.quantization,
                    ggufMeta: model.ggufMeta,
                    mmprojBytes: mem.mmprojBytes,
                    system,
                  });
                  if (!est) return null;
                  return (
                    <div className="grid grid-cols-[120px_1fr] gap-2">
                      <span className="text-[#6e798f]">Hardware Est.</span>
                      <div className="space-y-1">
                        <div className="font-mono text-[#e6ecf5]">
                          {est.label}
                          {est.spillsToCpu && !est.exceedsRam
                            ? ` · ~${est.cpuReadGbPerToken.toFixed(2)} GB/tok CPU RAM`
                            : !est.exceedsRam
                              ? " · 100% GPU VRAM"
                              : ""}
                        </div>
                        {est.warnings.map((w) => (
                          <div key={w} className="text-[11px] text-amber-300/90">
                            {w}
                          </div>
                        ))}
                      </div>
                    </div>
                  );
                })()}
              <div className="grid grid-cols-[120px_1fr] gap-2">
                <span className="text-[#6e798f]">Source Folder</span>
                <span className="font-mono text-[#9aa4b8] break-all">
                  {model.sourceDir}
                </span>
              </div>
              <div className="grid grid-cols-[120px_1fr] gap-2">
                <span className="text-[#6e798f]">File Path</span>
                <span className="font-mono text-[#b4bed1] break-all">
                  {model.filePath}
                </span>
              </div>
            </div>
          )}

          {/* MODEL YAML TAB */}
          {detailTab === "yaml" && (
            <div className="mt-5 space-y-2.5">
              {isDirty && (
                <div className="flex items-center gap-2 px-3 py-2 rounded-xl bg-amber-500/10 border border-amber-500/25 text-xs text-amber-200">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                  <span>
                    Showing the <strong>saved</strong> YAML configuration. Save
                    your draft changes below to update the generated route.
                  </span>
                </div>
              )}
              <div className="flex items-center justify-between">
                <span className="text-xs text-[#808ba0]">
                  Generated <span className="font-mono">llama-swap</span> entry
                  for this model
                </span>
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard.writeText(yamlPreview);
                    setYamlCopied(true);
                    setTimeout(() => setYamlCopied(false), 1500);
                  }}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-[11px] text-[#cfd8e8] transition-colors cursor-pointer"
                >
                  {yamlCopied ? (
                    <Check className="w-3 h-3 text-emerald-400" />
                  ) : (
                    <Copy className="w-3 h-3" />
                  )}
                  <span>{yamlCopied ? "Copied" : "Copy YAML"}</span>
                </button>
              </div>
              <pre className="p-4 rounded-xl bg-[#10141d] border border-[#1e2636] text-[11px] font-mono text-[#c5cfe0] overflow-x-auto leading-relaxed">
                {yamlPreview || "# Loading model YAML…"}
              </pre>
            </div>
          )}
        </div>
      </div>

      {/* Sticky Unsaved Changes Bar */}
      {isDirty && (
        <div className="shrink-0 border-t border-[#f5a623]/30 bg-[#17140e] px-6 py-3">
          <div className="max-w-3xl flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs">
              <AlertTriangle className="w-4 h-4 text-[#f5b038] shrink-0" />
              <span className="text-[#f3f6fb] font-medium">
                Unsaved configuration changes
              </span>
              <kbd className="hidden sm:inline-block px-1.5 py-0.5 rounded bg-[#241e15] border border-[#f5a623]/25 text-[10px] font-mono text-[#c7b38b]">
                Ctrl+S
              </kbd>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                disabled={savingConfig}
                onClick={onResetForm}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#1a2230] hover:bg-[#232d40] border border-[#2a3448] text-xs text-[#cfd8e8] transition-colors cursor-pointer disabled:opacity-40"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Discard</span>
              </button>
              <button
                type="button"
                disabled={savingConfig || invalidSlots || cacheConflict}
                onClick={onSaveConfig}
                className="px-4 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {savingConfig ? "Saving…" : "Save"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
