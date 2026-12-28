import React, { useEffect, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronRight,
  Copy,
  ExternalLink,
  FolderOpen,
  Globe,
  Info,
  MessageSquare,
  Mic,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Star,
  Terminal,
  Trash2,
  Volume2,
  X,
} from "lucide-react";
import { api } from "../../api";
import {
  getBetelgeuseSupportTier,
  getCompatibleBackendSelectOptions,
  type BackendOption,
} from "../../lib/backendCompatibility";
import {
  budget,
  estimateModelMemory,
  getEffectiveMmprojInfo,
  isRustingStrataSupportedArch,
  LLM_FLAG_BACKENDS,
  rustingStrataDefaultsToNativeCtx,
} from "../../lib/advisor/memory";
import {
  assessModelForHardware,
  describeModelArchitecture,
} from "../../lib/modelAdvisor";
import { Select } from "../Select";
import {
  getPresetVoicesForModel,
  ModelAudioTestTab,
  resolveAudioTestContract,
} from "./ModelAudioTestTab";
import { ModelBenchmarkTab } from "./ModelBenchmarkTab";
import {
  buildBenchmarkCacheKey,
  getDropdownSpeedHints,
  readBenchmarkSuite,
  type BenchmarkSuiteResult,
} from "../../lib/advisor/benchmark";
import { useBenchmarkRunner } from "../../lib/advisor/benchmarkRunner";
import { useStrataCalibrationRunner } from "../../lib/advisor/strataCalibrationRunner";
import {
  FIT_BADGE_CLASSES,
  GLOBAL_MODE_LABELS,
  formatCtxShort,
  getFitAssessment,
  modelsWillCoexist,
} from "./modelUtils";
import {
  formatBytes,
  type AudioCppComputeBackend,
  type AudioCppOptions,
  type BackendsPayload,
  type BetelgeuseGlimmerMode,
  type BetelgeuseOptions,
  type BetelgeuseProfile,
  type ConcurrencyMode,
  type GpuFitMode,
  type KvCachePreset,
  type LocalModel,
  type ModelConcurrency,
  type ModelOverride,
  type RouterStatus,
  type RustingStrataCalibrationInfo,
  type RustingStrataGpuBackend,
  type RustingStrataOptions,
  type RustingStrataPleRows,
  type SystemSnapshot,
} from "../../types";

export type DetailTab = "config" | "benchmark" | "audio-test" | "details" | "yaml";
export type GpuOffloadUiMode = "auto-fit" | "all" | "cpu" | "manual";

const LLAMA_ONLY_FLAGS_RE =
  /(?:^|\s)(?:-fa|--flash-attn|-ctk|--cache-type-k|-ctv|--cache-type-v|-ngl|--gpu-layers|--n-gpu-layers|--n-cpu-moe|-fit|--fit|-c|--ctx-size|-np)(?:=|\s|$)/;

function stripLlamaOnlyFlagsForStrata(args: string): string {
  return args
    .replace(
      /(?:^|\s)(?:-fa|--flash-attn)(?:=(?:\S+)|\s+(?:on|off|auto|0|1))?(?=\s|$)/gi,
      " ",
    )
    .replace(
      /(?:^|\s)(?:-fit|--fit)(?:=(?:\S+)|\s+(?:on|off))?(?=\s|$)/gi,
      " ",
    )
    .replace(
      /(?:^|\s)(?:-ctk|--cache-type-k|-ctv|--cache-type-v|-ngl|--gpu-layers|--n-gpu-layers|--n-cpu-moe|-c|--ctx-size|-np)(?:=|\s+)\S+(?=\s|$)/gi,
      " ",
    )
    .replace(/\s+/g, " ")
    .trim();
}

const AUDIOCPP_FAMILIES: { value: string; label: string }[] = [
  { value: "qwen3_tts", label: "Qwen3-TTS (qwen3_tts)" },
  { value: "kokoro_tts", label: "Kokoro TTS (kokoro_tts)" },
  { value: "pocket_tts", label: "PocketTTS (pocket_tts)" },
  { value: "cosyvoice", label: "CosyVoice (cosyvoice)" },
  { value: "irodori_tts", label: "Irodori-TTS (irodori_tts)" },
  { value: "indextts", label: "IndexTTS (indextts)" },
  { value: "voxcpm", label: "VoxCPM (voxcpm)" },
  { value: "chotu_tts", label: "Chotu-TTS (chotu_tts)" },
  { value: "breezetts", label: "BreezeTTS (breezetts)" },
  { value: "qwen3_asr", label: "Qwen3-ASR (qwen3_asr)" },
];

export interface LocalModelFormState {
  formBackend: string;
  formVariant: string;
  slots: string;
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
  formStrataGpuBackend: "" | RustingStrataGpuBackend;
  formStrataKvHost: boolean;
  formStrataVramMarginMb: string;
  formStrataMtpDrafts: string;
  formStrataPleRows: "" | RustingStrataPleRows;
  formStrataArena: boolean;
  formStrataEnableWebui: boolean;
  formBetelgeuseProfile: "" | BetelgeuseProfile;
  formBetelgeuseMoeCacheMib: string;
  formBetelgeuseMoeCacheCpuShare: string;
  formBetelgeuseKvHostMib: string;
  formBetelgeuseGlimmerMode: "" | BetelgeuseGlimmerMode;
  formBetelgeuseDraft: string;
  formBetelgeusePle: string;
  formBetelgeusePrefillUbatch: string;
  formBetelgeusePrefillMinTokens: string;
  formBetelgeuseEnableDashboard: boolean;
  formAudioFamily: string;
  formAudioTask: string;
  formAudioComputeBackend: "" | AudioCppComputeBackend;
  formAudioVoiceId: string;
  formAudioInstruct: string;
  formAudioLanguage: string;
  formAudioVoiceRef: string;
  formAudioReferenceText: string;
  formAudioThreads: string;
}

export function buildAudioCppOptionsFromForm(
  form: LocalModelFormState,
): AudioCppOptions | null {
  if (form.formBackend !== "audio.cpp") return null;
  const trim = (s: string) => {
    const t = s.trim();
    return t ? t : null;
  };
  const family = trim(form.formAudioFamily);
  const audioTask = trim(form.formAudioTask);
  const computeBackend = form.formAudioComputeBackend || null;
  const voiceId = trim(form.formAudioVoiceId);
  const instruct = trim(form.formAudioInstruct);
  const language = trim(form.formAudioLanguage);
  const voiceRef = trim(form.formAudioVoiceRef);
  const referenceText = trim(form.formAudioReferenceText);
  const parsedThreads = form.formAudioThreads.trim()
    ? Number(form.formAudioThreads)
    : null;
  const threads =
    parsedThreads !== null &&
    Number.isInteger(parsedThreads) &&
    parsedThreads > 0 &&
    parsedThreads <= 256
      ? parsedThreads
      : null;

  if (
    !family &&
    !audioTask &&
    !computeBackend &&
    !voiceId &&
    !instruct &&
    !language &&
    !voiceRef &&
    !referenceText &&
    threads === null
  ) {
    return null;
  }
  return {
    ...(family ? { family } : {}),
    ...(audioTask ? { audioTask } : {}),
    ...(computeBackend ? { computeBackend } : {}),
    ...(voiceId ? { voiceId } : {}),
    ...(instruct ? { instruct } : {}),
    ...(language ? { language } : {}),
    ...(voiceRef ? { voiceRef } : {}),
    ...(referenceText ? { referenceText } : {}),
    ...(threads !== null ? { threads } : {}),
  };
}

function sameAudioCppOptions(
  a: AudioCppOptions | null | undefined,
  b: AudioCppOptions | null | undefined,
): boolean {
  return (
    (a?.family ?? null) === (b?.family ?? null) &&
    (a?.audioTask ?? null) === (b?.audioTask ?? null) &&
    (a?.computeBackend ?? null) === (b?.computeBackend ?? null) &&
    (a?.voiceId ?? null) === (b?.voiceId ?? null) &&
    (a?.instruct ?? null) === (b?.instruct ?? null) &&
    (a?.language ?? null) === (b?.language ?? null) &&
    (a?.voiceRef ?? null) === (b?.voiceRef ?? null) &&
    (a?.referenceText ?? null) === (b?.referenceText ?? null) &&
    (a?.threads ?? null) === (b?.threads ?? null)
  );
}

export function buildRustingStrataOptionsFromForm(
  form: LocalModelFormState,
): RustingStrataOptions | null {
  if (form.formBackend !== "rustingstrata") return null;
  const gpuBackend =
    form.formGpuOffloadMode === "cpu" || !form.formStrataGpuBackend
      ? null
      : form.formStrataGpuBackend;
  const kvHost = form.formStrataKvHost ? true : null;
  const parsedMargin = form.formStrataVramMarginMb.trim()
    ? Number(form.formStrataVramMarginMb)
    : null;
  const vramMarginMb =
    parsedMargin !== null && Number.isFinite(parsedMargin) && parsedMargin >= 0
      ? Math.floor(parsedMargin)
      : null;
  const parsedMtp = form.formStrataMtpDrafts.trim()
    ? Number(form.formStrataMtpDrafts)
    : null;
  const mtpDrafts =
    parsedMtp !== null && Number.isInteger(parsedMtp) && parsedMtp >= 0 && parsedMtp <= 8
      ? parsedMtp
      : null;
  const pleRows = form.formStrataPleRows || null;
  const arena = form.formStrataArena ? true : null;
  const enableWebui = form.formStrataEnableWebui ? true : null;

  if (
    !gpuBackend &&
    !kvHost &&
    vramMarginMb === null &&
    mtpDrafts === null &&
    !pleRows &&
    !arena &&
    !enableWebui
  ) {
    return null;
  }
  return {
    ...(gpuBackend ? { gpuBackend } : {}),
    ...(kvHost ? { kvHost } : {}),
    ...(vramMarginMb !== null ? { vramMarginMb } : {}),
    ...(mtpDrafts !== null ? { mtpDrafts } : {}),
    ...(pleRows ? { pleRows } : {}),
    ...(arena ? { arena } : {}),
    ...(enableWebui ? { enableWebui } : {}),
  };
}

function sameRustingStrataOptions(
  a: RustingStrataOptions | null | undefined,
  b: RustingStrataOptions | null | undefined,
): boolean {
  return (
    (a?.gpuBackend ?? null) === (b?.gpuBackend ?? null) &&
    Boolean(a?.kvHost) === Boolean(b?.kvHost) &&
    (a?.vramMarginMb ?? null) === (b?.vramMarginMb ?? null) &&
    (a?.mtpDrafts ?? null) === (b?.mtpDrafts ?? null) &&
    (a?.pleRows ?? null) === (b?.pleRows ?? null) &&
    Boolean(a?.arena) === Boolean(b?.arena) &&
    Boolean(a?.enableWebui) === Boolean(b?.enableWebui)
  );
}

export function buildBetelgeuseOptionsFromForm(
  form: LocalModelFormState,
): BetelgeuseOptions | null {
  if (form.formBackend !== "betelgeuse") return null;
  const profile = form.formBetelgeuseProfile || null;
  const parsedMoeCache = form.formBetelgeuseMoeCacheMib.trim()
    ? Number(form.formBetelgeuseMoeCacheMib)
    : null;
  const moeCacheMib =
    parsedMoeCache !== null &&
    Number.isFinite(parsedMoeCache) &&
    parsedMoeCache >= 0
      ? Math.floor(parsedMoeCache)
      : null;
  const parsedCpuShare = form.formBetelgeuseMoeCacheCpuShare.trim()
    ? Number(form.formBetelgeuseMoeCacheCpuShare)
    : null;
  const moeCacheCpuShare =
    parsedCpuShare !== null &&
    Number.isFinite(parsedCpuShare) &&
    parsedCpuShare >= 0 &&
    parsedCpuShare <= 1
      ? parsedCpuShare
      : null;
  const parsedKvHost = form.formBetelgeuseKvHostMib.trim()
    ? Number(form.formBetelgeuseKvHostMib)
    : null;
  const kvHostMib =
    parsedKvHost !== null && Number.isFinite(parsedKvHost) && parsedKvHost > 0
      ? Math.floor(parsedKvHost)
      : null;
  const glimmerMode = form.formBetelgeuseGlimmerMode || null;
  const draftPath =
    form.formBetelgeuseDraft === "__auto__"
      ? null
      : form.formBetelgeuseDraft === "__disabled__"
        ? ""
        : form.formBetelgeuseDraft.trim() || null;
  const plePath =
    form.formBetelgeusePle === "__auto__"
      ? null
      : form.formBetelgeusePle === "__disabled__"
        ? ""
        : form.formBetelgeusePle.trim() || null;
  const parsedPrefillUbatch = form.formBetelgeusePrefillUbatch.trim()
    ? Number(form.formBetelgeusePrefillUbatch)
    : null;
  const prefillUbatch =
    parsedPrefillUbatch !== null &&
    Number.isFinite(parsedPrefillUbatch) &&
    parsedPrefillUbatch > 0
      ? Math.floor(parsedPrefillUbatch)
      : null;
  const parsedPrefillMin = form.formBetelgeusePrefillMinTokens.trim()
    ? Number(form.formBetelgeusePrefillMinTokens)
    : null;
  const prefillMinTokens =
    parsedPrefillMin !== null &&
    Number.isFinite(parsedPrefillMin) &&
    parsedPrefillMin > 0
      ? Math.floor(parsedPrefillMin)
      : null;
  const enableDashboard = form.formBetelgeuseEnableDashboard ? true : null;

  if (
    !profile &&
    moeCacheMib === null &&
    moeCacheCpuShare === null &&
    kvHostMib === null &&
    !glimmerMode &&
    draftPath === null &&
    plePath === null &&
    prefillUbatch === null &&
    prefillMinTokens === null &&
    !enableDashboard
  ) {
    return null;
  }
  return {
    ...(profile ? { profile } : {}),
    ...(moeCacheMib !== null ? { moeCacheMib } : {}),
    ...(moeCacheCpuShare !== null ? { moeCacheCpuShare } : {}),
    ...(kvHostMib !== null ? { kvHostMib } : {}),
    ...(glimmerMode ? { glimmerMode } : {}),
    ...(draftPath !== null ? { draftPath } : {}),
    ...(plePath !== null ? { plePath } : {}),
    ...(prefillUbatch !== null ? { prefillUbatch } : {}),
    ...(prefillMinTokens !== null ? { prefillMinTokens } : {}),
    ...(enableDashboard ? { enableDashboard } : {}),
  };
}

function sameBetelgeuseOptions(
  a: BetelgeuseOptions | null | undefined,
  b: BetelgeuseOptions | null | undefined,
): boolean {
  return (
    (a?.profile ?? null) === (b?.profile ?? null) &&
    (a?.moeCacheMib ?? null) === (b?.moeCacheMib ?? null) &&
    (a?.moeCacheCpuShare ?? null) === (b?.moeCacheCpuShare ?? null) &&
    (a?.kvHostMib ?? null) === (b?.kvHostMib ?? null) &&
    (a?.glimmerMode ?? null) === (b?.glimmerMode ?? null) &&
    (a?.draftPath ?? null) === (b?.draftPath ?? null) &&
    (a?.plePath ?? null) === (b?.plePath ?? null) &&
    (a?.prefillUbatch ?? null) === (b?.prefillUbatch ?? null) &&
    (a?.prefillMinTokens ?? null) === (b?.prefillMinTokens ?? null) &&
    Boolean(a?.enableDashboard) === Boolean(b?.enableDashboard)
  );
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
    formStrataGpuBackend: m.rustingstrata?.gpuBackend ?? "",
    formStrataKvHost: Boolean(m.rustingstrata?.kvHost),
    formStrataVramMarginMb:
      m.rustingstrata?.vramMarginMb !== null &&
      m.rustingstrata?.vramMarginMb !== undefined
        ? String(m.rustingstrata.vramMarginMb)
        : "",
    formStrataMtpDrafts:
      m.rustingstrata?.mtpDrafts !== null &&
      m.rustingstrata?.mtpDrafts !== undefined
        ? String(m.rustingstrata.mtpDrafts)
        : "",
    formStrataPleRows: m.rustingstrata?.pleRows ?? "",
    formStrataArena: Boolean(m.rustingstrata?.arena),
    formStrataEnableWebui: Boolean(m.rustingstrata?.enableWebui),
    formBetelgeuseProfile: m.betelgeuse?.profile ?? "",
    formBetelgeuseMoeCacheMib:
      m.betelgeuse?.moeCacheMib !== null &&
      m.betelgeuse?.moeCacheMib !== undefined
        ? String(m.betelgeuse.moeCacheMib)
        : "",
    formBetelgeuseMoeCacheCpuShare:
      m.betelgeuse?.moeCacheCpuShare !== null &&
      m.betelgeuse?.moeCacheCpuShare !== undefined
        ? String(m.betelgeuse.moeCacheCpuShare)
        : "",
    formBetelgeuseKvHostMib:
      m.betelgeuse?.kvHostMib !== null && m.betelgeuse?.kvHostMib !== undefined
        ? String(m.betelgeuse.kvHostMib)
        : "",
    formBetelgeuseGlimmerMode: m.betelgeuse?.glimmerMode ?? "",
    formBetelgeuseDraft:
      m.betelgeuse?.draftPath === null || m.betelgeuse?.draftPath === undefined
        ? "__auto__"
        : m.betelgeuse.draftPath === ""
          ? "__disabled__"
          : m.betelgeuse.draftPath,
    formBetelgeusePle:
      m.betelgeuse?.plePath === null || m.betelgeuse?.plePath === undefined
        ? "__auto__"
        : m.betelgeuse.plePath === ""
          ? "__disabled__"
          : m.betelgeuse.plePath,
    formBetelgeusePrefillUbatch:
      m.betelgeuse?.prefillUbatch !== null &&
      m.betelgeuse?.prefillUbatch !== undefined
        ? String(m.betelgeuse.prefillUbatch)
        : "",
    formBetelgeusePrefillMinTokens:
      m.betelgeuse?.prefillMinTokens !== null &&
      m.betelgeuse?.prefillMinTokens !== undefined
        ? String(m.betelgeuse.prefillMinTokens)
        : "",
    formBetelgeuseEnableDashboard: Boolean(m.betelgeuse?.enableDashboard),
    formAudioFamily: m.audiocpp?.family ?? "",
    formAudioTask: m.audiocpp?.audioTask ?? "",
    formAudioComputeBackend: m.audiocpp?.computeBackend ?? "",
    formAudioVoiceId: m.audiocpp?.voiceId ?? "",
    formAudioInstruct: m.audiocpp?.instruct ?? "",
    formAudioLanguage: m.audiocpp?.language ?? "",
    formAudioVoiceRef: m.audiocpp?.voiceRef ?? "",
    formAudioReferenceText: m.audiocpp?.referenceText ?? "",
    formAudioThreads:
      m.audiocpp?.threads !== null && m.audiocpp?.threads !== undefined
        ? String(m.audiocpp.threads)
        : "",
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
    form.formCustomCmd.trim() !== (model.customCmd ?? "").trim() ||
    !sameRustingStrataOptions(
      buildRustingStrataOptionsFromForm(form),
      model.backendId === "rustingstrata" ? model.rustingstrata : null,
    ) ||
    !sameBetelgeuseOptions(
      buildBetelgeuseOptionsFromForm(form),
      model.backendId === "betelgeuse" ? model.betelgeuse : null,
    ) ||
    !sameAudioCppOptions(
      buildAudioCppOptionsFromForm(form),
      model.backendId === "audio.cpp" ? model.audiocpp : null,
    )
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
  onBrowseDiscoverAuthor?: (author: string) => void;
  onChatWithModel?: (modelId: string) => void;
  availableBackendOptions: BackendOption[];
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
  onBrowseDiscoverAuthor,
  onChatWithModel,
  availableBackendOptions,
}) => {
  const [cliOpen, setCliOpen] = useState(
    Boolean(form.formExtraArgs.trim() || form.formCustomCmd.trim()),
  );
  const [strataTuningOpen, setStrataTuningOpen] = useState(
    Boolean(
      form.formStrataKvHost ||
        form.formStrataVramMarginMb.trim() ||
        form.formStrataMtpDrafts ||
        form.formStrataPleRows ||
        form.formStrataArena ||
        form.formStrataEnableWebui,
    ),
  );
  const [betelgeuseTuningOpen, setBetelgeuseTuningOpen] = useState(
    Boolean(
      form.formBetelgeuseProfile ||
        form.formBetelgeuseMoeCacheMib.trim() ||
        form.formBetelgeuseMoeCacheCpuShare.trim() ||
        form.formBetelgeuseKvHostMib.trim() ||
        form.formBetelgeuseGlimmerMode ||
        form.formBetelgeuseDraft !== "__auto__" ||
        form.formBetelgeusePle !== "__auto__" ||
        form.formBetelgeusePrefillUbatch.trim() ||
        form.formBetelgeusePrefillMinTokens.trim() ||
        form.formBetelgeuseEnableDashboard,
    ),
  );
  const [audioDefaultsOpen, setAudioDefaultsOpen] = useState(
    Boolean(
      form.formAudioVoiceId.trim() ||
        form.formAudioInstruct.trim() ||
        form.formAudioLanguage.trim() ||
        form.formAudioVoiceRef.trim() ||
        form.formAudioReferenceText.trim() ||
        form.formAudioThreads.trim(),
    ),
  );
  const [audioFamilyOverrideOpen, setAudioFamilyOverrideOpen] = useState(
    Boolean(form.formAudioFamily.trim() || form.formAudioTask.trim()),
  );
  const [benchmarkSuite, setBenchmarkSuite] =
    useState<BenchmarkSuiteResult | null>(null);
  const [idCopied, setIdCopied] = useState(false);
  const [yamlCopied, setYamlCopied] = useState(false);
  const benchmarkRunner = useBenchmarkRunner();
  const strataCalRunner = useStrataCalibrationRunner();
  const isBenchmarkRunningThisModel =
    benchmarkRunner.activeRun?.modelId === model.id;
  const isStrataCalibratingThisModel =
    strataCalRunner.activeRun?.modelId === model.id;
  const [strataCalibration, setStrataCalibration] =
    useState<RustingStrataCalibrationInfo | null>(null);

  useEffect(() => {
    setBenchmarkSuite(null);
  }, [model.id, form.formBackend]);

  useEffect(() => {
    if (form.formBackend !== "rustingstrata" || model.format !== "GGUF") {
      setStrataCalibration(null);
      return;
    }
    let cancelled = false;
    api
      .rustingstrataGetCalibration(model.id, form.formStrataGpuBackend || null)
      .then((res) => {
        if (!cancelled) setStrataCalibration(res);
      })
      .catch(() => {
        if (!cancelled) setStrataCalibration(null);
      });
    return () => {
      cancelled = true;
    };
  }, [
    model.id,
    model.format,
    form.formBackend,
    form.formStrataGpuBackend,
    strataCalRunner.revision,
  ]);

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
  const isRustingStrata = form.formBackend === "rustingstrata";
  const isBetelgeuse = form.formBackend === "betelgeuse";
  const isAudioCpp = form.formBackend === "audio.cpp";
  const betelgeuseSupportTier = getBetelgeuseSupportTier(model);
  const routerBaseUrl = routerStatus?.endpointUrl
    ? routerStatus.endpointUrl.replace(/\/v1\/?$/, "")
    : routerStatus?.uiUrl
      ? routerStatus.uiUrl.replace(/\/ui\/?$/, "")
      : null;
  const encodedModelId = encodeURIComponent(model.id);
  const betelgeuseDashboardUrl = routerBaseUrl
    ? `${routerBaseUrl}/upstream/${encodedModelId}/betelgeuse`
    : null;
  const strataWebuiUrl = routerBaseUrl
    ? `${routerBaseUrl}/upstream/${encodedModelId}/`
    : null;
  const betelgeuseAutoPreview = (() => {
    const requestedCtx = Number(form.formCtx) || null;
    const resolvedProfile: BetelgeuseProfile =
      form.formBetelgeuseProfile ||
      (betelgeuseSupportTier === "glimmer"
        ? "glimmer"
        : betelgeuseSupportTier === "qwen4"
          ? requestedCtx && requestedCtx > 32768
            ? "qwen4-basinkv"
            : "qwen4-fast"
          : "generic");
    const primaryGpuVramMib =
      system?.gpus.find((g) => g.vendor.toUpperCase() === "NVIDIA")
        ?.vramTotalMb ??
      system?.gpus[0]?.vramTotalMb ??
      0;
    const lower = `${model.name} ${model.filePath}`.toLowerCase();
    const weightsEst = lower.includes("ud-iq4_xs")
      ? 8000
      : lower.includes("gsq")
        ? 6100
        : 7000;
    const autoMoeCacheMib =
      primaryGpuVramMib > 0
        ? Math.min(
            4096,
            Math.max(
              0,
              Math.floor((primaryGpuVramMib - weightsEst - 1536) / 256) * 256,
            ),
          )
        : 2800;
    const physCores =
      system?.physicalCores ??
      Math.max(1, Math.floor((system?.logicalCores ?? 8) / 2));
    const autoThreads =
      physCores > 1 ? Math.max(1, Math.min(physCores - 1, 8)) : 1;
    const autoGlimmerMode: BetelgeuseGlimmerMode =
      model.detectedDraftKind === "dflash2"
        ? "agent"
        : model.detectedDraftKind === "solospec"
          ? "solo"
          : "base";
    return {
      resolvedProfile,
      primaryGpuVramMib,
      autoMoeCacheMib,
      autoThreads,
      autoGlimmerMode,
    };
  })();
  const isAudioModel =
    isAudioCpp ||
    form.formBackend === "whisper.cpp" ||
    form.formBackend === "sherpa-onnx" ||
    model.task === "tts" ||
    model.task === "stt" ||
    model.task === "audio";
  const effectiveAudioFamily =
    form.formAudioFamily.trim() || model.detectedAudioFamily || null;
  const effectiveAudioTask =
    form.formAudioTask.trim() ||
    model.detectedAudioTask ||
    (model.task === "stt" ? "asr" : "tts");
  const audioContract = resolveAudioTestContract(
    { ...model, backendId: form.formBackend },
    effectiveAudioFamily,
    effectiveAudioTask,
    null,
  );
  const canTestAudio = audioContract.mode !== "unsupported";
  const audioPresetVoices = getPresetVoicesForModel(
    effectiveAudioFamily,
    model.detectedAudioVariant,
  );
  const rustingStrataArchCompat = isRustingStrata
    ? isRustingStrataSupportedArch(model.ggufMeta?.architecture)
    : null;
  const selectedBackendMeta = backends?.catalog.find(
    (c) => c.id === form.formBackend,
  );
  const compatibleBackendSelectOptions = getCompatibleBackendSelectOptions(
    model,
    availableBackendOptions,
    form.formBackend,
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
  const draftStrataOpts = buildRustingStrataOptionsFromForm(form);
  const cpuDraft =
    /(?:^|\s)(?:-dev|--device)[=\s]+none(?:\s|$)/.test(form.formExtraArgs) ||
    form.formGpuOffloadMode === "cpu" ||
    variant.startsWith("cpu") ||
    (form.formGpuOffloadMode === "manual" && form.formGpuLayers === "0");
  const live = budget(system, cpuDraft);
  const defaultBenchCtx = isRustingStrata
    ? rustingStrataDefaultsToNativeCtx(model.ggufMeta?.architecture)
      ? nativeCtx
        ? Math.min(nativeCtx, 8192)
        : 8192
      : 4096
    : nativeCtx
      ? Math.min(nativeCtx, 8192)
      : 8192;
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

  const llamaOnlyFlagsInStrata =
    isRustingStrata &&
    !form.formCustomCmd.trim() &&
    LLAMA_ONLY_FLAGS_RE.test(form.formExtraArgs);
  const cacheConflict =
    supportsLlmFlags &&
    !isRustingStrata &&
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
    setStrataTuningOpen(
      Boolean(
        model.rustingstrata?.kvHost ||
          model.rustingstrata?.vramMarginMb != null ||
          model.rustingstrata?.mtpDrafts != null ||
          model.rustingstrata?.pleRows ||
          model.rustingstrata?.arena,
      ),
    );
    setAudioDefaultsOpen(
      Boolean(
        model.audiocpp?.voiceId ||
          model.audiocpp?.instruct ||
          model.audiocpp?.language ||
          model.audiocpp?.voiceRef ||
          model.audiocpp?.referenceText ||
          model.audiocpp?.threads != null,
      ),
    );
    setAudioFamilyOverrideOpen(
      Boolean(
        model.audiocpp?.family ||
          model.audiocpp?.audioTask ||
          !model.detectedAudioFamily,
      ),
    );
  }, [
    model.id,
    model.extraArgs,
    model.customCmd,
    model.rustingstrata,
    model.audiocpp,
    model.detectedAudioFamily,
  ]);

  // Keep detailTab valid when switching between LLM and audio models
  useEffect(() => {
    if (isAudioModel && detailTab === "benchmark") {
      onChangeDetailTab("config");
    } else if (!canTestAudio && detailTab === "audio-test") {
      onChangeDetailTab("config");
    }
  }, [isAudioModel, canTestAudio, detailTab, onChangeDetailTab]);

  useEffect(() => {
    if (cacheConflict || llamaOnlyFlagsInStrata) {
      setCliOpen(true);
    }
  }, [cacheConflict, llamaOnlyFlagsInStrata]);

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

  const strataTuningActiveCount = [
    form.formStrataKvHost,
    form.formStrataVramMarginMb.trim() !== "",
    form.formStrataMtpDrafts !== "",
    form.formStrataPleRows !== "",
    form.formStrataArena,
    form.formStrataEnableWebui,
  ].filter(Boolean).length;

  const betelgeuseTuningActiveCount = [
    form.formBetelgeuseProfile !== "",
    form.formBetelgeuseMoeCacheMib.trim() !== "",
    form.formBetelgeuseMoeCacheCpuShare.trim() !== "",
    form.formBetelgeuseKvHostMib.trim() !== "",
    form.formBetelgeuseGlimmerMode !== "",
    form.formBetelgeuseDraft !== "__auto__",
    form.formBetelgeusePle !== "__auto__",
    form.formBetelgeusePrefillUbatch.trim() !== "",
    form.formBetelgeusePrefillMinTokens.trim() !== "",
    form.formBetelgeuseEnableDashboard,
  ].filter(Boolean).length;

  const audioDefaultsActiveCount = [
    form.formAudioVoiceId.trim() !== "",
    form.formAudioInstruct.trim() !== "",
    form.formAudioLanguage.trim() !== "",
    form.formAudioVoiceRef.trim() !== "",
    form.formAudioReferenceText.trim() !== "",
    form.formAudioThreads.trim() !== "",
  ].filter(Boolean).length;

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
      form.formCustomCmd.trim() !== "" ||
      (isRustingStrata &&
        (form.formStrataGpuBackend || strataTuningActiveCount > 0)) ||
      (isBetelgeuse && betelgeuseTuningActiveCount > 0) ||
      (isAudioCpp &&
        (form.formAudioFamily.trim() !== "" ||
          form.formAudioTask.trim() !== "" ||
          form.formAudioComputeBackend !== "" ||
          audioDefaultsActiveCount > 0)),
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
        ((form.formBackend === "llama.cpp" ||
          form.formBackend === "rustingstrata") &&
        variant
          ? readBenchmarkSuite(
              buildBenchmarkCacheKey({
                ctx: draftParsedCtx ?? defaultBenchCtx,
                filePath: model.filePath,
                sizeBytes: model.sizeBytes,
                variant,
                version: selectedVariantMeta?.installedVersion ?? "",
                cpuName: system?.cpuName,
                gpuName: live.device?.name,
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
      formStrataGpuBackend: "",
      formStrataKvHost: false,
      formStrataVramMarginMb: "",
      formStrataMtpDrafts: "",
      formStrataPleRows: "",
      formStrataArena: false,
      formStrataEnableWebui: false,
      formBetelgeuseProfile: "",
      formBetelgeuseMoeCacheMib: "",
      formBetelgeuseMoeCacheCpuShare: "",
      formBetelgeuseKvHostMib: "",
      formBetelgeuseGlimmerMode: "",
      formBetelgeuseDraft: "__auto__",
      formBetelgeusePle: "__auto__",
      formBetelgeusePrefillUbatch: "",
      formBetelgeusePrefillMinTokens: "",
      formBetelgeuseEnableDashboard: false,
      formAudioFamily: "",
      formAudioTask: "",
      formAudioComputeBackend: "",
      formAudioVoiceId: "",
      formAudioInstruct: "",
      formAudioLanguage: "",
      formAudioVoiceRef: "",
      formAudioReferenceText: "",
      formAudioThreads: "",
    });
  };

  const specItems: string[] = [
    model.task === "vision"
      ? "Chat · Vision"
      : model.task === "tts"
        ? "Audio · TTS"
        : model.task === "stt"
          ? "Audio · STT"
          : model.task.charAt(0).toUpperCase() + model.task.slice(1),
  ];
  if (model.detectedAudioFamily) {
    specItems.push(model.detectedAudioFamily);
  }
  if (model.detectedAudioVariant) {
    specItems.push(model.detectedAudioVariant);
  }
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

            {((model.backendId === "betelgeuse" &&
              model.betelgeuse?.enableDashboard &&
              betelgeuseDashboardUrl) ||
              (model.backendId === "rustingstrata" &&
                model.rustingstrata?.enableWebui &&
                strataWebuiUrl)) && (
              <button
                type="button"
                disabled={!routerStatus?.running || !isRunning}
                onClick={() => {
                  const targetUrl =
                    model.backendId === "betelgeuse"
                      ? betelgeuseDashboardUrl
                      : strataWebuiUrl;
                  if (targetUrl) openUrl(targetUrl).catch(() => {});
                }}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-xs font-medium text-[#cfd8e8] transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
                title={
                  routerStatus?.running && isRunning
                    ? model.backendId === "betelgeuse"
                      ? `Open Betelgeuse dashboard (${betelgeuseDashboardUrl})`
                      : `Open RustingStrata Web UI (${strataWebuiUrl})`
                    : "Load this model while the router is running to open its Web UI"
                }
              >
                <ExternalLink className="w-3.5 h-3.5 text-[#f5b038]" />
                <span>
                  {model.backendId === "betelgeuse"
                    ? "Open Dashboard"
                    : "Open Web UI"}
                </span>
              </button>
            )}

            {canTestAudio && model.routable && (
              <button
                type="button"
                onClick={() => onChangeDetailTab("audio-test")}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#261e12] hover:bg-[#332716] border border-[#f5a623]/35 text-xs font-medium text-[#f5b038] transition-colors cursor-pointer"
                title={
                  audioContract.mode === "stt"
                    ? "Test transcription with this model"
                    : "Synthesize and preview speech with this model"
                }
              >
                {audioContract.mode === "stt" ? (
                  <Mic className="w-3.5 h-3.5" />
                ) : (
                  <Volume2 className="w-3.5 h-3.5" />
                )}
                <span>
                  {audioContract.mode === "stt" ? "Test Audio" : "Test Speech"}
                </span>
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
                (isAudioModel
                  ? [
                      { id: "config", label: "Configuration" },
                      ...(canTestAudio
                        ? [
                            {
                              id: "audio-test" as DetailTab,
                              label:
                                audioContract.mode === "stt"
                                  ? "Test Audio"
                                  : "Test Speech",
                            },
                          ]
                        : []),
                      { id: "details", label: "Files & Info" },
                      { id: "yaml", label: "Model YAML" },
                    ]
                  : [
                      { id: "config", label: "Configuration" },
                      { id: "benchmark", label: "Benchmark" },
                      { id: "details", label: "Files & Info" },
                      { id: "yaml", label: "Model YAML" },
                    ]) as { id: DetailTab; label: string }[]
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
                  {tab.id === "benchmark" &&
                    (isBenchmarkRunningThisModel ||
                      isStrataCalibratingThisModel) && (
                      <span
                        className="w-1.5 h-1.5 rounded-full bg-[#f5a623] animate-pulse"
                        title={
                          isStrataCalibratingThisModel
                            ? "Calibration running"
                            : "Benchmark running"
                        }
                      />
                    )}
                  {tab.id === "benchmark" &&
                    !isBenchmarkRunningThisModel &&
                    !isStrataCalibratingThisModel &&
                    activeBenchmark && (
                      <span className="px-1.5 py-0.2 rounded bg-[#161e2b] border border-[#243045] text-[10px] font-mono text-[#9aa4b8]">
                        {activeBenchmark.bestDecode.toFixed(1)} t/s
                      </span>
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
              {isRustingStrata ? (
                rustingStrataArchCompat === false ? (
                  <div className="flex items-start gap-2.5 p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-200">
                    <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                    <span>
                      Architecture{" "}
                      <span className="font-mono">
                        {model.ggufMeta?.architecture}
                      </span>{" "}
                      is not supported by RustingStrata and will fail to load.
                      Use <span className="font-mono">llama.cpp</span> or{" "}
                      <span className="font-mono">ik_llama.cpp</span> instead.
                    </span>
                  </div>
                ) : activeVariantRuntimeStatus?.level === "warning" ? (
                  <div className="flex items-start gap-2.5 p-3 rounded-xl bg-amber-500/8 border border-amber-500/25 text-xs text-amber-200/90">
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                    <span>{activeVariantRuntimeStatus.message}</span>
                  </div>
                ) : null
              ) : isBetelgeuse ? (
                activeVariantRuntimeStatus?.level === "warning" ? (
                  <div className="flex items-start gap-2.5 p-3 rounded-xl bg-amber-500/8 border border-amber-500/25 text-xs text-amber-200/90">
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                    <span>{activeVariantRuntimeStatus.message}</span>
                  </div>
                ) : null
              ) : (
                <>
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
                </>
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
                      onChange={(val) => {
                        const nextPatch: Partial<LocalModelFormState> = {
                          formBackend: val,
                          formVariant: "",
                        };
                        if (val === "rustingstrata") {
                          if (
                            form.formGpuOffloadMode === "all" ||
                            form.formGpuOffloadMode === "manual"
                          ) {
                            nextPatch.formGpuOffloadMode = "auto-fit";
                            nextPatch.formGpuLayers = "";
                          }
                          if (form.formKvCache === "nvfp4") {
                            nextPatch.formKvCache = "";
                          }
                        } else if (val === "betelgeuse") {
                          if (
                            form.formKvCache &&
                            form.formKvCache !== "q8_0" &&
                            form.formKvCache !== "q4_0" &&
                            form.formKvCache !== "nvfp4"
                          ) {
                            nextPatch.formKvCache = "";
                          }
                        } else if (
                          form.formKvCache === "q2" ||
                          form.formKvCache === "nvfp4"
                        ) {
                          nextPatch.formKvCache = "";
                        }
                        patch(nextPatch);
                      }}
                      options={compatibleBackendSelectOptions}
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

                  {llamaOnlyFlagsInStrata && (
                    <div className="sm:col-span-2 flex items-start justify-between gap-2.5 p-2.5 rounded-lg bg-rose-500/10 border border-rose-500/30 text-[11px] text-rose-200 leading-snug">
                      <div className="flex items-start gap-2">
                        <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
                        <span>
                          Additional CLI Arguments still contain{" "}
                          <span className="font-mono">llama.cpp</span> flags
                          (such as{" "}
                          <span className="font-mono">--flash-attn</span>) that
                          RustingStrata rejects on startup.
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          patch({
                            formExtraArgs: stripLlamaOnlyFlagsForStrata(
                              form.formExtraArgs,
                            ),
                          })
                        }
                        className="shrink-0 px-2.5 py-1 rounded-md bg-rose-500/20 hover:bg-rose-500/30 border border-rose-400/40 text-[11px] font-medium text-rose-100 transition-colors cursor-pointer"
                      >
                        Remove flags
                      </button>
                    </div>
                  )}

                  {isBetelgeuse && !form.formCustomCmd.trim() && (
                    <div className="sm:col-span-2 rounded-xl bg-[#111620] border border-[#222c3e] p-3 flex items-start justify-between gap-3 flex-wrap">
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-xs font-medium text-[#e6ecf5]">
                            Betelgeuse Auto-Configuration
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded-full text-[10px] font-medium border ${
                              betelgeuseSupportTier !== "generic"
                                ? "bg-emerald-500/12 text-emerald-300 border-emerald-500/25"
                                : "bg-[#18202e] text-[#9aa4b8] border-[#253046]"
                            }`}
                          >
                            {betelgeuseSupportTier === "qwen4"
                              ? "Validated · Qwen4"
                              : betelgeuseSupportTier === "glimmer"
                                ? "Validated · Muse-Glimmer"
                                : "Generic GGUF"}
                          </span>
                        </div>
                        <p className="text-[11px] text-[#8b95aa] font-mono">
                          {betelgeuseAutoPreview.resolvedProfile ===
                          "glimmer" ? (
                            <>
                              Profile: glimmer ({form.formBetelgeuseGlimmerMode || betelgeuseAutoPreview.autoGlimmerMode}) · 256K BasinKV · native packed engine
                            </>
                          ) : betelgeuseAutoPreview.resolvedProfile ===
                              "qwen4-fast" ||
                            betelgeuseAutoPreview.resolvedProfile ===
                              "qwen4-basinkv" ? (
                            <>
                              Profile: {betelgeuseAutoPreview.resolvedProfile} ·{" "}
                              {betelgeuseAutoPreview.primaryGpuVramMib > 0
                                ? `${Math.round(betelgeuseAutoPreview.primaryGpuVramMib / 1024)} GiB VRAM → `
                                : ""}
                              cache{" "}
                              {form.formBetelgeuseMoeCacheMib.trim() ||
                                betelgeuseAutoPreview.autoMoeCacheMib}{" "}
                              MiB · {betelgeuseAutoPreview.autoThreads} threads ·
                              --fit off
                            </>
                          ) : (
                            <>
                              Profile: generic · {betelgeuseAutoPreview.autoThreads} threads · no forced --fit override
                            </>
                          )}
                        </p>
                      </div>
                      {onBrowseDiscoverAuthor && (
                        <button
                          type="button"
                          onClick={() =>
                            onBrowseDiscoverAuthor("Betelgeuse-AI")
                          }
                          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-[11px] font-medium text-[#cfd8e8] hover:text-[#f5b038] transition-colors cursor-pointer shrink-0"
                          title="Search Betelgeuse-AI GGUF models in Discover"
                        >
                          <Globe className="w-3 h-3 text-[#f5b038]" />
                          <span>Browse Betelgeuse-AI in Discover</span>
                        </button>
                      )}
                    </div>
                  )}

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
                            isBetelgeuse
                              ? betelgeuseAutoPreview.resolvedProfile ===
                                "glimmer"
                                ? "Auto (262,144 BasinKV)"
                                : betelgeuseAutoPreview.resolvedProfile ===
                                    "qwen4-basinkv"
                                  ? "Auto (65,536 BasinKV)"
                                  : betelgeuseAutoPreview.resolvedProfile ===
                                      "qwen4-fast"
                                    ? "Auto (16,384 · >32K switches to BasinKV)"
                                    : nativeCtx
                                      ? `Auto (native ${nativeCtx.toLocaleString()})`
                                      : "Default (model native)"
                              : isRustingStrata
                                ? rustingStrataDefaultsToNativeCtx(
                                    model.ggufMeta?.architecture,
                                  )
                                  ? nativeCtx
                                    ? `Auto (native ${nativeCtx.toLocaleString()})`
                                    : "Default (model native)"
                                  : "Default (4,096)"
                                : nativeCtx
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
                          {isRustingStrata ? "Compute Mode" : "GPU Offload"}
                        </label>
                        {isRustingStrata ? (
                          <Select
                            value={
                              form.formGpuOffloadMode === "cpu"
                                ? "cpu"
                                : form.formStrataGpuBackend || "auto"
                            }
                            onChange={(val) => {
                              if (val === "cpu") {
                                patch({
                                  formGpuOffloadMode: "cpu",
                                  formGpuLayers: "",
                                  formStrataGpuBackend: "",
                                });
                              } else {
                                patch({
                                  formGpuOffloadMode: "auto-fit",
                                  formGpuLayers: "",
                                  formStrataGpuBackend:
                                    val === "auto"
                                      ? ""
                                      : (val as RustingStrataGpuBackend),
                                });
                              }
                            }}
                            options={[
                              {
                                value: "auto",
                                label: "GPU · Auto (CUDA → Vulkan)",
                              },
                              {
                                value: "cuda",
                                label: "GPU · CUDA (--backend cuda)",
                              },
                              {
                                value: "vulkan",
                                label: "GPU · Vulkan (--backend vulkan)",
                              },
                              {
                                value: "hip",
                                label: "GPU · HIP (--backend hip)",
                              },
                              {
                                value: "cpu",
                                label: "CPU only (--fast-cpu)",
                              },
                            ]}
                          />
                        ) : (
                          <>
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
                                  label: isBetelgeuse
                                    ? betelgeuseAutoPreview.resolvedProfile ===
                                      "generic"
                                      ? "Auto (Betelgeuse default)"
                                      : "Auto (Betelgeuse profile · --fit off)"
                                    : supportsFitFlag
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
                          </>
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
                          options={
                            isRustingStrata
                              ? [
                                  {
                                    value: "",
                                    label: "Default (FP16)",
                                    hint: speedHints.kv["f16"],
                                  },
                                  {
                                    value: "q8_0",
                                    label: "Balanced (Q8)",
                                    hint: speedHints.kv["q8_0"],
                                  },
                                  {
                                    value: "q5",
                                    label: "Medium (Q5)",
                                    hint: speedHints.kv["q5"],
                                  },
                                  {
                                    value: "q4_0",
                                    label: "Compact (Q4)",
                                    hint: speedHints.kv["q4_0"],
                                  },
                                  {
                                    value: "q2",
                                    label: "Ultra-compact (Q2)",
                                    hint: speedHints.kv["q2"],
                                  },
                                  {
                                    value: "turbo4",
                                    label: "TurboQuant 4-bit (turbo4)",
                                    hint: speedHints.kv["turbo4"],
                                  },
                                  {
                                    value: "turbo3",
                                    label: "TurboQuant 3-bit (turbo3)",
                                    hint: speedHints.kv["turbo3"],
                                  },
                                  {
                                    value: "turbo2",
                                    label: "TurboQuant 2-bit (turbo2)",
                                    hint: speedHints.kv["turbo2"],
                                  },
                                  ...(form.formKvCache &&
                                  (form.formKvCache === "turbo4-3" ||
                                    form.formKvCache === "turbo4-2" ||
                                    form.formKvCache === "turbo3-2")
                                    ? [
                                        {
                                          value: form.formKvCache,
                                          label: `TurboQuant (${form.formKvCache})`,
                                        },
                                      ]
                                    : []),
                                ]
                              : isBetelgeuse
                                ? [
                                    {
                                      value: "",
                                      label:
                                        betelgeuseAutoPreview.resolvedProfile ===
                                        "qwen4-basinkv"
                                          ? "Auto (NVFP4 BasinKV)"
                                          : betelgeuseAutoPreview.resolvedProfile ===
                                              "qwen4-fast"
                                            ? "Auto (Q4_0 + Flash Attn)"
                                            : "Auto (Profile default)",
                                    },
                                    {
                                      value: "nvfp4",
                                      label: "NVFP4 (BasinKV host-backed)",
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
                                  ]
                                : [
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
                                  ]
                          }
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

                  {isAudioCpp && !form.formCustomCmd.trim() && (
                    <>
                      <div>
                        <label className="block text-xs text-[#8b95aa] mb-1.5">
                          Compute Backend
                        </label>
                        <Select
                          value={form.formAudioComputeBackend}
                          onChange={(val) =>
                            patch({
                              formAudioComputeBackend:
                                val as "" | AudioCppComputeBackend,
                            })
                          }
                          options={[
                            { value: "", label: "Auto (from variant)" },
                            { value: "cuda", label: "CUDA (--backend cuda)" },
                            {
                              value: "vulkan",
                              label: "Vulkan (--backend vulkan)",
                            },
                            { value: "cpu", label: "CPU (--backend cpu)" },
                            {
                              value: "cpu-optimized",
                              label: "CPU · Optimized x86 (optimized_v1)",
                            },
                          ]}
                        />
                      </div>

                      <div>
                        <div className="flex items-center justify-between mb-1.5">
                          <label className="block text-xs text-[#8b95aa]">
                            Model Family &amp; Task
                          </label>
                          {model.detectedAudioFamily && (
                            <button
                              type="button"
                              onClick={() =>
                                setAudioFamilyOverrideOpen((v) => !v)
                              }
                              className="text-[11px] text-[#7c879c] hover:text-[#f5b038] cursor-pointer transition-colors"
                            >
                              {audioFamilyOverrideOpen ? "Done" : "Override"}
                            </button>
                          )}
                        </div>
                        {!audioFamilyOverrideOpen && effectiveAudioFamily ? (
                          <div className="px-3 py-2 rounded-lg bg-[#111620] border border-[#1e2636] text-xs font-mono text-[#cfd8e8] flex items-center justify-between gap-2">
                            <span className="truncate">
                              {effectiveAudioFamily} · {effectiveAudioTask}
                            </span>
                            <span className="text-[10px] text-emerald-400 shrink-0">
                              Auto
                            </span>
                          </div>
                        ) : (
                          <div className="grid grid-cols-[1fr_92px] gap-2">
                            <Select
                              value={form.formAudioFamily}
                              onChange={(val) =>
                                patch({ formAudioFamily: val })
                              }
                              options={[
                                ...(model.detectedAudioFamily
                                  ? [
                                      {
                                        value: "",
                                        label: `Auto · ${model.detectedAudioFamily}`,
                                      },
                                    ]
                                  : [
                                      {
                                        value: "",
                                        label: "Select family…",
                                      },
                                    ]),
                                ...AUDIOCPP_FAMILIES,
                              ]}
                            />
                            <Select
                              value={form.formAudioTask}
                              onChange={(val) => patch({ formAudioTask: val })}
                              options={[
                                {
                                  value: "",
                                  label: `Auto (${model.detectedAudioTask ?? "tts"})`,
                                },
                                { value: "tts", label: "tts" },
                                { value: "asr", label: "asr" },
                                { value: "clone", label: "clone" },
                                { value: "design", label: "design" },
                              ]}
                            />
                          </div>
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

              {/* Section 2.6: Betelgeuse Tuning (Collapsed when default) */}
              {isBetelgeuse && !form.formCustomCmd.trim() && (
                <div className="rounded-xl border border-[#1e2636] bg-[#0e131d] overflow-hidden">
                  <button
                    type="button"
                    aria-expanded={betelgeuseTuningOpen}
                    onClick={() => setBetelgeuseTuningOpen((v) => !v)}
                    className="w-full flex items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[#131a27] transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <SlidersHorizontal className="w-3.5 h-3.5 text-[#7c879c] shrink-0" />
                      <span className="text-xs font-medium text-[#dce4f2]">
                        Betelgeuse tuning
                      </span>
                      <span className="text-[11px] text-[#687389] truncate">
                        Profile, expert cache, BasinKV, DFlash-2 / Glimmer draft
                        &amp; dashboard
                      </span>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      {betelgeuseTuningActiveCount > 0 && (
                        <span className="px-1.5 py-0.5 rounded bg-[#261e12] border border-[#f5a623]/30 text-[10px] font-mono text-[#f5b038]">
                          {betelgeuseTuningActiveCount} active
                        </span>
                      )}
                      <ChevronRight
                        className={`w-4 h-4 text-[#7c879c] transition-transform ${
                          betelgeuseTuningOpen
                            ? "rotate-90 text-[#f5b038]"
                            : ""
                        }`}
                      />
                    </div>
                  </button>

                  {betelgeuseTuningOpen && (
                    <div className="px-4 pb-4 pt-3 border-t border-[#1c2332] space-y-4">
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                          <label className="block text-xs text-[#8b95aa] mb-1.5">
                            Execution Profile
                          </label>
                          <Select
                            value={form.formBetelgeuseProfile}
                            onChange={(val) =>
                              patch({
                                formBetelgeuseProfile:
                                  val as "" | BetelgeuseProfile,
                              })
                            }
                            options={[
                              {
                                value: "",
                                label: `Auto (${betelgeuseAutoPreview.resolvedProfile})`,
                              },
                              {
                                value: "qwen4-fast",
                                label: "Qwen4 Fast (≤32K · legacy cache)",
                              },
                              {
                                value: "qwen4-basinkv",
                                label: "Qwen4 BasinKV (NVFP4 host KV · long ctx)",
                              },
                              {
                                value: "glimmer",
                                label: "Muse-Glimmer Packed (--glimmer-mode)",
                              },
                              {
                                value: "generic",
                                label: "Generic GGUF (standard bel-server)",
                              },
                            ]}
                          />
                        </div>

                        {betelgeuseAutoPreview.resolvedProfile === "glimmer" ? (
                          <div>
                            <label className="block text-xs text-[#8b95aa] mb-1.5">
                              Glimmer Mode (--glimmer-mode)
                            </label>
                            <Select
                              value={form.formBetelgeuseGlimmerMode}
                              onChange={(val) =>
                                patch({
                                  formBetelgeuseGlimmerMode:
                                    val as "" | BetelgeuseGlimmerMode,
                                })
                              }
                              options={[
                                {
                                  value: "",
                                  label: `Auto (${betelgeuseAutoPreview.autoGlimmerMode})`,
                                },
                                {
                                  value: "agent",
                                  label: "Agent · DFlash-2 mix (recommended)",
                                },
                                {
                                  value: "da2",
                                  label: "DA2 · Long / 1M context",
                                },
                                {
                                  value: "solo",
                                  label: "SoloSpec F16 adapter",
                                },
                                { value: "base", label: "Base (no drafter)" },
                              ]}
                            />
                          </div>
                        ) : (
                          <div>
                            <label className="block text-xs text-[#8b95aa] mb-1.5">
                              MoE Expert Cache (--moe-cache-mib)
                            </label>
                            <input
                              type="number"
                              min={0}
                              step={256}
                              value={form.formBetelgeuseMoeCacheMib}
                              onChange={(e) =>
                                patch({
                                  formBetelgeuseMoeCacheMib: e.target.value,
                                })
                              }
                              placeholder={`Auto (${betelgeuseAutoPreview.autoMoeCacheMib} MiB)`}
                              className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                            />
                          </div>
                        )}

                        {betelgeuseAutoPreview.resolvedProfile !==
                          "glimmer" && (
                          <>
                            <div>
                              <label className="block text-xs text-[#8b95aa] mb-1.5">
                                CPU Miss Share (--moe-cache-cpu-share)
                              </label>
                              <input
                                type="number"
                                min={0}
                                max={1}
                                step={0.05}
                                value={form.formBetelgeuseMoeCacheCpuShare}
                                onChange={(e) =>
                                  patch({
                                    formBetelgeuseMoeCacheCpuShare:
                                      e.target.value,
                                  })
                                }
                                placeholder="0 (GPU upload default)"
                                className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                              />
                            </div>

                            <div>
                              <label className="block text-xs text-[#8b95aa] mb-1.5">
                                BasinKV Host Cache (--kv-host-mib)
                              </label>
                              <input
                                type="number"
                                min={0}
                                step={64}
                                value={form.formBetelgeuseKvHostMib}
                                onChange={(e) =>
                                  patch({
                                    formBetelgeuseKvHostMib: e.target.value,
                                  })
                                }
                                placeholder={
                                  betelgeuseAutoPreview.resolvedProfile ===
                                  "qwen4-basinkv"
                                    ? "256 (BasinKV auto)"
                                    : "Disabled (or MiB)"
                                }
                                className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                              />
                            </div>

                            <div>
                              <label className="block text-xs text-[#8b95aa] mb-1.5">
                                Phase Prefill Min Tokens
                              </label>
                              <input
                                type="number"
                                min={0}
                                step={1024}
                                value={form.formBetelgeusePrefillMinTokens}
                                onChange={(e) =>
                                  patch({
                                    formBetelgeusePrefillMinTokens:
                                      e.target.value,
                                  })
                                }
                                placeholder={
                                  betelgeuseAutoPreview.resolvedProfile ===
                                  "qwen4-basinkv"
                                    ? "Auto (32768 LONG)"
                                    : "Auto (4096 FAST)"
                                }
                                className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                              />
                            </div>

                            <div>
                              <label className="block text-xs text-[#8b95aa] mb-1.5">
                                Phase Prefill uBatch (--prefill-ubatch)
                              </label>
                              <input
                                type="number"
                                min={0}
                                step={512}
                                value={form.formBetelgeusePrefillUbatch}
                                onChange={(e) =>
                                  patch({
                                    formBetelgeusePrefillUbatch: e.target.value,
                                  })
                                }
                                placeholder="Auto (2048 FAST / unset LONG)"
                                className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                              />
                            </div>
                          </>
                        )}
                      </div>

                      <div>
                        <label className="block text-xs text-[#8b95aa] mb-1.5">
                          Speculative Draft / Adapter GGUF
                        </label>
                        <div className="flex items-center gap-2">
                          <div className="flex-1 min-w-0">
                            <Select
                              value={form.formBetelgeuseDraft}
                              onChange={(val) =>
                                patch({ formBetelgeuseDraft: val })
                              }
                              options={[
                                {
                                  value: "__auto__",
                                  label: model.detectedDraftPath
                                    ? `Auto · ${model.detectedDraftPath.split(/[\\/]/).pop()} (${model.detectedDraftKind ?? "draft"})`
                                    : "Auto (none detected)",
                                },
                                ...(model.availableDraftFiles ?? []).map(
                                  (f) => ({
                                    value: f.path,
                                    label: `${f.fileName} (${f.kind}, ${formatBytes(f.sizeBytes)})`,
                                  }),
                                ),
                                ...(form.formBetelgeuseDraft !== "__auto__" &&
                                form.formBetelgeuseDraft !== "__disabled__" &&
                                !(model.availableDraftFiles ?? []).some(
                                  (f) => f.path === form.formBetelgeuseDraft,
                                )
                                  ? [
                                      {
                                        value: form.formBetelgeuseDraft,
                                        label:
                                          form.formBetelgeuseDraft
                                            .split(/[\\/]/)
                                            .pop() || form.formBetelgeuseDraft,
                                      },
                                    ]
                                  : []),
                                {
                                  value: "__disabled__",
                                  label: "Disabled (no speculative draft)",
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
                                  {
                                    name: "GGUF Draft Model",
                                    extensions: ["gguf"],
                                  },
                                ],
                              });
                              if (typeof picked === "string" && picked.trim()) {
                                patch({ formBetelgeuseDraft: picked.trim() });
                              }
                            }}
                            className="px-3 py-2 rounded-lg bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-xs text-[#c5cfe0] shrink-0 cursor-pointer transition-colors"
                          >
                            Browse
                          </button>
                        </div>
                      </div>

                      <div className="rounded-xl bg-[#111620] border border-[#1e2636] p-3.5 space-y-2.5">
                        <button
                          type="button"
                          role="switch"
                          aria-checked={form.formBetelgeuseEnableDashboard}
                          onClick={() =>
                            patch({
                              formBetelgeuseEnableDashboard:
                                !form.formBetelgeuseEnableDashboard,
                            })
                          }
                          className="w-full flex items-center justify-between gap-3 text-left cursor-pointer"
                        >
                          <div>
                            <div className="text-xs font-medium text-[#e6ecf5]">
                              Embedded /betelgeuse Web Dashboard
                            </div>
                            <p className="text-[11px] text-[#6e798f] mt-0.5">
                              Serve Betelgeuse&apos;s live telemetry dashboard
                              (omits <span className="font-mono">--no-webui</span>
                              ). Off by default for minimal overhead.
                            </p>
                          </div>
                          <span
                            className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center shrink-0 ${
                              form.formBetelgeuseEnableDashboard
                                ? "bg-[#f5a623]"
                                : "bg-[#242d3e]"
                            }`}
                          >
                            <span
                              className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                                form.formBetelgeuseEnableDashboard
                                  ? "translate-x-4"
                                  : "translate-x-0"
                              }`}
                            />
                          </span>
                        </button>
                        {form.formBetelgeuseEnableDashboard &&
                          betelgeuseDashboardUrl && (
                            <div className="flex items-center justify-between gap-2 pt-2 border-t border-[#1b2232] text-[11px]">
                              <span className="text-[#7c879c] font-mono truncate">
                                {betelgeuseDashboardUrl}
                              </span>
                              <button
                                type="button"
                                disabled={
                                  !routerStatus?.running ||
                                  !isRunning ||
                                  !model.betelgeuse?.enableDashboard
                                }
                                onClick={() =>
                                  openUrl(betelgeuseDashboardUrl).catch(
                                    () => {},
                                  )
                                }
                                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-[#cfd8e8] hover:text-[#f5b038] transition-colors cursor-pointer shrink-0 disabled:opacity-45 disabled:cursor-not-allowed"
                                title={
                                  !model.betelgeuse?.enableDashboard
                                    ? "Save configuration and reload the model first"
                                    : !routerStatus?.running || !isRunning
                                      ? "Load the model while the router is running to open its dashboard"
                                      : "Open Betelgeuse dashboard in your browser"
                                }
                              >
                                <ExternalLink className="w-3 h-3" />
                                <span>Open in browser</span>
                              </button>
                            </div>
                          )}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Section 2.5: RustingStrata Tuning (Collapsed when default) */}
              {isRustingStrata && !form.formCustomCmd.trim() && (
                <div className="rounded-xl border border-[#1e2636] bg-[#0e131d] overflow-hidden">
                  <button
                    type="button"
                    aria-expanded={strataTuningOpen}
                    onClick={() => setStrataTuningOpen((v) => !v)}
                    className="w-full flex items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[#131a27] transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <SlidersHorizontal className="w-3.5 h-3.5 text-[#7c879c] shrink-0" />
                      <span className="text-xs font-medium text-[#dce4f2]">
                        RustingStrata tuning
                      </span>
                      <span className="text-[11px] text-[#687389] truncate">
                        Host KV cache, VRAM margin, MTP drafts, PLE reads &amp;
                        arena
                      </span>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      {strataTuningActiveCount > 0 && (
                        <span className="px-1.5 py-0.5 rounded bg-[#261e12] border border-[#f5a623]/30 text-[10px] font-mono text-[#f5b038]">
                          {strataTuningActiveCount} active
                        </span>
                      )}
                      <ChevronRight
                        className={`w-4 h-4 text-[#7c879c] transition-transform ${
                          strataTuningOpen ? "rotate-90 text-[#f5b038]" : ""
                        }`}
                      />
                    </div>
                  </button>

                  {strataTuningOpen && (
                    <div className="px-4 pb-4 pt-3 border-t border-[#1c2332] space-y-4">
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                          <label className="block text-xs text-[#8b95aa] mb-1.5">
                            KV Cache Placement (--kv-host)
                          </label>
                          <Select
                            value={form.formStrataKvHost ? "host" : "gpu"}
                            onChange={(val) =>
                              patch({ formStrataKvHost: val === "host" })
                            }
                            options={[
                              { value: "gpu", label: "GPU VRAM (default)" },
                              {
                                value: "host",
                                label: "Host RAM (--kv-host all)",
                              },
                            ]}
                          />
                          <p className="text-[11px] text-[#6e798f] mt-1">
                            Moving KV to host RAM frees VRAM for more GPU expert
                            slots.
                          </p>
                        </div>

                        <div>
                          <label className="block text-xs text-[#8b95aa] mb-1.5">
                            VRAM Margin (MB)
                          </label>
                          <input
                            type="number"
                            min={0}
                            step={64}
                            value={form.formStrataVramMarginMb}
                            onChange={(e) =>
                              patch({ formStrataVramMarginMb: e.target.value })
                            }
                            placeholder="512 (default)"
                            className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                          />
                          <p className="text-[11px] text-[#6e798f] mt-1">
                            Free VRAM floor per GPU via{" "}
                            <span className="font-mono text-[#9aa4b8]">
                              --vram-margin
                            </span>
                            .
                          </p>
                        </div>

                        <div>
                          <label className="block text-xs text-[#8b95aa] mb-1.5">
                            Speculative Decoding (--mtp)
                          </label>
                          <Select
                            value={form.formStrataMtpDrafts}
                            onChange={(val) =>
                              patch({ formStrataMtpDrafts: val })
                            }
                            options={[
                              { value: "", label: "Auto (calibrated / off)" },
                              { value: "0", label: "Off (0)" },
                              { value: "1", label: "1 draft" },
                              { value: "2", label: "2 drafts" },
                              { value: "3", label: "3 drafts" },
                              { value: "4", label: "4 drafts" },
                            ]}
                          />
                          {Number(form.slots) > 1 &&
                            form.formStrataMtpDrafts !== "" &&
                            form.formStrataMtpDrafts !== "0" && (
                              <p className="text-[11px] text-amber-300 mt-1">
                                RustingStrata disables MTP drafting when
                                Parallel Slots &gt; 1.
                              </p>
                            )}
                        </div>

                        <div>
                          <label className="block text-xs text-[#8b95aa] mb-1.5">
                            PLE Table Reads (--ple-rows)
                          </label>
                          <Select
                            value={form.formStrataPleRows}
                            onChange={(val) =>
                              patch({
                                formStrataPleRows:
                                  val as "" | RustingStrataPleRows,
                              })
                            }
                            options={[
                              { value: "", label: "Backend default" },
                              { value: "auto", label: "Auto (page cache)" },
                              { value: "ram", label: "Preload in RAM (ram)" },
                              {
                                value: "disk",
                                label: "Direct from disk (disk)",
                              },
                            ]}
                          />
                          <p className="text-[11px] text-[#6e798f] mt-1">
                            Controls n-gram table reads for Qwen4 / Qwen3.8
                            Flash-Next.
                          </p>
                        </div>
                      </div>

                      <div className="rounded-xl bg-[#111620] border border-[#1e2636] p-3.5">
                        <button
                          type="button"
                          role="switch"
                          aria-checked={form.formStrataArena}
                          onClick={() =>
                            patch({ formStrataArena: !form.formStrataArena })
                          }
                          className="w-full flex items-center justify-between gap-3 text-left cursor-pointer"
                        >
                          <div>
                            <div className="text-xs font-medium text-[#e6ecf5]">
                              Weight Arena (--arena)
                            </div>
                            <p className="text-[11px] text-[#6e798f] mt-0.5">
                              Load weights into anonymous RAM when 6 GiB+ is
                              free; pins memory for faster CUDA transfers.
                            </p>
                          </div>
                          <span
                            className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center shrink-0 ${
                              form.formStrataArena
                                ? "bg-[#f5a623]"
                                : "bg-[#242d3e]"
                            }`}
                          >
                            <span
                              className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                                form.formStrataArena
                                  ? "translate-x-4"
                                  : "translate-x-0"
                              }`}
                            />
                          </span>
                        </button>
                      </div>

                      <div className="rounded-xl bg-[#111620] border border-[#1e2636] p-3.5 space-y-2.5">
                        <button
                          type="button"
                          role="switch"
                          aria-checked={form.formStrataEnableWebui}
                          onClick={() =>
                            patch({
                              formStrataEnableWebui:
                                !form.formStrataEnableWebui,
                            })
                          }
                          className="w-full flex items-center justify-between gap-3 text-left cursor-pointer"
                        >
                          <div>
                            <div className="text-xs font-medium text-[#e6ecf5]">
                              Embedded Web UI
                            </div>
                            <p className="text-[11px] text-[#6e798f] mt-0.5">
                              Serve RustingStrata&apos;s built-in browser UI
                              (omits <span className="font-mono">--no-webui</span>
                              ). Off by default for minimal overhead.
                            </p>
                          </div>
                          <span
                            className={`w-9 h-5 rounded-full transition-colors p-0.5 flex items-center shrink-0 ${
                              form.formStrataEnableWebui
                                ? "bg-[#f5a623]"
                                : "bg-[#242d3e]"
                            }`}
                          >
                            <span
                              className={`w-4 h-4 rounded-full bg-white shadow-sm transition-transform ${
                                form.formStrataEnableWebui
                                  ? "translate-x-4"
                                  : "translate-x-0"
                              }`}
                            />
                          </span>
                        </button>
                        {form.formStrataEnableWebui && strataWebuiUrl && (
                          <div className="flex items-center justify-between gap-2 pt-2 border-t border-[#1b2232] text-[11px]">
                            <span className="text-[#7c879c] font-mono truncate">
                              {strataWebuiUrl}
                            </span>
                            <button
                              type="button"
                              disabled={
                                !routerStatus?.running ||
                                !isRunning ||
                                !model.rustingstrata?.enableWebui
                              }
                              onClick={() =>
                                openUrl(strataWebuiUrl).catch(() => {})
                              }
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-[#cfd8e8] hover:text-[#f5b038] transition-colors cursor-pointer shrink-0 disabled:opacity-45 disabled:cursor-not-allowed"
                              title={
                                !model.rustingstrata?.enableWebui
                                  ? "Save configuration and reload the model first"
                                  : !routerStatus?.running || !isRunning
                                    ? "Load the model while the router is running to open its Web UI"
                                    : "Open RustingStrata Web UI in your browser"
                              }
                            >
                              <ExternalLink className="w-3 h-3" />
                              <span>Open in browser</span>
                            </button>
                          </div>
                        )}
                      </div>

                      <div className="rounded-xl bg-[#111620] border border-[#1e2636] p-3.5 flex items-center justify-between gap-3 flex-wrap">
                        <div className="min-w-0 space-y-0.5">
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-medium text-[#e6ecf5]">
                              Engine Auto-Calibration
                            </span>
                            {isStrataCalibratingThisModel ? (
                              <span className="px-1.5 py-0.5 rounded-full text-[10px] font-medium bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30">
                                Running…
                              </span>
                            ) : strataCalibration?.exists &&
                              !strataCalibration.staleSize ? (
                              <span className="px-1.5 py-0.5 rounded-full text-[10px] font-medium bg-emerald-500/12 text-emerald-300 border border-emerald-500/25">
                                Calibrated
                              </span>
                            ) : strataCalibration?.staleSize ? (
                              <span className="px-1.5 py-0.5 rounded-full text-[10px] font-medium bg-amber-500/12 text-amber-300 border border-amber-500/25">
                                Stale
                              </span>
                            ) : (
                              <span className="px-1.5 py-0.5 rounded-full text-[10px] font-medium bg-[#18202e] text-[#8b95aa] border border-[#253046]">
                                Not calibrated
                              </span>
                            )}
                          </div>
                          <p className="text-[11px] text-[#6e798f]">
                            {strataCalibration?.exists &&
                            !strataCalibration.staleSize ? (
                              <>
                                Auto-applied on launch
                                {strataCalibration.chunk != null && (
                                  <span className="font-mono text-[#aeb8cb]">
                                    {" "}
                                    · chunk {strataCalibration.chunk}
                                  </span>
                                )}
                                {strataCalibration.mtp != null && (
                                  <span className="font-mono text-[#aeb8cb]">
                                    {" "}
                                    · mtp {strataCalibration.mtp}
                                  </span>
                                )}
                                {strataCalibration.threads != null && (
                                  <span className="font-mono text-[#aeb8cb]">
                                    {" "}
                                    · {strataCalibration.threads}T
                                  </span>
                                )}
                              </>
                            ) : (
                              "Run rustingstrata calibrate once to auto-tune chunk, MTP, threads & AVX-VNNI."
                            )}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => onChangeDetailTab("benchmark")}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222d40] border border-[#28344a] text-[11px] font-medium text-[#dce4f2] transition-colors cursor-pointer shrink-0"
                        >
                          <span>
                            {isStrataCalibratingThisModel
                              ? "View Progress"
                              : strataCalibration?.exists
                                ? "Manage Calibration"
                                : "Calibrate…"}
                          </span>
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Section 2.5b: audio.cpp Voice & Generation Defaults (Collapsed when default) */}
              {isAudioCpp && !form.formCustomCmd.trim() && (
                <div className="rounded-xl border border-[#1e2636] bg-[#0e131d] overflow-hidden">
                  <button
                    type="button"
                    aria-expanded={audioDefaultsOpen}
                    onClick={() => setAudioDefaultsOpen((v) => !v)}
                    className="w-full flex items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[#131a27] transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <SlidersHorizontal className="w-3.5 h-3.5 text-[#7c879c] shrink-0" />
                      <span className="text-xs font-medium text-[#dce4f2]">
                        Voice &amp; generation defaults
                      </span>
                      <span className="text-[11px] text-[#687389] truncate">
                        Default speaker, style instruction, language &amp;
                        threads
                      </span>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      {audioDefaultsActiveCount > 0 && (
                        <span className="px-1.5 py-0.5 rounded bg-[#261e12] border border-[#f5a623]/30 text-[10px] font-mono text-[#f5b038]">
                          {audioDefaultsActiveCount} active
                        </span>
                      )}
                      <ChevronRight
                        className={`w-4 h-4 text-[#7c879c] transition-transform ${
                          audioDefaultsOpen ? "rotate-90 text-[#f5b038]" : ""
                        }`}
                      />
                    </div>
                  </button>

                  {audioDefaultsOpen && (
                    <div className="px-4 pb-4 pt-3 border-t border-[#1c2332] space-y-4">
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        {(audioContract.supportsVoiceId ||
                          form.formAudioVoiceId.trim() !== "") && (
                          <div>
                            <label className="block text-xs text-[#8b95aa] mb-1.5">
                              Default Voice / Speaker (--voice-id)
                            </label>
                            {audioPresetVoices.length > 0 ? (
                              <Select
                                value={form.formAudioVoiceId}
                                onChange={(val) =>
                                  patch({ formAudioVoiceId: val })
                                }
                                options={[
                                  { value: "", label: "Model default" },
                                  ...audioPresetVoices,
                                  ...(form.formAudioVoiceId &&
                                  !audioPresetVoices.some(
                                    (v) => v.value === form.formAudioVoiceId,
                                  )
                                    ? [
                                        {
                                          value: form.formAudioVoiceId,
                                          label: form.formAudioVoiceId,
                                        },
                                      ]
                                    : []),
                                ]}
                              />
                            ) : (
                              <input
                                value={form.formAudioVoiceId}
                                onChange={(e) =>
                                  patch({ formAudioVoiceId: e.target.value })
                                }
                                placeholder="Optional default speaker ID"
                                className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                              />
                            )}
                            <p className="text-[11px] text-[#6e798f] mt-1">
                              Fallback when API requests omit{" "}
                              <span className="font-mono text-[#9aa4b8]">
                                voice
                              </span>
                              .
                            </p>
                          </div>
                        )}

                        {(audioContract.supportsLanguage ||
                          form.formAudioLanguage.trim() !== "") && (
                          <div>
                            <label className="block text-xs text-[#8b95aa] mb-1.5">
                              Default Language (--language)
                            </label>
                            <Select
                              value={form.formAudioLanguage}
                              onChange={(val) =>
                                patch({ formAudioLanguage: val })
                              }
                              options={audioContract.languages}
                            />
                          </div>
                        )}

                        {(audioContract.supportsInstruct ||
                          form.formAudioInstruct.trim() !== "") && (
                          <div className="sm:col-span-2">
                            <label className="block text-xs text-[#8b95aa] mb-1.5">
                              Default Style Instruction (--instruct)
                            </label>
                            <input
                              value={form.formAudioInstruct}
                              onChange={(e) =>
                                patch({ formAudioInstruct: e.target.value })
                              }
                              placeholder="e.g. Speak warmly and clearly"
                              className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                            />
                          </div>
                        )}

                        {(audioContract.supportsVoiceRef ||
                          form.formAudioVoiceRef.trim() !== "") && (
                          <div>
                            <label className="block text-xs text-[#8b95aa] mb-1.5">
                              Reference Voice WAV (--voice-ref)
                            </label>
                            <div className="flex gap-2">
                              <input
                                value={form.formAudioVoiceRef}
                                onChange={(e) =>
                                  patch({ formAudioVoiceRef: e.target.value })
                                }
                                placeholder="Optional WAV for voice cloning"
                                className="flex-1 min-w-0 px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                              />
                              <button
                                type="button"
                                onClick={async () => {
                                  const picked = await openDialog({
                                    multiple: false,
                                    filters: [
                                      { name: "WAV Audio", extensions: ["wav"] },
                                    ],
                                  });
                                  if (typeof picked === "string") {
                                    patch({ formAudioVoiceRef: picked });
                                  }
                                }}
                                className="px-3 py-2 rounded-lg bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-xs text-[#c5cfe0] shrink-0 cursor-pointer"
                              >
                                Browse
                              </button>
                            </div>
                          </div>
                        )}

                        <div>
                          <label className="block text-xs text-[#8b95aa] mb-1.5">
                            CPU Threads (--threads)
                          </label>
                          <input
                            type="number"
                            min={1}
                            max={256}
                            value={form.formAudioThreads}
                            onChange={(e) =>
                              patch({ formAudioThreads: e.target.value })
                            }
                            placeholder="Default (4)"
                            className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                          />
                        </div>

                        {form.formAudioVoiceRef.trim() && (
                          <div className="sm:col-span-2">
                            <label className="block text-xs text-[#8b95aa] mb-1.5">
                              Reference Audio Transcript (--reference-text)
                            </label>
                            <input
                              value={form.formAudioReferenceText}
                              onChange={(e) =>
                                patch({
                                  formAudioReferenceText: e.target.value,
                                })
                              }
                              placeholder="Exact words spoken in the reference WAV"
                              className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                            />
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}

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
                          isRustingStrata
                            ? "Example: --backend vulkan --kv-host all --threads 8"
                            : supportsLlmFlags
                              ? "Example: --flash-attn on --threads 8"
                              : "Optional CLI flags passed to the backend binary"
                        }
                        className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
                      />
                      {llamaOnlyFlagsInStrata && (
                        <div className="flex items-start justify-between gap-2.5 mt-2 p-2.5 rounded-lg bg-rose-500/10 border border-rose-500/30 text-[11px] text-rose-200 leading-snug">
                          <div className="flex items-start gap-2">
                            <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
                            <span>
                              Detected{" "}
                              <span className="font-mono">llama.cpp</span> flags
                              that RustingStrata does not recognize (e.g.{" "}
                              <span className="font-mono">--flash-attn</span>,{" "}
                              <span className="font-mono">-ctk</span>,{" "}
                              <span className="font-mono">-ngl</span>,{" "}
                              <span className="font-mono">--n-cpu-moe</span>,{" "}
                              <span className="font-mono">-c</span>). Remove
                              them before launching.
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() =>
                              patch({
                                formExtraArgs: stripLlamaOnlyFlagsForStrata(
                                  form.formExtraArgs,
                                ),
                              })
                            }
                            className="shrink-0 px-2.5 py-1 rounded-md bg-rose-500/20 hover:bg-rose-500/30 border border-rose-400/40 text-[11px] font-medium text-rose-100 transition-colors cursor-pointer"
                          >
                            Remove flags
                          </button>
                        </div>
                      )}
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

          {/* TEST AUDIO TAB */}
          {detailTab === "audio-test" && canTestAudio && (
            <ModelAudioTestTab
              model={model}
              isRunning={isRunning}
              effectiveFamily={effectiveAudioFamily}
              effectiveAudioTask={effectiveAudioTask}
              onGoToBackends={onGoToBackends}
              onGoToConfig={() => onChangeDetailTab("config")}
            />
          )}

          {/* BENCHMARK TAB */}
          {detailTab === "benchmark" && (
            <ModelBenchmarkTab
              model={model}
              backend={form.formBackend}
              variant={variant}
              installedVariants={selectedBackendVariants}
              version={selectedVariantMeta?.installedVersion ?? ""}
              caps={activeVariantCliCaps}
              system={system}
              draftCtx={draftParsedCtx}
              draftSlots={Number(form.slots) || 1}
              draftGpuLayers={
                computeGpuLayersAndFit(
                  form.formGpuOffloadMode,
                  form.formGpuLayers,
                ).gpuLayers
              }
              draftMmproj={form.formMmproj}
              draftStrata={draftStrataOpts}
              onApplyStrata={(next) => {
                patch({
                  formGpuOffloadMode: next?.gpuBackend
                    ? "auto-fit"
                    : form.formGpuOffloadMode,
                  formGpuLayers: next?.gpuBackend ? "" : form.formGpuLayers,
                  formStrataGpuBackend: next?.gpuBackend ?? "",
                  formStrataKvHost: Boolean(next?.kvHost),
                  formStrataArena: Boolean(next?.arena),
                });
                if (next?.kvHost || next?.arena) {
                  setStrataTuningOpen(true);
                }
              }}
              formVariant={form.formVariant}
              setFormVariant={(v) => patch({ formVariant: v })}
              kvCache={form.formKvCache}
              setKvCache={(v) => patch({ formKvCache: v })}
              args={form.formExtraArgs}
              setArgs={(v) => patch({ formExtraArgs: v })}
              hasCustomCmd={Boolean(form.formCustomCmd.trim())}
              onSuiteChange={setBenchmarkSuite}
              onGoToBackends={onGoToBackends}
              onGoToConfig={() => onChangeDetailTab("config")}
            />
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
