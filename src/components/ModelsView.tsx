import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Box,
  Download,
  Globe,
  HardDrive,
  Heart,
  Lock,
  Play,
  RefreshCw,
  Search,
  Square,
  Star,
  X,
} from "lucide-react";
import { api } from "../api";
import { type BackendOption } from "../lib/backendCompatibility";
import { type Options } from "../lib/advisor/browser";
import { estimateModelMemory, LLM_FLAG_BACKENDS } from "../lib/advisor/memory";
import { assessModelForHardware } from "../lib/modelAdvisor";
import { ConfirmDialog } from "./ConfirmDialog";
import { Select } from "./Select";
import {
  countActiveDiscoverFilters,
  DEFAULT_DISCOVER_FILTERS,
  DiscoverFilterPopover,
  formatContextShort,
  getActiveFilterChips,
  toHfSearchFilters,
  type DiscoverFilterState,
} from "./models/DiscoverFilterPopover";
import { DiscoverModelDetail } from "./models/DiscoverModelDetail";
import {
  buildAudioCppOptionsFromForm,
  buildBetelgeuseOptionsFromForm,
  buildFormFromModel,
  buildRustingStrataOptionsFromForm,
  computeGpuLayersAndFit,
  isModelFormDirty,
  LocalModelDetail,
  type DetailTab,
  type LocalModelFormState,
} from "./models/LocalModelDetail";
import { FIT_DOT_CLASSES, getFitAssessment } from "./models/modelUtils";
import {
  formatBytes,
  formatCount,
  type BackendsPayload,
  type ConcurrencyMode,
  type HfModelDetail,
  type HfModelSummary,
  type LocalModel,
  type ModelOverride,
  type RouterStatus,
  type SystemSnapshot,
  type TrackedDownload,
} from "../types";

interface ModelsViewProps {
  isActive?: boolean;
  localModels: LocalModel[];
  backends: BackendsPayload | null;
  routerStatus: RouterStatus | null;
  system: SystemSnapshot | null;
  downloads: Record<string, TrackedDownload>;
  concurrencyMode: ConcurrencyMode;
  searchFocusTick: number;
  onRefreshModels: () => void;
  onSaveOverride: (ov: ModelOverride) => Promise<void>;
  onDeleteModel: (modelId: string, filePath: string) => Promise<void>;
  onLoadModel: (modelId: string) => Promise<void>;
  onUnloadModel: (modelId: string) => Promise<void>;
  onDownloadHfFile: (
    repoId: string,
    filename: string,
    expectedSize: number,
    propagate?: boolean,
  ) => Promise<void>;
  onDownloadHfRepoBundle?: (repoId: string) => Promise<void>;
  onCancelDownload: (id: string) => void;
  onOpenFolder: (path: string) => void;
  onGoToBackends: () => void;
  onGoToSettings?: () => void;
  onChatWithModel?: (modelId: string) => void;
  onDirtyChange?: (dirty: boolean) => void;
}

type ViewMode = "library" | "discover";
type TaskFilter = "all" | "chat" | "vision" | "tts" | "stt" | "audio" | "image" | "embed";
type HfFormatFilter = "gguf" | "audiocpp" | "whisper" | "onnx" | "all";
type LocalSort = "runtime" | "name" | "size-desc" | "size-asc";
type HfSort = "downloads" | "likes" | "lastModified" | "trendingScore";

const EMPTY_FORM: LocalModelFormState = {
  formBackend: "llama.cpp",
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
};

export const ModelsView: React.FC<ModelsViewProps> = ({
  isActive = true,
  localModels,
  backends,
  routerStatus,
  system,
  downloads,
  concurrencyMode,
  searchFocusTick,
  onRefreshModels,
  onSaveOverride,
  onDeleteModel,
  onLoadModel,
  onUnloadModel,
  onDownloadHfFile,
  onDownloadHfRepoBundle,
  onCancelDownload,
  onOpenFolder,
  onGoToBackends,
  onGoToSettings,
  onChatWithModel,
  onDirtyChange,
}) => {
  const searchInputRef = useRef<HTMLInputElement>(null);

  const [mode, setMode] = useState<ViewMode>("library");
  const [taskFilter, setTaskFilter] = useState<TaskFilter>("all");
  const [hfTaskFilter, setHfTaskFilter] = useState<TaskFilter>("all");
  const [backendFilter, setBackendFilter] = useState<string>("all");
  const [hfFormat, setHfFormat] = useState<HfFormatFilter>("gguf");
  const [localQuery, setLocalQuery] = useState("");
  const [hfQuery, setHfQuery] = useState("");
  const [localSort, setLocalSort] = useState<LocalSort>("runtime");
  const [hfSort, setHfSort] = useState<HfSort>("downloads");
  const [hfLimit, setHfLimit] = useState<number>(24);
  const [discoverFilters, setDiscoverFilters] = useState<DiscoverFilterState>(
    DEFAULT_DISCOVER_FILTERS,
  );

  const [browserOptions, setBrowserOptions] = useState<Options>({
    preference: "Balanced",
    ctx: 8192,
    vision: false,
  });

  useEffect(() => {
    if (mode !== "discover") return;
    try {
      const calibration = JSON.parse(
        localStorage.getItem("tonic-browser-calibration") ?? "null",
      );
      if (calibration?.factor >= 0.35 && calibration.factor <= 1.5) {
        setBrowserOptions((o) => ({ ...o, calibration }));
      }
    } catch {
      /* Ignore unavailable browser storage. */
    }
  }, [mode]);

  const [hfResults, setHfResults] = useState<HfModelSummary[]>([]);
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);
  const [hfSearchRetryTick, setHfSearchRetryTick] = useState(0);

  const [selectedLocalId, setSelectedLocalId] = useState<string | null>(null);
  const [selectedHfRepoId, setSelectedHfRepoId] = useState<string | null>(null);
  const [hfDetailCache, setHfDetailCache] = useState<
    Record<string, HfModelDetail>
  >({});
  const [hfDetailLoading, setHfDetailLoading] = useState(false);
  const [hfDetailError, setHfDetailError] = useState<string | null>(null);
  const [hfDetailReloadTick, setHfDetailReloadTick] = useState(0);

  const [detailTab, setDetailTab] = useState<DetailTab>("config");
  const [yamlPreview, setYamlPreview] = useState<string>("");
  const [busyModelIds, setBusyModelIds] = useState<Set<string>>(new Set());

  // Confirmations
  const [deleteTarget, setDeleteTarget] = useState<LocalModel | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [pendingAction, setPendingAction] = useState<(() => void) | null>(null);

  // Selected local model form state
  const [form, setForm] = useState<LocalModelFormState>(EMPTY_FORM);
  const [savingConfig, setSavingConfig] = useState(false);

  useEffect(() => {
    if (searchFocusTick > 0) {
      searchInputRef.current?.focus();
    }
  }, [searchFocusTick]);

  const runningSet = useMemo(
    () =>
      new Set(
        routerStatus?.runningModelStates
          ?.filter((m) => m.state === "ready")
          .map((m) => m.id) ??
          routerStatus?.runningModels ??
          [],
      ),
    [routerStatus],
  );

  const selectedLocal = useMemo(
    () => localModels.find((m) => m.id === selectedLocalId) ?? null,
    [localModels, selectedLocalId],
  );

  const resetFormFromModel = useCallback((m: LocalModel) => {
    setForm(buildFormFromModel(m));
  }, []);

  const isConfigDirty = useMemo(
    () => isModelFormDirty(selectedLocal, form),
    [selectedLocal, form],
  );

  const isConfigDirtyRef = useRef(false);
  isConfigDirtyRef.current = isConfigDirty;
  const lastSyncedModelIdRef = useRef<string | null>(null);

  useEffect(() => {
    if (!selectedLocal) {
      lastSyncedModelIdRef.current = null;
      return;
    }
    if (
      lastSyncedModelIdRef.current !== selectedLocal.id ||
      !isConfigDirtyRef.current
    ) {
      lastSyncedModelIdRef.current = selectedLocal.id;
      resetFormFromModel(selectedLocal);
    }
  }, [selectedLocal, resetFormFromModel]);

  useEffect(() => {
    onDirtyChange?.(isConfigDirty);
  }, [isConfigDirty, onDirtyChange]);

  const guardUnsaved = useCallback(
    (action: () => void) => {
      if (mode === "library" && isConfigDirty) {
        setPendingAction(() => action);
      } else {
        action();
      }
    },
    [mode, isConfigDirty],
  );

  // Load per-model YAML preview when on YAML tab
  useEffect(() => {
    if (detailTab === "yaml" && selectedLocal) {
      api
        .getModelConfigYaml(selectedLocal.id)
        .then(setYamlPreview)
        .catch(() => setYamlPreview("# Failed to load model config preview"));
    }
  }, [detailTab, selectedLocal, localModels, concurrencyMode]);

  const hfApiFilters = useMemo(
    () => toHfSearchFilters(discoverFilters, hfFormat),
    [discoverFilters, hfFormat],
  );

  // Reset pagination when Discover search parameters change
  useEffect(() => {
    setHfLimit(24);
  }, [hfQuery, hfFormat, hfSort, hfTaskFilter, hfApiFilters]);

  // Live Hugging Face search (runs only in Discover mode)
  useEffect(() => {
    if (mode !== "discover") return;
    let cancelled = false;
    const timer = setTimeout(async () => {
      setHfLoading(true);
      setHfError(null);
      try {
        const res = await api.searchHuggingFace(
          hfQuery,
          hfFormat,
          hfSort,
          hfLimit,
          hfTaskFilter,
          hfApiFilters,
        );
        if (!cancelled) setHfResults(res);
      } catch (err) {
        if (!cancelled) setHfError(String(err));
      } finally {
        if (!cancelled) setHfLoading(false);
      }
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [
    mode,
    hfQuery,
    hfFormat,
    hfSort,
    hfLimit,
    hfTaskFilter,
    hfApiFilters,
    hfSearchRetryTick,
  ]);

  // Fetch selected HF repo detail (with cache + explicit error state + retry)
  const hfDetailCacheRef = useRef(hfDetailCache);
  hfDetailCacheRef.current = hfDetailCache;

  useEffect(() => {
    if (!selectedHfRepoId) {
      setHfDetailError(null);
      setHfDetailLoading(false);
      return;
    }
    const cached = hfDetailCacheRef.current[selectedHfRepoId];
    if (cached && hfDetailReloadTick === 0) {
      setHfDetailError(null);
      setHfDetailLoading(false);
      return;
    }
    let cancelled = false;
    setHfDetailLoading(true);
    setHfDetailError(null);
    api
      .getHfModelDetail(selectedHfRepoId)
      .then((d) => {
        if (!cancelled) {
          setHfDetailCache((prev) => ({ ...prev, [d.id]: d }));
        }
      })
      .catch((err) => {
        if (!cancelled) setHfDetailError(String(err));
      })
      .finally(() => {
        if (!cancelled) setHfDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedHfRepoId, hfDetailReloadTick]);

  const backendRank = useMemo(() => {
    const map = new Map<string, number>();
    let idx = 0;
    for (const c of backends?.catalog ?? []) {
      if (c.category === "router") continue;
      map.set(c.id, idx++);
    }
    for (const cb of backends?.custom ?? []) {
      if (!map.has(cb.id)) map.set(cb.id, idx++);
    }
    return map;
  }, [backends]);

  const backendLabelById = useMemo(() => {
    const map = new Map<string, string>();
    for (const c of backends?.catalog ?? []) {
      map.set(c.id, c.name);
    }
    for (const cb of backends?.custom ?? []) {
      if (!map.has(cb.id)) map.set(cb.id, cb.name);
    }
    return map;
  }, [backends]);

  // Local list: automatically pins Running first, then Favorites, then user sort
  const filteredLocal = useMemo(() => {
    const q = localQuery.trim().toLowerCase();
    return localModels
      .filter((m) => {
        if (
          taskFilter !== "all" &&
          !(taskFilter === "chat"
            ? m.task === "chat" || m.task === "vision"
            : taskFilter === "audio"
              ? m.task === "audio" || m.task === "tts" || m.task === "stt"
              : m.task === taskFilter)
        ) {
          return false;
        }
        if (backendFilter !== "all" && m.backendId !== backendFilter) {
          return false;
        }
        if (
          q &&
          !m.name.toLowerCase().includes(q) &&
          !m.backendId.toLowerCase().includes(q) &&
          !(m.quantization?.toLowerCase().includes(q) ?? false)
        ) {
          return false;
        }
        return true;
      })
      .sort((a, b) => {
        const aRun = runningSet.has(a.id) ? 1 : 0;
        const bRun = runningSet.has(b.id) ? 1 : 0;
        if (aRun !== bRun) return bRun - aRun;
        const aFav = a.favorite ? 1 : 0;
        const bFav = b.favorite ? 1 : 0;
        if (aFav !== bFav) return bFav - aFav;
        if (localSort === "runtime") {
          const aRank = backendRank.get(a.backendId) ?? Number.MAX_SAFE_INTEGER;
          const bRank = backendRank.get(b.backendId) ?? Number.MAX_SAFE_INTEGER;
          if (aRank !== bRank) return aRank - bRank;
          const backendCmp = a.backendId.localeCompare(b.backendId);
          if (backendCmp !== 0) return backendCmp;
          return a.name.localeCompare(b.name);
        }
        if (localSort === "size-desc") return b.sizeBytes - a.sizeBytes;
        if (localSort === "size-asc") return a.sizeBytes - b.sizeBytes;
        return a.name.localeCompare(b.name);
      });
  }, [
    localModels,
    taskFilter,
    backendFilter,
    localQuery,
    localSort,
    runningSet,
    backendRank,
  ]);

  const localListSections = useMemo(() => {
    const running: LocalModel[] = [];
    const favorites: LocalModel[] = [];
    const rest: LocalModel[] = [];
    for (const m of filteredLocal) {
      if (runningSet.has(m.id)) running.push(m);
      else if (m.favorite) favorites.push(m);
      else rest.push(m);
    }
    const showHeaders = running.length > 0 || favorites.length > 0;
    const sections: { label: string | null; items: LocalModel[] }[] = [];
    if (running.length > 0) {
      sections.push({ label: `Running · ${running.length}`, items: running });
    }
    if (favorites.length > 0) {
      sections.push({
        label: `Favorites · ${favorites.length}`,
        items: favorites,
      });
    }
    if (rest.length > 0) {
      if (localSort === "runtime") {
        const groups: { backendId: string; items: LocalModel[] }[] = [];
        for (const m of rest) {
          const last = groups[groups.length - 1];
          if (last && last.backendId === m.backendId) {
            last.items.push(m);
          } else {
            groups.push({ backendId: m.backendId, items: [m] });
          }
        }
        const showRuntimeHeaders = showHeaders || groups.length > 1;
        for (const group of groups) {
          const runtimeName =
            backendLabelById.get(group.backendId) ?? group.backendId;
          sections.push({
            label: showRuntimeHeaders
              ? `${runtimeName} · ${group.items.length}`
              : null,
            items: group.items,
          });
        }
      } else {
        sections.push({
          label: showHeaders ? `Models · ${rest.length}` : null,
          items: rest,
        });
      }
    }
    return sections;
  }, [filteredLocal, runningSet, localSort, backendLabelById]);

  // Auto-select first visible local model when none is selected
  useEffect(() => {
    if (mode === "library" && !selectedLocalId && filteredLocal.length > 0) {
      setSelectedLocalId(filteredLocal[0].id);
    }
  }, [mode, filteredLocal, selectedLocalId]);

  const localByFilename = useMemo(() => {
    const map = new Map<string, LocalModel>();
    for (const m of localModels) {
      const leaf = m.filePath.split(/[\\/]/).pop()?.toLowerCase();
      if (leaf) map.set(leaf, m);
    }
    return map;
  }, [localModels]);

  const localRepoMatches = useMemo(() => {
    const set = new Set<string>();
    for (const m of localModels) {
      set.add(m.filePath.replace(/\\/g, "/").toLowerCase());
    }
    return set;
  }, [localModels]);

  const isRepoPartiallyLocal = useCallback(
    (repoId: string) => {
      const safe = repoId.replace("/", "__").toLowerCase();
      for (const p of localRepoMatches) {
        if (p.includes(`/${safe}/`)) return true;
      }
      return false;
    },
    [localRepoMatches],
  );

  const filteredHf = useMemo(() => {
    return hfResults.filter((m) => {
      if (
        hfTaskFilter !== "all" &&
        !(hfTaskFilter === "chat"
          ? m.inferredTask === "chat" || m.inferredTask === "vision"
          : hfTaskFilter === "audio"
            ? m.inferredTask === "audio" ||
              m.inferredTask === "tts" ||
              m.inferredTask === "stt"
            : m.inferredTask === hfTaskFilter)
      ) {
        return false;
      }
      if (discoverFilters.hideInstalled && isRepoPartiallyLocal(m.id)) {
        return false;
      }
      return true;
    });
  }, [hfResults, hfTaskFilter, discoverFilters.hideInstalled, isRepoPartiallyLocal]);

  const backendCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const m of localModels) {
      counts[m.backendId] = (counts[m.backendId] ?? 0) + 1;
    }
    return counts;
  }, [localModels]);

  const dynamicBackendFilters = useMemo(() => {
    const map = new Map<string, string>();
    for (const c of backends?.catalog ?? []) {
      if (c.category === "router") continue;
      if (backendCounts[c.id]) map.set(c.id, c.name);
    }
    for (const cb of backends?.custom ?? []) {
      if (backendCounts[cb.id]) map.set(cb.id, cb.name);
    }
    for (const m of localModels) {
      if (!map.has(m.backendId)) map.set(m.backendId, m.backendId);
    }
    return [
      { value: "all", label: "All backends" },
      ...Array.from(map.entries()).map(([id, label]) => ({
        value: id,
        label: `${label} (${backendCounts[id] ?? 0})`,
      })),
    ];
  }, [backends, localModels, backendCounts]);

  const availableBackendOptions = useMemo(() => {
    const list: BackendOption[] = [];
    for (const c of backends?.catalog ?? []) {
      if (c.category === "router") continue;
      list.push({
        id: c.id,
        name: c.name,
        variants: c.variants.filter((v) => v.installed).map((v) => v.id),
      });
    }
    for (const cb of backends?.custom ?? []) {
      list.push({
        id: cb.id,
        name: cb.name,
        variants: [],
        isCustom: true,
        supportedExtensions: cb.supportedExtensions,
      });
    }
    return list;
  }, [backends]);

  // Precompute lightweight local row fit dot for visual scanning
  const localFitById = useMemo(() => {
    const map = new Map<
      string,
      { label: string; tone: "emerald" | "amber" | "sky" | "rose" }
    >();
    if (!system) return map;
    for (const m of localModels) {
      const mem = estimateModelMemory(m);
      const fit = LLM_FLAG_BACKENDS.has(m.backendId)
        ? assessModelForHardware({
            cpuOnly: m.gpuLayers === 0 || m.variantId === "cpu",
            sizeBytes: m.sizeBytes,
            totalMemoryBytes: mem.totalBytes,
            quantization: m.quantization,
            ggufMeta: m.ggufMeta,
            mmprojBytes: mem.mmprojBytes,
            system,
          })
        : getFitAssessment(m.sizeBytes, system, 0, {
            precomputedTotalBytes: mem.totalBytes,
          });
      if (fit) map.set(m.id, { label: fit.label, tone: fit.tone });
    }
    return map;
  }, [localModels, system]);

  const runModelAction = async (
    modelId: string,
    fn: (id: string) => Promise<void>,
  ) => {
    setBusyModelIds((prev) => new Set(prev).add(modelId));
    try {
      await fn(modelId);
    } finally {
      setBusyModelIds((prev) => {
        const next = new Set(prev);
        next.delete(modelId);
        return next;
      });
    }
  };

  const handleSaveConfig = async () => {
    if (!selectedLocal) return;
    setSavingConfig(true);
    try {
      const supportsLlmFlags = LLM_FLAG_BACKENDS.has(form.formBackend);
      const { gpuLayers, gpuFitMode } = computeGpuLayersAndFit(
        form.formGpuOffloadMode,
        form.formGpuLayers,
      );
      const mmprojOverride =
        !supportsLlmFlags || form.formMmproj === "__auto__"
          ? null
          : form.formMmproj === "__disabled__"
            ? ""
            : form.formMmproj;
      const audiocppOpts = buildAudioCppOptionsFromForm(form);
      const nextTask =
        form.formBackend === "audio.cpp" && audiocppOpts?.audioTask
          ? audiocppOpts.audioTask === "asr"
            ? "stt"
            : audiocppOpts.audioTask === "tts" ||
                audiocppOpts.audioTask === "clone" ||
                audiocppOpts.audioTask === "design"
              ? "tts"
              : "audio"
          : selectedLocal.task;
      await onSaveOverride({
        id: selectedLocal.id,
        favorite: selectedLocal.favorite,
        backendId: form.formBackend || null,
        variantId: form.formVariant || null,
        parallelSlots:
          supportsLlmFlags && form.slots ? Number(form.slots) : null,
        ctxSize: supportsLlmFlags && form.formCtx ? Number(form.formCtx) : null,
        gpuLayers: supportsLlmFlags ? gpuLayers : null,
        gpuFitMode: supportsLlmFlags ? gpuFitMode : null,
        kvCachePreset:
          supportsLlmFlags && form.formKvCache ? form.formKvCache : null,
        mmprojPath: mmprojOverride,
        rustingstrata: buildRustingStrataOptionsFromForm(form),
        betelgeuse: buildBetelgeuseOptionsFromForm(form),
        audiocpp: audiocppOpts,
        extraArgs: form.formExtraArgs,
        ttlSecs:
          form.formTtl.trim() !== ""
            ? Math.max(0, Math.floor(Number(form.formTtl)))
            : null,
        customCmd: form.formCustomCmd.trim() ? form.formCustomCmd.trim() : null,
        task: nextTask,
        concurrency:
          form.formConcurrency === "auto" ? null : form.formConcurrency,
        preloadOnStart: form.formPreloadOnStart,
      });
      lastSyncedModelIdRef.current = null;
    } finally {
      setSavingConfig(false);
    }
  };

  const handleToggleFavorite = async (m: LocalModel) => {
    await onSaveOverride({
      id: m.id,
      favorite: !m.favorite,
      backendId: m.backendId,
      variantId: m.variantId,
      parallelSlots: m.parallelSlots,
      ctxSize: m.ctxSize,
      gpuLayers: m.gpuLayers,
      gpuFitMode: m.gpuFitMode,
      kvCachePreset: m.kvCachePreset,
      mmprojPath: m.mmprojPath,
      rustingstrata: m.rustingstrata ?? null,
      betelgeuse: m.betelgeuse ?? null,
      audiocpp: m.audiocpp ?? null,
      extraArgs: m.extraArgs,
      ttlSecs: m.ttlSecs,
      customCmd: m.customCmd,
      task: m.task,
      concurrency: m.concurrency === "auto" ? null : m.concurrency,
      preloadOnStart: Boolean(m.preloadOnStart),
    });
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleteBusy(true);
    try {
      const idx = filteredLocal.findIndex((m) => m.id === deleteTarget.id);
      const nextFallback =
        filteredLocal[idx + 1]?.id ?? filteredLocal[idx - 1]?.id ?? null;
      await onDeleteModel(deleteTarget.id, deleteTarget.filePath);
      if (selectedLocalId === deleteTarget.id) {
        setSelectedLocalId(nextFallback);
      }
      setDeleteTarget(null);
    } finally {
      setDeleteBusy(false);
    }
  };

  const handleOpenInstalledFromDiscover = (model: LocalModel) => {
    setTaskFilter("all");
    setBackendFilter("all");
    setLocalQuery("");
    setSelectedLocalId(model.id);
    setMode("library");
  };

  const hasActiveLocalFilters =
    taskFilter !== "all" ||
    backendFilter !== "all" ||
    localQuery.trim() !== "";

  const activeDiscoverFilterCount = useMemo(
    () => countActiveDiscoverFilters(discoverFilters, hfFormat),
    [discoverFilters, hfFormat],
  );

  const activeDiscoverFilterChips = useMemo(
    () => getActiveFilterChips(discoverFilters, hfFormat),
    [discoverFilters, hfFormat],
  );

  const hasActiveDiscoverFilters =
    hfFormat !== "gguf" ||
    hfTaskFilter !== "all" ||
    hfQuery.trim() !== "" ||
    activeDiscoverFilterCount > 0;

  const clearLocalFilters = () => {
    setTaskFilter("all");
    setBackendFilter("all");
    setLocalQuery("");
  };

  const clearDiscoverFilters = () => {
    setHfFormat("gguf");
    setHfTaskFilter("all");
    setHfQuery("");
    setDiscoverFilters(DEFAULT_DISCOVER_FILTERS);
  };

  // Keyboard navigation (ArrowUp / ArrowDown) in the active list
  const handleListKeyDown = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    if (mode === "library" && filteredLocal.length > 0) {
      e.preventDefault();
      const idx = filteredLocal.findIndex((m) => m.id === selectedLocalId);
      const nextIdx =
        e.key === "ArrowDown"
          ? (idx + 1) % filteredLocal.length
          : (idx - 1 + filteredLocal.length) % filteredLocal.length;
      const targetId = filteredLocal[nextIdx].id;
      guardUnsaved(() => setSelectedLocalId(targetId));
    } else if (mode === "discover" && filteredHf.length > 0) {
      e.preventDefault();
      const idx = filteredHf.findIndex((m) => m.id === selectedHfRepoId);
      const nextIdx =
        e.key === "ArrowDown"
          ? (idx + 1) % filteredHf.length
          : (idx - 1 + filteredHf.length) % filteredHf.length;
      setSelectedHfRepoId(filteredHf[nextIdx].id);
      setHfDetailReloadTick(0);
    }
  };

  const storagePct =
    system && system.storage.totalBytes > 0
      ? Math.min(
          100,
          Math.round(
            (system.storage.usedBytes / system.storage.totalBytes) * 100,
          ),
        )
      : 0;

  const selectedHfDetail = selectedHfRepoId
    ? (hfDetailCache[selectedHfRepoId] ?? null)
    : null;

  const renderLocalRow = (m: LocalModel) => {
    const isRunning = runningSet.has(m.id);
    const isSelected = selectedLocalId === m.id;
    const isBusy = busyModelIds.has(m.id);
    const fitHint = localFitById.get(m.id);
    const hasDraft = isSelected && isConfigDirty;
    return (
      <div
        key={m.id}
        role="button"
        tabIndex={0}
        onClick={() => guardUnsaved(() => setSelectedLocalId(m.id))}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            guardUnsaved(() => setSelectedLocalId(m.id));
          }
        }}
        className={`group w-full text-left px-3 py-2.5 rounded-xl transition-colors cursor-pointer border ${
          isSelected
            ? "bg-[#162033] border-[#33486b]"
            : "bg-transparent hover:bg-[#131a27] border-transparent"
        }`}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0 flex-1">
            <div className="text-xs font-medium text-[#f3f6fb] flex items-center gap-1.5 min-w-0">
              {m.favorite && (
                <Star className="w-3 h-3 text-[#f5a623] fill-[#f5a623] shrink-0" />
              )}
              <span className="truncate">{m.name}</span>
              {hasDraft && (
                <span
                  className="w-1.5 h-1.5 rounded-full bg-[#f5a623] shrink-0"
                  title="Unsaved draft edits"
                />
              )}
            </div>

            <div className="flex items-center flex-wrap gap-x-2 gap-y-1 mt-1 text-[11px] text-[#7c879c]">
              {isRunning && (
                <span className="inline-flex items-center gap-1 text-emerald-400 font-medium">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                  Running
                </span>
              )}
              <span className="font-mono">{formatBytes(m.sizeBytes)}</span>
              {m.quantization && (
                <span className="font-mono text-[10px] px-1.5 py-0.2 rounded bg-[#1a2232] text-[#a5b0c4]">
                  {m.quantization}
                </span>
              )}
              {fitHint && (
                <span
                  title={`Estimated: ${fitHint.label}`}
                  className="inline-flex items-center"
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${FIT_DOT_CLASSES[fitHint.tone]}`}
                  />
                </span>
              )}
              {m.ggufMeta?.expertCount && m.ggufMeta.expertCount > 1 && (
                <span className="font-mono text-[10px] text-cyan-300/90">
                  MoE
                </span>
              )}
              {m.preloadOnStart && (
                <span className="text-[10px] text-[#f5b038]">Preload</span>
              )}
              {!m.routable && (
                <span
                  className="text-[10px] text-amber-300/90"
                  title={
                    m.hasInstalledBackend
                      ? "Backend is library/CLI only unless a Custom Command is configured"
                      : "Backend not installed"
                  }
                >
                  {m.hasInstalledBackend ? "Not routable" : "No engine"}
                </span>
              )}
            </div>
          </div>

          <div className="flex flex-col items-end gap-1 shrink-0">
            <span className="text-[10px] text-[#6e798f] font-mono">
              {m.backendId}
            </span>
            {m.routable && (
              <button
                type="button"
                disabled={isBusy}
                onClick={(e) => {
                  e.stopPropagation();
                  runModelAction(m.id, isRunning ? onUnloadModel : onLoadModel);
                }}
                title={isRunning ? "Unload model" : "Load model"}
                className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[10px] font-medium transition-opacity cursor-pointer disabled:opacity-40 ${
                  isRunning
                    ? "opacity-80 group-hover:opacity-100 bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/25"
                    : "opacity-0 group-hover:opacity-100 focus-visible:opacity-100 bg-[#261e12] hover:bg-[#332716] text-[#f5b038] border border-[#f5a623]/30"
                }`}
              >
                {isRunning ? (
                  <>
                    <Square className="w-2.5 h-2.5 fill-current" />
                    <span>{isBusy ? "…" : "Unload"}</span>
                  </>
                ) : (
                  <>
                    <Play className="w-2.5 h-2.5 fill-current" />
                    <span>{isBusy ? "…" : "Load"}</span>
                  </>
                )}
              </button>
            )}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="flex h-full min-h-0">
      {/* Unified Left List & Filter Pane */}
      <section className="w-[330px] lg:w-[375px] shrink-0 bg-[#0d1119] border-r border-[#1c2332] flex flex-col min-h-0">
        {/* Top Controls Header */}
        <div className="p-3.5 border-b border-[#1c2332] space-y-2.5">
          {/* Full-width Symmetrical Library / Discover Switcher */}
          <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-[#131822] border border-[#1e2636]">
            <button
              type="button"
              onClick={() => guardUnsaved(() => setMode("library"))}
              className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                mode === "library"
                  ? "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30"
                  : "text-[#8e98ad] hover:text-[#e6ecf5] border border-transparent"
              }`}
            >
              <HardDrive className="w-3.5 h-3.5" />
              <span>Library</span>
              <span className="text-[10px] font-mono opacity-75">
                {localModels.length}
              </span>
            </button>
            <button
              type="button"
              onClick={() => guardUnsaved(() => setMode("discover"))}
              className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                mode === "discover"
                  ? "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30"
                  : "text-[#8e98ad] hover:text-[#e6ecf5] border border-transparent"
              }`}
            >
              <Globe className="w-3.5 h-3.5" />
              <span>Discover</span>
            </button>
          </div>

          {/* Search Input (inline spinner in Discover) */}
          <div className="relative">
            {mode === "discover" && hfLoading ? (
              <RefreshCw
                className="w-3.5 h-3.5 text-[#f5a623] animate-spin absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                aria-label="Searching Hugging Face"
              />
            ) : (
              <Search className="w-3.5 h-3.5 text-[#687389] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            )}
            <input
              ref={searchInputRef}
              value={mode === "library" ? localQuery : hfQuery}
              onChange={(e) =>
                mode === "library"
                  ? setLocalQuery(e.target.value)
                  : setHfQuery(e.target.value)
              }
              onKeyDown={handleListKeyDown}
              placeholder={
                mode === "library"
                  ? "Filter local models…"
                  : hfFormat === "audiocpp"
                    ? "Search audio.cpp models…"
                    : "Search Hugging Face (qwen, llama, whisper)…"
              }
              className="w-full pl-8 pr-14 py-2 rounded-lg bg-[#131822] border border-[#222c3e] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#384c70]"
            />
            {(mode === "library" ? localQuery : hfQuery) ? (
              <button
                type="button"
                onClick={() =>
                  mode === "library" ? setLocalQuery("") : setHfQuery("")
                }
                aria-label="Clear search"
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#687389] hover:text-[#e6ecf5] cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            ) : (
              <kbd className="absolute right-2.5 top-1/2 -translate-y-1/2 px-1.5 py-0.5 rounded bg-[#18202e] border border-[#253044] text-[10px] font-mono text-[#6e798f] pointer-events-none">
                Ctrl+K
              </kbd>
            )}
          </div>

          {/* Mode-Specific Compact Filter Row */}
          {mode === "library" ? (
            <div className="space-y-1.5">
              <div className="flex items-center gap-1.5">
                <Select
                  size="sm"
                  aria-label="Filter by task"
                  className="flex-1 min-w-0"
                  value={taskFilter}
                  onChange={(val) => setTaskFilter(val as TaskFilter)}
                  options={[
                    { value: "all", label: "All tasks" },
                    { value: "chat", label: "Chat" },
                    { value: "vision", label: "Vision" },
                    { value: "tts", label: "TTS" },
                    { value: "stt", label: "STT" },
                    { value: "audio", label: "Audio (All)" },
                    { value: "image", label: "Image" },
                    { value: "embed", label: "Embed" },
                  ]}
                />
                {dynamicBackendFilters.length > 2 && (
                  <Select
                    size="sm"
                    aria-label="Filter by backend"
                    className="flex-1 min-w-0"
                    value={backendFilter}
                    onChange={setBackendFilter}
                    options={dynamicBackendFilters}
                  />
                )}
                <Select
                  size="sm"
                  align="right"
                  aria-label="Sort local models"
                  className="w-[112px] shrink-0"
                  value={localSort}
                  onChange={(val) => setLocalSort(val as LocalSort)}
                  options={[
                    { value: "runtime", label: "Runtime" },
                    { value: "name", label: "Name (A–Z)" },
                    { value: "size-desc", label: "Largest" },
                    { value: "size-asc", label: "Smallest" },
                  ]}
                />
              </div>

              {hasActiveLocalFilters && (
                <div className="flex items-center justify-between text-[11px] text-[#737e94] pt-0.5">
                  <span>
                    Showing {filteredLocal.length} of {localModels.length}
                  </span>
                  <button
                    type="button"
                    onClick={clearLocalFilters}
                    className="text-[#f5b038] hover:underline cursor-pointer"
                  >
                    Clear filters
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-2">
              {/* Format Pills (Defaults to runnable GGUF) */}
              <div className="flex items-center gap-1">
                {(
                  [
                    { id: "gguf", label: "GGUF" },
                    { id: "audiocpp", label: "audio.cpp" },
                    { id: "whisper", label: "Whisper" },
                    { id: "onnx", label: "ONNX" },
                    { id: "all", label: "All" },
                  ] as { id: HfFormatFilter; label: string }[]
                ).map((fmt) => {
                  const active = hfFormat === fmt.id;
                  return (
                    <button
                      key={fmt.id}
                      type="button"
                      onClick={() => {
                        setHfFormat(fmt.id);
                        if (
                          fmt.id === "audiocpp" &&
                          hfTaskFilter !== "all" &&
                          hfTaskFilter !== "tts" &&
                          hfTaskFilter !== "stt" &&
                          hfTaskFilter !== "audio"
                        ) {
                          setHfTaskFilter("all");
                        }
                      }}
                      className={`flex-1 py-1 rounded-lg text-[11px] font-medium transition-colors cursor-pointer ${
                        active
                          ? "bg-[#1d273b] text-[#f3f6fb] border border-[#384c70]"
                          : "bg-[#131822] text-[#848fa4] border border-[#1e2636] hover:text-[#e6ecf5]"
                      }`}
                    >
                      {fmt.label}
                    </button>
                  );
                })}
              </div>

              {/* Task + Sort + Advanced Filters Row */}
              <div className="flex items-center gap-1.5">
                <Select
                  size="sm"
                  aria-label="Filter Hub by task"
                  className="flex-1 min-w-0"
                  value={hfTaskFilter}
                  onChange={(val) => setHfTaskFilter(val as TaskFilter)}
                  options={[
                    { value: "all", label: "All tasks" },
                    { value: "chat", label: "Chat" },
                    { value: "vision", label: "Vision" },
                    { value: "tts", label: "TTS" },
                    { value: "stt", label: "STT" },
                    { value: "audio", label: "Audio (All)" },
                    { value: "image", label: "Image" },
                    { value: "embed", label: "Embed" },
                  ]}
                />
                <Select
                  size="sm"
                  align="right"
                  aria-label="Sort Hub results"
                  className="w-[136px] shrink-0"
                  value={hfSort}
                  onChange={(val) => setHfSort(val as HfSort)}
                  options={[
                    { value: "downloads", label: "Most Downloaded" },
                    { value: "trendingScore", label: "Trending" },
                    { value: "likes", label: "Most Liked" },
                    { value: "lastModified", label: "Recently Updated" },
                  ]}
                />
                <DiscoverFilterPopover
                  format={hfFormat}
                  value={discoverFilters}
                  onChange={setDiscoverFilters}
                  system={system}
                />
              </div>

              {/* Active Advanced Filter Chips */}
              {activeDiscoverFilterChips.length > 0 && (
                <div className="flex items-center flex-wrap gap-1 pt-0.5">
                  {activeDiscoverFilterChips.map((chip) => (
                    <button
                      key={chip.key}
                      type="button"
                      onClick={() => setDiscoverFilters((prev) => chip.clear(prev))}
                      title={`Remove ${chip.label} filter`}
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-[#261e12] text-[#f5b038] border border-[#f5a623]/25 text-[10px] font-medium hover:bg-[#312615] transition-colors cursor-pointer"
                    >
                      <span>{chip.label}</span>
                      <X className="w-2.5 h-2.5 opacity-80" />
                    </button>
                  ))}
                  {activeDiscoverFilterChips.length > 1 && (
                    <button
                      type="button"
                      onClick={() => setDiscoverFilters(DEFAULT_DISCOVER_FILTERS)}
                      className="text-[10px] text-[#7c879c] hover:text-[#e6ecf5] px-1 cursor-pointer"
                    >
                      Clear all
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Scrollable Model List */}
        <div
          className="flex-1 overflow-y-auto p-2.5"
          tabIndex={0}
          onKeyDown={handleListKeyDown}
          aria-label={
            mode === "library" ? "Local models list" : "Hugging Face results"
          }
        >
          {mode === "library" ? (
            filteredLocal.length === 0 ? (
              <div className="px-4 py-6 rounded-xl bg-[#131822] border border-dashed border-[#242e40] text-center space-y-3">
                <p className="text-xs text-[#8b95aa]">
                  {localModels.length === 0
                    ? "No local models found in your configured folders."
                    : "No local models match the active filters."}
                </p>
                {localModels.length === 0 ? (
                  <button
                    type="button"
                    onClick={() => setMode("discover")}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer"
                  >
                    <Globe className="w-3.5 h-3.5" />
                    <span>Browse Hugging Face Hub</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={clearLocalFilters}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#2a354d] text-xs text-[#e6ecf5] cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                    <span>Clear filters</span>
                  </button>
                )}
              </div>
            ) : (
              <div className="space-y-3">
                {localListSections.map((section, idx) => (
                  <div key={section.label ?? `section-${idx}`} className="space-y-1">
                    {section.label && (
                      <div className="px-2 pt-0.5 text-[10px] font-semibold tracking-wider uppercase text-[#5e6980]">
                        {section.label}
                      </div>
                    )}
                    {section.items.map(renderLocalRow)}
                  </div>
                ))}
              </div>
            )
          ) : hfError ? (
            <div className="p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs text-rose-300 space-y-2">
              <p>{hfError}</p>
              <button
                type="button"
                onClick={() => setHfSearchRetryTick((t) => t + 1)}
                className="px-2.5 py-1 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 text-[11px] font-medium cursor-pointer"
              >
                Retry search
              </button>
            </div>
          ) : filteredHf.length === 0 && !hfLoading ? (
            <div className="px-4 py-6 rounded-xl bg-[#131822] border border-dashed border-[#242e40] text-center space-y-3">
              <p className="text-xs text-[#8b95aa]">
                No matching repositories found on Hugging Face.
              </p>
              {hasActiveDiscoverFilters && (
                <button
                  type="button"
                  onClick={clearDiscoverFilters}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#2a354d] text-xs text-[#e6ecf5] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                  <span>Reset filters</span>
                </button>
              )}
            </div>
          ) : (
            <div className="space-y-1">
              {filteredHf.map((m) => {
                const isSelected = selectedHfRepoId === m.id;
                const hasLocal = isRepoPartiallyLocal(m.id);
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      setSelectedHfRepoId(m.id);
                      setHfDetailReloadTick(0);
                    }}
                    className={`w-full text-left px-3 py-2.5 rounded-xl transition-colors cursor-pointer border ${
                      isSelected
                        ? "bg-[#162033] border-[#33486b]"
                        : "bg-transparent hover:bg-[#131a27] border-transparent"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0 flex-1">
                        <div className="text-xs font-medium text-[#e6ecf5] truncate flex items-center gap-1.5">
                          <span className="truncate">{m.id}</span>
                          {m.gated && (
                            <span
                              className="inline-flex items-center gap-0.5 px-1.5 py-0.2 rounded bg-amber-500/12 text-amber-300 border border-amber-500/25 text-[10px] shrink-0"
                              title="Gated repository on Hugging Face — requires license acceptance and an HF token"
                            >
                              <Lock className="w-2.5 h-2.5" />
                              <span>Gated</span>
                            </span>
                          )}
                          {hasLocal && (
                            <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/25 text-[10px] shrink-0">
                              Local
                            </span>
                          )}
                        </div>
                        <div className="flex items-center flex-wrap gap-x-2.5 gap-y-0.5 mt-1 text-[11px] text-[#737e94]">
                          <span className="inline-flex items-center gap-1 font-mono text-[10px]">
                            <Download className="w-3 h-3" />
                            {formatCount(m.downloads)}
                          </span>
                          <span className="inline-flex items-center gap-1 font-mono text-[10px]">
                            <Heart className="w-3 h-3" />
                            {formatCount(m.likes)}
                          </span>
                          {m.isMoe && (
                            <span className="font-mono text-[10px] text-cyan-300/90">
                              MoE
                            </span>
                          )}
                          {m.contextLength && m.contextLength >= 32_768 && (
                            <span className="font-mono text-[10px] text-[#8b95aa]">
                              {formatContextShort(m.contextLength)} ctx
                            </span>
                          )}
                        </div>
                      </div>
                      <span className="text-[10px] text-[#6e798f] shrink-0 font-mono">
                        {m.inferredBackend}
                      </span>
                    </div>
                  </button>
                );
              })}

              {/* Load More Pagination */}
              {!hfLoading && hfResults.length >= hfLimit && hfLimit < 96 && (
                <div className="pt-2 pb-1">
                  <button
                    type="button"
                    onClick={() => setHfLimit((prev) => Math.min(96, prev + 24))}
                    className="w-full py-2 rounded-xl bg-[#131822] hover:bg-[#1a2232] border border-[#222c3e] text-xs font-medium text-[#aeb8cb] hover:text-[#f3f6fb] transition-colors cursor-pointer"
                  >
                    Load more results
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Compact Storage Footer + Rescan Action */}
        <div className="px-3.5 py-2.5 border-t border-[#1c2332] bg-[#0f131b] shrink-0">
          <div className="flex items-center justify-between gap-2 text-[11px] mb-1.5">
            <div className="flex items-center gap-1.5">
              <span className="text-[#7c879c]">Disk Storage</span>
              <button
                type="button"
                onClick={onRefreshModels}
                className="p-0.5 rounded text-[#737e94] hover:text-[#e6ecf5] hover:bg-[#1a2230] transition-colors cursor-pointer"
                title="Rescan local model folders"
                aria-label="Rescan local model folders"
              >
                <RefreshCw className="w-3 h-3" />
              </button>
            </div>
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
      </section>

      {/* Right Detail Workspace */}
      <main className="flex-1 flex flex-col min-w-0 overflow-hidden bg-[#0b0e14]">
        {mode === "library" && selectedLocal ? (
          <LocalModelDetail
            isActive={isActive}
            model={selectedLocal}
            localModels={localModels}
            backends={backends}
            routerStatus={routerStatus}
            system={system}
            runningSet={runningSet}
            concurrencyMode={concurrencyMode}
            form={form}
            setForm={setForm}
            isDirty={isConfigDirty}
            savingConfig={savingConfig}
            isModelBusy={busyModelIds.has(selectedLocal.id)}
            detailTab={detailTab}
            onChangeDetailTab={setDetailTab}
            yamlPreview={yamlPreview}
            onSaveConfig={handleSaveConfig}
            onResetForm={() => resetFormFromModel(selectedLocal)}
            onToggleFavorite={handleToggleFavorite}
            onLoadModel={(id) => runModelAction(id, onLoadModel)}
            onUnloadModel={(id) => runModelAction(id, onUnloadModel)}
            onRequestDelete={setDeleteTarget}
            onOpenFolder={onOpenFolder}
            onGoToBackends={() => guardUnsaved(onGoToBackends)}
            onBrowseDiscoverAuthor={(author) =>
              guardUnsaved(() => {
                setMode("discover");
                setHfFormat("gguf");
                setHfTaskFilter("all");
                setHfQuery("");
                setDiscoverFilters({
                  ...DEFAULT_DISCOVER_FILTERS,
                  author,
                });
              })
            }
            onChatWithModel={onChatWithModel}
            availableBackendOptions={availableBackendOptions}
          />
        ) : mode === "discover" && selectedHfRepoId ? (
          <div className="flex-1 overflow-y-auto p-6">
            <DiscoverModelDetail
              repoId={selectedHfRepoId}
              detail={selectedHfDetail}
              loading={hfDetailLoading}
              error={hfDetailError}
              system={system}
              browserOptions={browserOptions}
              onChangeBrowserOptions={setBrowserOptions}
              downloads={downloads}
              localByFilename={localByFilename}
              onRetry={() => setHfDetailReloadTick((t) => t + 1)}
              onSelectRepo={(repoId) => {
                setSelectedHfRepoId(repoId);
                setHfDetailReloadTick(0);
              }}
              onOpenInstalled={handleOpenInstalledFromDiscover}
              onDownloadHfFile={onDownloadHfFile}
              onDownloadHfRepoBundle={onDownloadHfRepoBundle}
              onCancelDownload={onCancelDownload}
              onGoToSettings={onGoToSettings}
            />
          </div>
        ) : (
          <div className="flex-1 flex flex-col items-center justify-center text-center text-[#687389] gap-3 p-6">
            <Box className="w-10 h-10 text-[#2d394f]" />
            <div className="text-sm text-[#9aa4b8] font-medium">
              {mode === "library"
                ? "Select a local model to configure or load"
                : "Select a Hugging Face repository to inspect files"}
            </div>
            <p className="text-xs max-w-sm leading-relaxed">
              {mode === "library"
                ? "Configure context, GPU offload, and preloading, then load weights directly into llama-swap."
                : "Compare quantization sizes and estimated decode speed against your hardware before downloading."}
            </p>
          </div>
        )}
      </main>

      {/* Delete Model Confirmation Dialog */}
      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete model from disk?"
        description={
          deleteTarget ? (
            <>
              Move this{" "}
              {deleteTarget.format.startsWith("ONNX") ||
              deleteTarget.format.startsWith("Safetensors")
                ? "model folder and all of its contents"
                : /-00001-of-\d{5}\.gguf$/i.test(deleteTarget.filePath)
                  ? "split model and all its parts"
                  : "file"}{" "}
              to the Recycle Bin?
              <span className="block break-all font-mono text-[#e6ecf5] mt-1">
                {deleteTarget.filePath}
              </span>
              <span className="block font-mono text-[#8b95aa] mt-0.5">
                {formatBytes(deleteTarget.sizeBytes)}
              </span>
            </>
          ) : null
        }
        confirmLabel="Move to Recycle Bin"
        destructive
        busy={deleteBusy}
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />

      {/* Unsaved Changes Confirmation Dialog */}
      <ConfirmDialog
        open={Boolean(pendingAction)}
        title="Discard unsaved changes?"
        description="You have unsaved configuration edits for this model. Switching now will discard them."
        confirmLabel="Discard Changes"
        destructive
        onConfirm={() => {
          const fn = pendingAction;
          setPendingAction(null);
          if (selectedLocal) resetFormFromModel(selectedLocal);
          fn?.();
        }}
        onCancel={() => setPendingAction(null)}
      />
    </div>
  );
};
