import { useSyncExternalStore } from "react";
import { api } from "../../api";
import {
  appendBenchmarkHistory,
  finalizeGroup,
  writeBenchmarkSuite,
  type BenchmarkCommandLog,
  type BenchmarkEnvironment,
  type BenchmarkGroup,
  type BenchmarkMode,
  type BenchmarkOption,
  type BenchmarkSuiteResult,
  type BenchmarkTelemetryPeak,
  type ContextScalingPoint,
} from "./benchmark";
import { budget, estimateModelMemory } from "./memory";
import { calibration, regime } from "./placement";
import {
  assessModelForHardware,
  estimateHardwareProfile,
} from "../modelAdvisor";
import type {
  BackendCliCaps,
  KvCachePreset,
  LocalModel,
  RustingStrataOptions,
  SystemSnapshot,
} from "../../types";

interface BenchJsonRow {
  n_prompt: number;
  n_gen: number;
  avg_ts?: number;
  stddev_ts?: number;
  min_ts?: number;
  max_ts?: number;
  samples_ts?: number[];
}

export interface ActiveBenchmarkRun {
  modelId: string;
  modelName: string;
  filePath: string;
  mode: BenchmarkMode;
  cacheKey: string;
  startedAt: number;
  stepIndex: number;
  stepTotal: number;
  stepLabel: string;
  cancelling: boolean;
  liveTelemetry?: BenchmarkTelemetryPeak;
}

export interface BenchmarkRunnerSnapshot {
  activeRun: ActiveBenchmarkRun | null;
  errorsByKey: Record<string, string>;
  revision: number;
  lastCompletedKey: string | null;
  lastCompletedRun: BenchmarkSuiteResult | null;
}

export interface DraftBenchmarkSettings {
  variant: string;
  kvCache: "" | KvCachePreset;
  flash?: boolean;
  gpuLayers?: number;
  threads?: number;
  cpuExperts?: number;
  strata?: RustingStrataOptions | null;
  summary: string;
}

export interface StartBenchmarkRunParams {
  mode: BenchmarkMode;
  model: LocalModel;
  backend: string;
  variant: string;
  installedVariants: string[];
  version: string;
  caps?: BackendCliCaps | null;
  system: SystemSnapshot | null;
  effectiveCtx: number;
  threads: number;
  moe: boolean;
  cacheKey: string;
  /** Optional explicit depth override (undefined = auto). */
  depthOverride?: number | null;
  promptTokens?: number;
  genTokens?: number;
  reps?: number;
  /** Draft overrides used by "quick", "scaling", and RustingStrata suite modes. */
  draft?: DraftBenchmarkSettings;
}

let snapshot: BenchmarkRunnerSnapshot = {
  activeRun: null,
  errorsByKey: {},
  revision: 0,
  lastCompletedKey: null,
  lastCompletedRun: null,
};

let cancelled = false;
const listeners = new Set<() => void>();

function emit(next: BenchmarkRunnerSnapshot) {
  snapshot = next;
  for (const listener of listeners) {
    listener();
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): BenchmarkRunnerSnapshot {
  return snapshot;
}

export function useBenchmarkRunner(): BenchmarkRunnerSnapshot {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

export function clearBenchmarkError(cacheKey: string): void {
  if (!(cacheKey in snapshot.errorsByKey)) return;
  const nextErrors = { ...snapshot.errorsByKey };
  delete nextErrors[cacheKey];
  emit({ ...snapshot, errorsByKey: nextErrors });
}

export function stopBenchmarkSuite(): void {
  cancelled = true;
  if (snapshot.activeRun && !snapshot.activeRun.cancelling) {
    emit({
      ...snapshot,
      activeRun: { ...snapshot.activeRun, cancelling: true },
    });
  }
  api.advisorCancelTrial().catch(() => {});
}

interface ParsedRowMetrics {
  steady: number;
  initial?: number;
  stddev?: number;
  min?: number;
  max?: number;
}

function parseRowMetrics(row: BenchJsonRow | undefined): ParsedRowMetrics | null {
  if (!row) return null;
  const samples = Array.isArray(row.samples_ts)
    ? row.samples_ts.filter((n) => Number.isFinite(n) && n > 0)
    : [];
  const warm = samples.length > 1 ? samples.slice(1) : samples;
  const steady =
    warm.length > 0
      ? warm.reduce((sum, n) => sum + n, 0) / warm.length
      : row.avg_ts;
  if (!steady || !Number.isFinite(steady) || steady <= 0) return null;

  let stddev =
    typeof row.stddev_ts === "number" && Number.isFinite(row.stddev_ts)
      ? row.stddev_ts
      : undefined;
  let min =
    typeof row.min_ts === "number" && Number.isFinite(row.min_ts)
      ? row.min_ts
      : undefined;
  let max =
    typeof row.max_ts === "number" && Number.isFinite(row.max_ts)
      ? row.max_ts
      : undefined;

  if (warm.length >= 2) {
    const mean = steady;
    const variance =
      warm.reduce((acc, v) => acc + (v - mean) ** 2, 0) / warm.length;
    stddev = Math.sqrt(variance);
    min = Math.min(...warm);
    max = Math.max(...warm);
  } else if (samples.length === 1) {
    min = samples[0];
    max = samples[0];
  }

  return {
    steady,
    initial: samples[0],
    stddev,
    min,
    max,
  };
}

function formatTrialCommand(
  backend: string,
  filePath: string,
  opts: {
    ctx: number;
    cache: "f16" | "q8_0" | "q4_0" | "q2";
    flash?: boolean;
    gpuLayers?: number;
    threads?: number;
    cpuExperts?: number;
    depth?: number;
    promptTokens?: number;
    genTokens?: number;
    reps?: number;
    gpuBackend?: string;
    kvHost?: boolean;
    vramMarginMb?: number;
    mtpDrafts?: number;
    pleRows?: string;
    arena?: boolean;
  },
): string {
  const fileName = filePath.split(/[\\/]/).pop() ?? filePath;
  if (backend === "rustingstrata") {
    const pp =
      opts.promptTokens ?? (opts.depth && opts.depth >= 128 ? opts.depth : 512);
    const tg = opts.genTokens ?? 64;
    const reps = opts.reps ?? 3;
    const kv =
      opts.cache === "q8_0"
        ? "q8"
        : opts.cache === "q4_0"
          ? "q4"
          : opts.cache === "q2"
            ? "q2"
            : "f16";
    const isCpu = opts.gpuLayers === 0;
    const parts = [
      "rustingstrata bench",
      `--model "${fileName}"`,
      `--pp ${pp}`,
      `--tg ${tg}`,
      `--reps ${reps}`,
      `--ctx ${opts.ctx}`,
      `--kv ${kv}`,
      isCpu ? "--fast-cpu" : "--gpu",
    ];
    if (!isCpu && opts.gpuBackend) parts.push(`--backend ${opts.gpuBackend}`);
    if (!isCpu && opts.kvHost) parts.push("--kv-host all");
    if (opts.vramMarginMb !== undefined)
      parts.push(`--vram-margin ${opts.vramMarginMb}`);
    if (opts.mtpDrafts !== undefined) parts.push(`--mtp ${opts.mtpDrafts}`);
    if (opts.pleRows) parts.push(`--ple-rows ${opts.pleRows}`);
    if (opts.arena) parts.push("--arena");
    return parts.join(" ");
  }

  const fa =
    opts.cache !== "f16" || opts.flash === true
      ? "on"
      : opts.flash === false
        ? "off"
        : "auto";
  const parts = [
    "llama-bench",
    `-m "${fileName}"`,
    `-ctk ${opts.cache}`,
    `-ctv ${opts.cache}`,
    `-fa ${fa}`,
    "--no-warmup",
    `-p ${opts.promptTokens ?? 128}`,
    `-n ${opts.genTokens ?? 64}`,
    `-r ${opts.reps ?? 3}`,
    "-o json",
  ];
  if (opts.depth && opts.depth > 0) parts.push(`-d ${opts.depth}`);
  if (opts.gpuLayers !== undefined) {
    parts.push(`-ngl ${opts.gpuLayers}`);
  } else {
    parts.push("-fitt 1024");
  }
  if (opts.cpuExperts !== undefined) {
    parts.push(`--n-cpu-moe ${opts.cpuExperts}`);
  }
  if (opts.threads !== undefined) {
    parts.push(`-t ${opts.threads}`);
  }
  return parts.join(" ");
}

function mergeTelemetryPeak(
  prev: BenchmarkTelemetryPeak,
  snap: SystemSnapshot | null,
): BenchmarkTelemetryPeak {
  if (!snap) return prev;
  const gpu =
    snap.gpus.find((g) => g.vramTotalMb && g.vramTotalMb > 0) ?? snap.gpus[0];
  const maxOpt = (a?: number | null, b?: number | null) => {
    if (a == null) return b ?? null;
    if (b == null) return a;
    return Math.max(a, b);
  };
  return {
    peakVramMb: maxOpt(prev.peakVramMb, gpu?.vramUsedMb),
    vramTotalMb: gpu?.vramTotalMb ?? prev.vramTotalMb ?? null,
    peakGpuUtilPct: maxOpt(prev.peakGpuUtilPct, gpu?.utilizationPct),
    peakGpuTempC: maxOpt(prev.peakGpuTempC, gpu?.temperatureC),
    peakGpuPowerW: maxOpt(prev.peakGpuPowerW, gpu?.powerDrawW),
    peakRamUsedBytes: maxOpt(prev.peakRamUsedBytes, snap.ramUsedBytes),
    ramTotalBytes: snap.ramTotalBytes || prev.ramTotalBytes || null,
  };
}

function buildScalingDepths(
  effectiveCtx: number,
  isRustingStrata: boolean,
  promptTokens: number,
  genTokens: number,
): number[] {
  if (isRustingStrata) {
    const maxPp = Math.max(256, effectiveCtx - genTokens);
    const candidates = [256, 512, 1024, 2048, 4096, 8192, 16384].filter(
      (p) => p <= maxPp,
    );
    if (candidates.length === 0) return [Math.max(128, Math.min(512, maxPp))];
    if (candidates.length <= 5) return candidates;
    // Keep 5 well-spaced points including lowest and highest
    const step = (candidates.length - 1) / 4;
    const picked = new Set<number>();
    for (let i = 0; i < 5; i++) {
      picked.add(candidates[Math.round(i * step)]);
    }
    return Array.from(picked).sort((a, b) => a - b);
  }

  const maxDepth = Math.max(0, effectiveCtx - promptTokens - genTokens);
  const candidates = [0, 1024, 2048, 4096, 8192, 16384, 32768].filter(
    (d) => d <= maxDepth,
  );
  if (candidates.length === 0) return [0];
  if (candidates.length <= 5) return candidates;
  const nonZero = candidates.slice(1);
  const step = (nonZero.length - 1) / 3;
  const picked = new Set<number>([0]);
  for (let i = 0; i < 4; i++) {
    picked.add(nonZero[Math.round(i * step)]);
  }
  return Array.from(picked).sort((a, b) => a - b);
}

export async function startBenchmarkRun(
  params: StartBenchmarkRunParams,
): Promise<void> {
  if (snapshot.activeRun) return;

  const {
    mode,
    model,
    backend,
    variant,
    installedVariants,
    version,
    caps,
    system,
    effectiveCtx,
    threads,
    moe,
    cacheKey,
    depthOverride,
    draft,
  } = params;

  cancelled = false;
  const startedAt = Date.now();
  const isRustingStrata = backend === "rustingstrata";
  const promptTokens = params.promptTokens ?? (isRustingStrata ? 512 : 128);
  const genTokens = params.genTokens ?? 64;
  const reps = params.reps ?? 3;

  const effectiveVariant = draft?.variant || variant;
  const cpuOnly =
    effectiveVariant.startsWith("cpu") || draft?.gpuLayers === 0;
  const hw = budget(system, cpuOnly);
  const baseMem = estimateModelMemory(model, { ctx: effectiveCtx, slots: 1 });
  const mappedLookup = hw.capacity
    ? (model.ggufMeta?.tensors?.lookupBytes ?? 0)
    : 0;
  const spillsToRam = Boolean(
    hw.capacity && baseMem.totalBytes - mappedLookup > hw.gpu,
  );
  const supportsFlash = Boolean(
    !isRustingStrata &&
      hw.gpu &&
      ((caps?.tuning ?? 0) & (1 << 13)) &&
      caps?.supportsFaValue &&
      variant.startsWith("cuda"),
  );
  const hasNvidiaGpu = Boolean(
    system?.gpus.some(
      (g) =>
        g.cudaVersion != null ||
        /nvidia|geforce|rtx|gtx|quadro|tesla/i.test(g.name || ""),
    ),
  );

  let activeDepth =
    depthOverride !== undefined && depthOverride !== null
      ? depthOverride
      : !cpuOnly && effectiveCtx >= 1024
        ? Math.min(2048, Math.floor(effectiveCtx / 2))
        : 0;

  const comparableVariants = isRustingStrata
    ? []
    : installedVariants.filter((v) => !v.startsWith("cpu") || cpuOnly);
  const hasVariantGroup = mode === "suite" && comparableVariants.length >= 2;
  const hasStrataGpuBackendGroup = Boolean(
    isRustingStrata && !cpuOnly && hasNvidiaGpu,
  );
  const supportsKvQuant = Boolean(
    (isRustingStrata || supportsFlash) &&
      caps?.supportsKvQuant &&
      model.ggufMeta?.kvBytesPerTokenF16 !== 0,
  );
  const hasFlashOff = !isRustingStrata && supportsFlash;
  const hasStrataKvHostGroup = Boolean(
    isRustingStrata && !cpuOnly && model.ggufMeta?.kvBytesPerTokenF16 !== 0,
  );
  const hasStrataArenaGroup = Boolean(
    isRustingStrata &&
      (system?.ramTotalBytes ?? 0) > model.sizeBytes + 6 * 1024 ** 3,
  );
  const hasThreadGroup = !isRustingStrata && threads > 2;
  const hasMoeGroup = Boolean(
    !isRustingStrata &&
      moe &&
      spillsToRam &&
      (caps?.tuning ?? 0) & 64 &&
      model.ggufMeta?.blockCount,
  );
  const moeSteps = hasMoeGroup && model.ggufMeta?.blockCount
    ? Math.ceil(model.ggufMeta.blockCount / 2) === model.ggufMeta.blockCount
      ? 1
      : 2
    : 0;

  const scalingDepths =
    mode === "scaling"
      ? buildScalingDepths(effectiveCtx, isRustingStrata, promptTokens, genTokens)
      : [];

  const plannedSteps =
    mode === "quick"
      ? 1
      : mode === "scaling"
        ? scalingDepths.length
        : (hasVariantGroup
            ? comparableVariants.length
            : hasStrataGpuBackendGroup
              ? 2
              : 1) +
          (supportsKvQuant ? (isRustingStrata ? 3 : 2) : 0) +
          (hasFlashOff ? 1 : 0) +
          (hasStrataKvHostGroup ? 1 : 0) +
          (hasStrataArenaGroup ? 1 : 0) +
          (hasThreadGroup ? 2 : 0) +
          moeSteps;

  let peakTelemetry: BenchmarkTelemetryPeak = mergeTelemetryPeak({}, system);
  const commands: BenchmarkCommandLog[] = [];

  const nextErrors = { ...snapshot.errorsByKey };
  delete nextErrors[cacheKey];
  emit({
    ...snapshot,
    errorsByKey: nextErrors,
    activeRun: {
      modelId: model.id,
      modelName: model.name || model.id,
      filePath: model.filePath,
      mode,
      cacheKey,
      startedAt,
      stepIndex: 0,
      stepTotal: plannedSteps,
      stepLabel: "",
      cancelling: false,
      liveTelemetry: peakTelemetry,
    },
  });

  // Poll hardware telemetry during the benchmark to record live & peak GPU/RAM stats
  let telemetryTimer: ReturnType<typeof setInterval> | null = null;
  let telemetryBusy = false;
  const pollTelemetry = async () => {
    if (telemetryBusy || cancelled) return;
    telemetryBusy = true;
    try {
      const snap = await api.getSystemSnapshot();
      peakTelemetry = mergeTelemetryPeak(peakTelemetry, snap);
      if (snapshot.activeRun && !cancelled) {
        emit({
          ...snapshot,
          activeRun: {
            ...snapshot.activeRun,
            liveTelemetry: peakTelemetry,
          },
        });
      }
    } catch {
      /* Ignore transient telemetry polling failures */
    } finally {
      telemetryBusy = false;
    }
  };
  telemetryTimer = setInterval(() => {
    void pollTelemetry();
  }, 1500);

  let completed = 0;

  const primaryGpu =
    system?.gpus.find((g) => g.vramTotalMb && g.vramTotalMb > 0) ??
    system?.gpus[0];

  const baseEstimate = assessModelForHardware({
    sizeBytes: model.sizeBytes,
    totalMemoryBytes: baseMem.totalBytes,
    ggufMeta: model.ggufMeta,
    quantization: model.quantization,
    system,
    cpuOnly,
  });

  const buildEnv = (usedVariant: string): BenchmarkEnvironment => ({
    backend,
    variant: usedVariant,
    version,
    gpuName: hw.device?.name ?? primaryGpu?.name,
    gpuDriver: primaryGpu?.driverVersion ?? null,
    cudaVersion: primaryGpu?.cudaVersion ?? null,
    cpuName: system?.cpuName,
    physicalCores: system?.physicalCores,
    ramTotalBytes: system?.ramTotalBytes,
    quantization: model.quantization,
    fileSizeBytes: model.sizeBytes,
    promptTokens,
    genTokens,
    reps,
    durationMs: Math.max(0, Date.now() - startedAt),
  });

  const runSingle = async (
    label: string,
    opts: {
      variant: string;
      cache: "f16" | "q8_0" | "q4_0" | "q2";
      flash?: boolean;
      gpuLayers?: number;
      threads?: number;
      cpuExperts?: number;
      depth?: number;
      promptTokens?: number;
      gpuBackend?: string;
      kvHost?: boolean;
      vramMarginMb?: number;
      mtpDrafts?: number;
      pleRows?: string;
      arena?: boolean;
    },
  ): Promise<{
    decode: number;
    prompt: number;
    initialDecode?: number;
    initialPrompt?: number;
    decodeStddev?: number;
    decodeMin?: number;
    decodeMax?: number;
    promptStddev?: number;
    promptMin?: number;
    promptMax?: number;
    command: string;
    rawOutput: string;
  }> => {
    completed += 1;
    if (snapshot.activeRun) {
      emit({
        ...snapshot,
        activeRun: {
          ...snapshot.activeRun,
          stepIndex: completed,
          stepLabel: label,
        },
      });
    }

    const trialDepth = opts.depth !== undefined ? opts.depth : activeDepth;
    const trialPromptTokens = opts.promptTokens ?? promptTokens;

    const invokeTrial = async (depthVal: number) =>
      api.advisorTrial({
        id: model.id,
        backend,
        variant: opts.variant,
        ctx: effectiveCtx,
        cache: opts.cache,
        benchmark: true,
        flash: opts.flash,
        gpuLayers: opts.gpuLayers,
        threads: opts.threads,
        cpuExperts: opts.cpuExperts,
        depth: depthVal > 0 ? depthVal : undefined,
        promptTokens: trialPromptTokens,
        genTokens,
        reps,
        gpuBackend: opts.gpuBackend,
        kvHost: opts.kvHost,
        vramMarginMb: opts.vramMarginMb,
        mtpDrafts: opts.mtpDrafts,
        pleRows: opts.pleRows,
        arena: opts.arena,
      });

    let usedDepth = trialDepth;
    let raw: string;
    try {
      raw = await invokeTrial(usedDepth);
    } catch (err) {
      if (
        !cancelled &&
        usedDepth > 0 &&
        opts.depth === undefined &&
        /invalid|unknown|argument|-d/i.test(String(err))
      ) {
        activeDepth = 0;
        usedDepth = 0;
        raw = await invokeTrial(0);
      } else {
        const cmdStr = formatTrialCommand(backend, model.filePath, {
          ctx: effectiveCtx,
          cache: opts.cache,
          flash: opts.flash,
          gpuLayers: opts.gpuLayers,
          threads: opts.threads,
          cpuExperts: opts.cpuExperts,
          depth: usedDepth,
          promptTokens: trialPromptTokens,
          genTokens,
          reps,
          gpuBackend: opts.gpuBackend,
          kvHost: opts.kvHost,
          vramMarginMb: opts.vramMarginMb,
          mtpDrafts: opts.mtpDrafts,
          pleRows: opts.pleRows,
          arena: opts.arena,
        });
        commands.push({ label, command: cmdStr, error: String(err) });
        throw err;
      }
    }

    const command = formatTrialCommand(backend, model.filePath, {
      ctx: effectiveCtx,
      cache: opts.cache,
      flash: opts.flash,
      gpuLayers: opts.gpuLayers,
      threads: opts.threads,
      cpuExperts: opts.cpuExperts,
      depth: usedDepth,
      promptTokens: trialPromptTokens,
      genTokens,
      reps,
      gpuBackend: opts.gpuBackend,
      kvHost: opts.kvHost,
      vramMarginMb: opts.vramMarginMb,
      mtpDrafts: opts.mtpDrafts,
      pleRows: opts.pleRows,
      arena: opts.arena,
    });
    commands.push({ label, command, rawOutput: raw });

    const data = JSON.parse(raw) as BenchJsonRow[];
    const gen = parseRowMetrics(data.find((d) => d.n_gen > 0));
    const pp = parseRowMetrics(data.find((d) => d.n_prompt > 0));
    if (!gen || !pp) throw new Error("Missing benchmark timings");

    return {
      decode: gen.steady,
      prompt: pp.steady,
      initialDecode: gen.initial,
      initialPrompt: pp.initial,
      decodeStddev: gen.stddev,
      decodeMin: gen.min,
      decodeMax: gen.max,
      promptStddev: pp.stddev,
      promptMin: pp.min,
      promptMax: pp.max,
      command,
      rawOutput: raw,
    };
  };

  const runId = `${startedAt}-${Math.random().toString(36).slice(2, 8)}`;

  const strataPassthrough = isRustingStrata
    ? {
        vramMarginMb: draft?.strata?.vramMarginMb ?? undefined,
        mtpDrafts: draft?.strata?.mtpDrafts ?? undefined,
        pleRows: draft?.strata?.pleRows ?? undefined,
      }
    : {};

  try {
    // ── MODE 1: QUICK CHECK (Current Draft Configuration) ──────────────────
    if (mode === "quick") {
      const draftCache: "f16" | "q8_0" | "q4_0" | "q2" =
        draft?.kvCache === "q8_0" ||
        draft?.kvCache === "q4_0" ||
        (isRustingStrata && draft?.kvCache === "q2")
          ? draft.kvCache
          : "f16";
      const timing = await runSingle("Current Draft", {
        variant: effectiveVariant,
        cache: draftCache,
        flash: draft?.flash,
        gpuLayers: draft?.gpuLayers,
        threads: draft?.threads,
        cpuExperts: draft?.cpuExperts,
        gpuBackend: isRustingStrata
          ? (draft?.strata?.gpuBackend ?? undefined)
          : undefined,
        kvHost: isRustingStrata
          ? Boolean(draft?.strata?.kvHost) || undefined
          : undefined,
        arena: isRustingStrata
          ? Boolean(draft?.strata?.arena) || undefined
          : undefined,
        ...strataPassthrough,
      });
      if (cancelled) return;

      await pollTelemetry();

      const quickOpt: BenchmarkOption = {
        id: "quick:draft",
        label: draft?.summary || `${effectiveVariant} · ${draftCache.toUpperCase()}`,
        shortLabel: "Current Draft",
        value: "draft",
        ...timing,
        isDefault: true,
      };
      const nextResult: BenchmarkSuiteResult = {
        version: 4,
        runId,
        mode: "quick",
        ctx: effectiveCtx,
        depth: activeDepth,
        measuredAt: Date.now(),
        baselineDecode: timing.decode,
        bestDecode: timing.decode,
        baselinePrompt: timing.prompt,
        bestPrompt: timing.prompt,
        estimatedDecode: baseEstimate?.estimatedTokPerSec ?? null,
        draftSummary: draft?.summary,
        bestOption: quickOpt,
        telemetry: peakTelemetry,
        env: buildEnv(effectiveVariant),
        commands,
        groups: [],
      };
      appendBenchmarkHistory(model.filePath, nextResult);
      emit({
        ...snapshot,
        revision: snapshot.revision + 1,
        lastCompletedKey: cacheKey,
        lastCompletedRun: nextResult,
      });
      return;
    }

    // ── MODE 2: CONTEXT SCALING SWEEP ──────────────────────────────────────
    if (mode === "scaling") {
      const draftCache: "f16" | "q8_0" | "q4_0" | "q2" =
        draft?.kvCache === "q8_0" ||
        draft?.kvCache === "q4_0" ||
        (isRustingStrata && draft?.kvCache === "q2")
          ? draft.kvCache
          : "f16";
      const points: ContextScalingPoint[] = [];

      for (const d of scalingDepths) {
        if (cancelled) break;
        const stepLabel = isRustingStrata
          ? `Prompt · ${d.toLocaleString()} tok`
          : `Depth · ${d.toLocaleString()} tok`;
        const memAtDepth = estimateModelMemory(model, {
          ctx: Math.max(d + promptTokens + genTokens, 512),
          slots: 1,
          kvPreset: draft?.kvCache ?? "",
          kvHost: isRustingStrata && Boolean(draft?.strata?.kvHost),
        });
        try {
          const t = await runSingle(stepLabel, {
            variant: effectiveVariant,
            cache: draftCache,
            flash: draft?.flash,
            gpuLayers: draft?.gpuLayers,
            threads: draft?.threads,
            cpuExperts: draft?.cpuExperts,
            depth: isRustingStrata ? 0 : d,
            promptTokens: isRustingStrata ? d : promptTokens,
            gpuBackend: isRustingStrata
              ? (draft?.strata?.gpuBackend ?? undefined)
              : undefined,
            kvHost: isRustingStrata
              ? Boolean(draft?.strata?.kvHost) || undefined
              : undefined,
            arena: isRustingStrata
              ? Boolean(draft?.strata?.arena) || undefined
              : undefined,
            ...strataPassthrough,
          });
          points.push({
            depth: d,
            decode: t.decode,
            prompt: t.prompt,
            initialDecode: t.initialDecode,
            initialPrompt: t.initialPrompt,
            decodeStddev: t.decodeStddev,
            decodeMin: t.decodeMin,
            decodeMax: t.decodeMax,
            promptStddev: t.promptStddev,
            kvBytes: memAtDepth.kvBytes,
            totalBytes: memAtDepth.totalBytes,
            command: t.command,
            rawOutput: t.rawOutput,
          });
        } catch (err) {
          if (cancelled) break;
          points.push({
            depth: d,
            decode: 0,
            prompt: 0,
            kvBytes: memAtDepth.kvBytes,
            totalBytes: memAtDepth.totalBytes,
            failed: true,
            error: String(err),
          });
        }
      }

      if (cancelled) return;
      const passing = points.filter((p) => !p.failed && p.decode > 0);
      if (passing.length === 0) {
        throw new Error(
          points[0]?.error || "All context scaling steps failed",
        );
      }

      await pollTelemetry();
      const firstPass = passing[0];
      const bestPass = passing.reduce((best, p) =>
        p.decode > best.decode ? p : best,
      );

      const nextResult: BenchmarkSuiteResult = {
        version: 4,
        runId,
        mode: "scaling",
        ctx: effectiveCtx,
        depth: passing[passing.length - 1].depth,
        measuredAt: Date.now(),
        baselineDecode: firstPass.decode,
        bestDecode: bestPass.decode,
        baselinePrompt: firstPass.prompt,
        bestPrompt: bestPass.prompt,
        estimatedDecode: baseEstimate?.estimatedTokPerSec ?? null,
        draftSummary: draft?.summary,
        scalingMetric: isRustingStrata ? "prompt" : "depth",
        scalingPoints: points,
        telemetry: peakTelemetry,
        env: buildEnv(effectiveVariant),
        commands,
        groups: [],
      };
      appendBenchmarkHistory(model.filePath, nextResult);
      emit({
        ...snapshot,
        revision: snapshot.revision + 1,
        lastCompletedKey: cacheKey,
        lastCompletedRun: nextResult,
      });
      return;
    }

    // ── MODE 3: FULL TUNING SUITE ──────────────────────────────────────────
    const groups: BenchmarkGroup[] = [];

    let bestVariant = variant;
    let bestCache: "f16" | "q8_0" | "q4_0" | "q2" = "f16";
    let bestFlash: boolean | undefined = undefined;
    let bestThreads: number | undefined = undefined;
    let bestGpuBackend: string | undefined = hasStrataGpuBackendGroup
      ? "cuda"
      : undefined;
    let bestKvHost: boolean | undefined = undefined;
    const strataGpuLayers = isRustingStrata && cpuOnly ? 0 : undefined;

    // 1. Baseline (and Installed Variant group if >=2 variants installed, or RustingStrata GPU Backend group)
    const baseTiming = await runSingle(
      hasVariantGroup
        ? `Variant · ${variant}`
        : hasStrataGpuBackendGroup
          ? "GPU Backend · CUDA"
          : "Baseline · Default",
      {
        variant,
        cache: "f16",
        gpuLayers: strataGpuLayers,
        gpuBackend: bestGpuBackend,
        ...strataPassthrough,
      },
    );

    if (cancelled) return;

    // Calibrate estimator from baseline run
    if (baseEstimate?.estimatedTokPerSec) {
      const groupKey = regime(
        moe,
        Boolean(baseEstimate.spillsToCpu),
        model.sizeBytes,
      );
      const machine = JSON.stringify([
        system?.cpuName,
        hw.device?.name,
        variant,
        version,
        groupKey,
      ]);
      calibration(
        machine,
        model.filePath,
        baseTiming.decode / baseEstimate.estimatedTokPerSec,
      );
      if (system && !cpuOnly) {
        const factor = calibration(machine, "");
        try {
          localStorage.setItem(
            "tonic-browser-calibration",
            JSON.stringify({
              factor,
              group: groupKey,
              gpu: estimateHardwareProfile(system).gpuSummary,
              spill: baseEstimate.spillsToCpu,
              moe,
            }),
          );
        } catch {
          /* Ignore unavailable localStorage */
        }
      }
    }

    let currentBest: BenchmarkOption = {
      id: "baseline",
      label: "Default",
      shortLabel: "Default",
      value: "default",
      ...baseTiming,
      isDefault: true,
    };

    if (hasVariantGroup && !cancelled) {
      const variantOptions: BenchmarkOption[] = [
        {
          id: `variant:${variant}`,
          label: variant,
          shortLabel: variant,
          value: variant,
          ...baseTiming,
          isDefault: true,
        },
      ];
      for (const v of comparableVariants) {
        if (v === variant || cancelled) continue;
        try {
          const t = await runSingle(`Variant · ${v}`, {
            variant: v,
            cache: "f16",
          });
          variantOptions.push({
            id: `variant:${v}`,
            label: v,
            shortLabel: v,
            value: v,
            ...t,
          });
        } catch (e) {
          if (cancelled) break;
          variantOptions.push({
            id: `variant:${v}`,
            label: v,
            shortLabel: v,
            value: v,
            decode: 0,
            prompt: 0,
            failed: true,
            error: String(e),
          });
        }
      }
      if (variantOptions.length >= 2) {
        const g = finalizeGroup("variant", "Installed Variant", variantOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          bestVariant = win.value;
          currentBest = win;
        }
      }
    }

    // 1b. RustingStrata GPU Backend group (CUDA vs Vulkan)
    if (hasStrataGpuBackendGroup && !cancelled) {
      const backendOptions: BenchmarkOption[] = [
        {
          id: "gpuBackend:cuda",
          label: "CUDA (--backend cuda)",
          shortLabel: "CUDA",
          value: "cuda",
          ...baseTiming,
          isDefault: true,
        },
      ];
      try {
        const t = await runSingle("GPU Backend · Vulkan", {
          variant: bestVariant,
          cache: "f16",
          gpuBackend: "vulkan",
          ...strataPassthrough,
        });
        backendOptions.push({
          id: "gpuBackend:vulkan",
          label: "Vulkan (--backend vulkan)",
          shortLabel: "Vulkan",
          value: "vulkan",
          ...t,
        });
      } catch (e) {
        if (!cancelled) {
          backendOptions.push({
            id: "gpuBackend:vulkan",
            label: "Vulkan (--backend vulkan)",
            shortLabel: "Vulkan",
            value: "vulkan",
            decode: 0,
            prompt: 0,
            failed: true,
            error: String(e),
          });
        }
      }
      if (backendOptions.length >= 2) {
        const g = finalizeGroup("gpuBackend", "GPU Backend", backendOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          bestGpuBackend = win.value;
          currentBest = win;
        }
      }
    }

    // 2. KV Cache group (FP16 vs Q8_0 vs Q4_0 vs Q2 [RustingStrata] / FP16 Flash off [llama.cpp])
    if ((supportsKvQuant || hasFlashOff) && !cancelled) {
      const q8Label = isRustingStrata ? "Q8" : "Q8_0 + Flash Attn";
      const q8Short = isRustingStrata ? "Q8" : "Q8_0";
      const q4Label = isRustingStrata ? "Q4" : "Q4_0 + Flash Attn";
      const q4Short = isRustingStrata ? "Q4" : "Q4_0";
      const kvOptions: BenchmarkOption[] = [
        {
          ...currentBest,
          id: "kv:f16",
          label: "Default (FP16)",
          shortLabel: "FP16",
          value: "f16",
          isDefault: true,
        },
      ];
      if (supportsKvQuant && !cancelled) {
        try {
          const t = await runSingle(`KV Cache · ${q8Label}`, {
            variant: bestVariant,
            cache: "q8_0",
            flash: isRustingStrata ? undefined : true,
            gpuLayers: strataGpuLayers,
            gpuBackend: bestGpuBackend,
            ...strataPassthrough,
          });
          kvOptions.push({
            id: "kv:q8_0",
            label: q8Label,
            shortLabel: q8Short,
            value: "q8_0",
            ...t,
          });
        } catch (e) {
          if (!cancelled) {
            kvOptions.push({
              id: "kv:q8_0",
              label: q8Label,
              shortLabel: q8Short,
              value: "q8_0",
              decode: 0,
              prompt: 0,
              failed: true,
              error: String(e),
            });
          }
        }
      }
      if (supportsKvQuant && !cancelled) {
        try {
          const t = await runSingle(`KV Cache · ${q4Label}`, {
            variant: bestVariant,
            cache: "q4_0",
            flash: isRustingStrata ? undefined : true,
            gpuLayers: strataGpuLayers,
            gpuBackend: bestGpuBackend,
            ...strataPassthrough,
          });
          kvOptions.push({
            id: "kv:q4_0",
            label: q4Label,
            shortLabel: q4Short,
            value: "q4_0",
            qualityWarning: true,
            ...t,
          });
        } catch (e) {
          if (!cancelled) {
            kvOptions.push({
              id: "kv:q4_0",
              label: q4Label,
              shortLabel: q4Short,
              value: "q4_0",
              qualityWarning: true,
              decode: 0,
              prompt: 0,
              failed: true,
              error: String(e),
            });
          }
        }
      }
      if (isRustingStrata && supportsKvQuant && !cancelled) {
        try {
          const t = await runSingle("KV Cache · Q2", {
            variant: bestVariant,
            cache: "q2",
            gpuLayers: strataGpuLayers,
            gpuBackend: bestGpuBackend,
            ...strataPassthrough,
          });
          kvOptions.push({
            id: "kv:q2",
            label: "Ultra-compact (Q2)",
            shortLabel: "Q2",
            value: "q2",
            qualityWarning: true,
            ...t,
          });
        } catch (e) {
          if (!cancelled) {
            kvOptions.push({
              id: "kv:q2",
              label: "Ultra-compact (Q2)",
              shortLabel: "Q2",
              value: "q2",
              qualityWarning: true,
              decode: 0,
              prompt: 0,
              failed: true,
              error: String(e),
            });
          }
        }
      }
      if (hasFlashOff && !cancelled) {
        try {
          const t = await runSingle("KV Cache · FP16 (Flash off)", {
            variant: bestVariant,
            cache: "f16",
            flash: false,
          });
          kvOptions.push({
            id: "kv:f16_no_flash",
            label: "FP16 (Flash off)",
            shortLabel: "FP16 no-FA",
            value: "f16_no_flash",
            ...t,
          });
        } catch (e) {
          if (!cancelled) {
            kvOptions.push({
              id: "kv:f16_no_flash",
              label: "FP16 (Flash off)",
              shortLabel: "FP16 no-FA",
              value: "f16_no_flash",
              decode: 0,
              prompt: 0,
              failed: true,
              error: String(e),
            });
          }
        }
      }
      if (kvOptions.length >= 2) {
        const g = finalizeGroup("kv", "KV Cache", kvOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          if (
            win.value === "q8_0" ||
            win.value === "q4_0" ||
            win.value === "q2"
          ) {
            bestCache = win.value;
            bestFlash = isRustingStrata ? undefined : true;
          } else if (win.value === "f16_no_flash") {
            bestCache = "f16";
            bestFlash = false;
          } else {
            bestCache = "f16";
            bestFlash = undefined;
          }
          currentBest = win;
        }
      }
    }

    // 2b. RustingStrata KV Cache Placement group (GPU VRAM vs Host RAM)
    if (hasStrataKvHostGroup && !cancelled) {
      const kvHostOptions: BenchmarkOption[] = [
        {
          ...currentBest,
          id: "kvHost:gpu",
          label: "GPU VRAM (default)",
          shortLabel: "GPU VRAM",
          value: "gpu",
          isDefault: true,
        },
      ];
      try {
        const t = await runSingle("KV Placement · Host RAM", {
          variant: bestVariant,
          cache: bestCache,
          gpuBackend: bestGpuBackend,
          kvHost: true,
          ...strataPassthrough,
        });
        kvHostOptions.push({
          id: "kvHost:host",
          label: "Host RAM (--kv-host all)",
          shortLabel: "Host RAM",
          value: "host",
          ...t,
        });
      } catch (e) {
        if (!cancelled) {
          kvHostOptions.push({
            id: "kvHost:host",
            label: "Host RAM (--kv-host all)",
            shortLabel: "Host RAM",
            value: "host",
            decode: 0,
            prompt: 0,
            failed: true,
            error: String(e),
          });
        }
      }
      if (kvHostOptions.length >= 2) {
        const g = finalizeGroup("kvHost", "KV Cache Placement", kvHostOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          bestKvHost = win.value === "host" ? true : undefined;
          currentBest = win;
        }
      }
    }

    // 2c. RustingStrata Weight Arena group (Off vs On)
    if (hasStrataArenaGroup && !cancelled) {
      const arenaOptions: BenchmarkOption[] = [
        {
          ...currentBest,
          id: "arena:off",
          label: "Default (mmap)",
          shortLabel: "Off",
          value: "off",
          isDefault: true,
        },
      ];
      try {
        const t = await runSingle("Weight Arena · On (--arena)", {
          variant: bestVariant,
          cache: bestCache,
          gpuLayers: strataGpuLayers,
          gpuBackend: bestGpuBackend,
          kvHost: bestKvHost,
          arena: true,
          ...strataPassthrough,
        });
        arenaOptions.push({
          id: "arena:on",
          label: "Weight Arena (--arena)",
          shortLabel: "On",
          value: "on",
          ...t,
        });
      } catch (e) {
        if (!cancelled) {
          arenaOptions.push({
            id: "arena:on",
            label: "Weight Arena (--arena)",
            shortLabel: "On",
            value: "on",
            decode: 0,
            prompt: 0,
            failed: true,
            error: String(e),
          });
        }
      }
      if (arenaOptions.length >= 2) {
        const g = finalizeGroup("arena", "Weight Arena", arenaOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          currentBest = win;
        }
      }
    }

    // 3. CPU Threads group (Auto vs half physical vs all physical)
    if (hasThreadGroup && !cancelled) {
      const half = Math.ceil(threads / 2);
      const threadOptions: BenchmarkOption[] = [
        {
          ...currentBest,
          id: "threads:auto",
          label: "Auto",
          shortLabel: "Auto",
          value: "auto",
          isDefault: true,
        },
      ];
      for (const n of [half, threads]) {
        if (cancelled) break;
        try {
          const t = await runSingle(`CPU Threads · ${n} threads`, {
            variant: bestVariant,
            cache: bestCache,
            flash: bestFlash,
            threads: n,
          });
          threadOptions.push({
            id: `threads:${n}`,
            label: `${n} threads`,
            shortLabel: `${n}T`,
            value: String(n),
            ...t,
          });
        } catch (e) {
          if (cancelled) break;
          threadOptions.push({
            id: `threads:${n}`,
            label: `${n} threads`,
            shortLabel: `${n}T`,
            value: String(n),
            decode: 0,
            prompt: 0,
            failed: true,
            error: String(e),
          });
        }
      }
      if (threadOptions.length >= 2) {
        const g = finalizeGroup("threads", "CPU Threads", threadOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          bestThreads = win.value === "auto" ? undefined : Number(win.value);
          currentBest = win;
        }
      }
    }

    // 4. MoE Expert Placement group (only when MoE + spilling)
    if (hasMoeGroup && model.ggufMeta?.blockCount && !cancelled) {
      const totalBlocks = model.ggufMeta.blockCount;
      const halfBlocks = Math.ceil(totalBlocks / 2);
      const moeCandidates =
        halfBlocks === totalBlocks
          ? [{ n: totalBlocks, label: `All ${totalBlocks} layers on CPU`, short: "All CPU" }]
          : [
              { n: halfBlocks, label: `${halfBlocks} layers on CPU`, short: `${halfBlocks} CPU` },
              { n: totalBlocks, label: `All ${totalBlocks} layers on CPU`, short: "All CPU" },
            ];
      const moeOptions: BenchmarkOption[] = [
        {
          ...currentBest,
          id: "moe:auto",
          label: "Auto placement",
          shortLabel: "Auto",
          value: "auto",
          isDefault: true,
        },
      ];
      for (const cand of moeCandidates) {
        if (cancelled) break;
        try {
          const t = await runSingle(`MoE Experts · ${cand.label}`, {
            variant: bestVariant,
            cache: bestCache,
            flash: bestFlash,
            threads: bestThreads,
            cpuExperts: cand.n,
          });
          moeOptions.push({
            id: `moe:${cand.n}`,
            label: cand.label,
            shortLabel: cand.short,
            value: String(cand.n),
            ...t,
          });
        } catch (e) {
          if (!cancelled) {
            moeOptions.push({
              id: `moe:${cand.n}`,
              label: cand.label,
              shortLabel: cand.short,
              value: String(cand.n),
              decode: 0,
              prompt: 0,
              failed: true,
              error: String(e),
            });
          }
        }
      }
      if (moeOptions.length >= 2) {
        const g = finalizeGroup("moe", "MoE Experts", moeOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) currentBest = win;
      }
    }

    if (!cancelled) {
      await pollTelemetry();
      const nextSuite: BenchmarkSuiteResult = {
        version: 4,
        runId,
        mode: "suite",
        ctx: effectiveCtx,
        depth: activeDepth,
        measuredAt: Date.now(),
        baselineDecode: baseTiming.decode,
        bestDecode: currentBest.decode,
        baselinePrompt: baseTiming.prompt,
        bestPrompt: currentBest.prompt,
        estimatedDecode: baseEstimate?.estimatedTokPerSec ?? null,
        bestOption: currentBest,
        telemetry: peakTelemetry,
        env: buildEnv(bestVariant),
        commands,
        groups,
      };
      writeBenchmarkSuite(cacheKey, nextSuite);
      appendBenchmarkHistory(model.filePath, nextSuite);
      emit({
        ...snapshot,
        revision: snapshot.revision + 1,
        lastCompletedKey: cacheKey,
        lastCompletedRun: nextSuite,
      });
    }
  } catch (e) {
    if (!cancelled) {
      emit({
        ...snapshot,
        errorsByKey: {
          ...snapshot.errorsByKey,
          [cacheKey]: String(e),
        },
      });
    }
  } finally {
    if (telemetryTimer) clearInterval(telemetryTimer);
    emit({
      ...snapshot,
      activeRun: null,
    });
  }
}

export type StartBenchmarkSuiteParams = Omit<StartBenchmarkRunParams, "mode">;

export function startBenchmarkSuite(
  params: StartBenchmarkSuiteParams,
): Promise<void> {
  return startBenchmarkRun({ ...params, mode: "suite" });
}
