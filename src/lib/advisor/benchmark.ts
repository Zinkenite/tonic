import type {
  KvCachePreset,
  RustingStrataGpuBackend,
  RustingStrataOptions,
} from "../../types";

export type BenchmarkGroupId =
  | "variant"
  | "kv"
  | "threads"
  | "moe"
  | "gpuBackend"
  | "kvHost"
  | "arena";
export type BenchmarkMode = "suite" | "quick" | "scaling";

export interface BenchmarkOption {
  id: string;
  label: string;
  shortLabel: string;
  /** Encoded value for applying this option (e.g. "f16", "q8_0", "8", "cuda-12.4") */
  value: string;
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
  isDefault?: boolean;
  qualityWarning?: boolean;
  failed?: boolean;
  error?: string;
  command?: string;
  rawOutput?: string;
}

export interface ContextScalingPoint {
  depth: number;
  decode: number;
  prompt: number;
  initialDecode?: number;
  initialPrompt?: number;
  decodeStddev?: number;
  decodeMin?: number;
  decodeMax?: number;
  promptStddev?: number;
  kvBytes: number;
  totalBytes: number;
  failed?: boolean;
  error?: string;
  command?: string;
  rawOutput?: string;
}

export interface BenchmarkTelemetryPeak {
  peakVramMb?: number | null;
  vramTotalMb?: number | null;
  peakGpuUtilPct?: number | null;
  peakGpuTempC?: number | null;
  peakGpuPowerW?: number | null;
  peakRamUsedBytes?: number | null;
  ramTotalBytes?: number | null;
}

export interface BenchmarkEnvironment {
  backend: string;
  variant: string;
  version: string;
  gpuName?: string;
  gpuDriver?: string | null;
  cudaVersion?: string | null;
  cpuName?: string;
  physicalCores?: number;
  ramTotalBytes?: number;
  quantization?: string | null;
  fileSizeBytes?: number;
  promptTokens: number;
  genTokens: number;
  reps: number;
  durationMs: number;
}

export interface BenchmarkCommandLog {
  label: string;
  command: string;
  rawOutput?: string;
  error?: string;
}

export function formatFailureLabel(error?: string): string {
  if (error && /timed?\s*out/i.test(error)) return "Timed out";
  if (error && /out of memory|oom|alloc|cudaMalloc|bad_alloc/i.test(error)) {
    return "OOM";
  }
  return "Failed";
}

export interface BenchmarkGroup {
  id: BenchmarkGroupId;
  title: string;
  baselineOptionId: string;
  bestOptionId: string;
  tied: boolean;
  options: BenchmarkOption[];
}

export interface BenchmarkSuiteResult {
  version: 4;
  runId?: string;
  mode?: BenchmarkMode;
  ctx: number;
  depth: number;
  measuredAt: number;
  baselineDecode: number;
  bestDecode: number;
  baselinePrompt?: number;
  bestPrompt?: number;
  estimatedDecode?: number | null;
  draftSummary?: string;
  scalingMetric?: "depth" | "prompt";
  scalingPoints?: ContextScalingPoint[];
  bestOption?: BenchmarkOption;
  telemetry?: BenchmarkTelemetryPeak;
  env?: BenchmarkEnvironment;
  commands?: BenchmarkCommandLog[];
  groups: BenchmarkGroup[];
}

export interface DropdownSpeedHints {
  variant: Record<string, string>;
  kv: Record<string, string>;
}

const NOISE_THRESHOLD = 0.03; // 3% — avoid recommending overrides for jitter
const Q4_GAIN_THRESHOLD = 0.15; // 15% — Q4_0 only auto-wins on major speedup (e.g. prevents VRAM spill)
const MAX_HISTORY_PER_MODEL = 10;

export const THREADS_RE = /(?:^|\s)(?:-t|--threads)(?:=|\s+)(\d+)(?=\s|$)/;
export const THREADS_STRIP_RE = /(?:^|\s)(?:-t|--threads)(?:=|\s+)\d+(?=\s|$)/g;
export const FLASH_OFF_RE = /(?:^|\s)(?:-fa|--flash-attn)(?:=|\s+)off(?=\s|$)/;
export const FLASH_ON_RE = /(?:^|\s)(?:-fa|--flash-attn)(?:=|\s+)(?:on|1)(?=\s|$)/;
export const FLASH_STRIP_RE = /(?:^|\s)(?:-fa|--flash-attn)(?:=|\s+)\S+(?=\s|$)/g;
export const CPU_MOE_RE = /(?:^|\s)--n-cpu-moe(?:=|\s+)(\d+)(?=\s|$)/;
export const CPU_MOE_STRIP_RE = /(?:^|\s)--n-cpu-moe(?:=|\s+)\d+(?=\s|$)/g;

export function stripCliFlag(args: string, pattern: RegExp): string {
  return args.replace(pattern, " ").replace(/\s+/g, " ").trim();
}

export function parseNumberCliFlag(args: string, pattern: RegExp): number | null {
  const m = args.match(pattern);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isFinite(n) ? n : null;
}

export function isBenchmarkOptionActive(params: {
  groupId: BenchmarkGroupId;
  opt: BenchmarkOption;
  formVariant: string;
  resolvedVariant: string;
  kvCache: "" | KvCachePreset;
  args: string;
  strata?: RustingStrataOptions | null;
}): boolean {
  const { groupId, opt, formVariant, resolvedVariant, kvCache, args, strata } =
    params;
  const activeThreads = parseNumberCliFlag(args, THREADS_RE);
  const activeFlashOff = FLASH_OFF_RE.test(args);
  const activeCpuMoe = parseNumberCliFlag(args, CPU_MOE_RE);

  switch (groupId) {
    case "variant":
      return (formVariant || resolvedVariant) === opt.value;
    case "kv":
      if (opt.value === "f16") return kvCache === "" && !activeFlashOff;
      if (opt.value === "f16_no_flash") return kvCache === "" && activeFlashOff;
      return kvCache === opt.value && !activeFlashOff;
    case "threads":
      return opt.value === "auto"
        ? activeThreads === null
        : activeThreads === Number(opt.value);
    case "moe":
      return opt.value === "auto"
        ? activeCpuMoe === null
        : activeCpuMoe === Number(opt.value);
    case "gpuBackend":
      return (strata?.gpuBackend ?? "auto") === opt.value;
    case "kvHost":
      return Boolean(strata?.kvHost) === (opt.value === "host");
    case "arena":
      return Boolean(strata?.arena) === (opt.value === "on");
  }
}

export function computeAppliedOptionDraft(params: {
  groupId: BenchmarkGroupId;
  opt: BenchmarkOption;
  isRustingStrata: boolean;
  formVariant: string;
  resolvedVariant: string;
  kvCache: "" | KvCachePreset;
  args: string;
  strata?: RustingStrataOptions | null;
}): {
  nextVariant: string;
  nextKv: "" | KvCachePreset;
  nextArgs: string;
  nextStrata: RustingStrataOptions | null;
} {
  const {
    groupId,
    opt,
    isRustingStrata,
    formVariant,
    resolvedVariant,
    kvCache,
    args,
    strata,
  } = params;
  let nextVariant = formVariant;
  let nextKv = kvCache;
  let nextArgs = args;
  let nextStrata: RustingStrataOptions | null = strata ? { ...strata } : null;

  if (opt.failed) return { nextVariant, nextKv, nextArgs, nextStrata };

  switch (groupId) {
    case "variant":
      nextVariant =
        opt.value === resolvedVariant && !formVariant ? "" : opt.value;
      break;
    case "kv":
      if (opt.value === "f16") {
        nextKv = "";
        if (!isRustingStrata) nextArgs = stripCliFlag(nextArgs, FLASH_STRIP_RE);
      } else if (opt.value === "f16_no_flash") {
        nextKv = "";
        if (!isRustingStrata) {
          nextArgs =
            `${stripCliFlag(nextArgs, FLASH_STRIP_RE)} --flash-attn off`.trim();
        }
      } else if (
        opt.value === "q8_0" ||
        opt.value === "q4_0" ||
        opt.value === "q2"
      ) {
        nextKv = opt.value;
        if (!isRustingStrata) nextArgs = stripCliFlag(nextArgs, FLASH_STRIP_RE);
      }
      break;
    case "threads": {
      const cleaned = stripCliFlag(nextArgs, THREADS_STRIP_RE);
      nextArgs =
        opt.value === "auto"
          ? cleaned
          : `${cleaned} --threads ${opt.value}`.trim();
      break;
    }
    case "moe": {
      const cleaned = stripCliFlag(nextArgs, CPU_MOE_STRIP_RE);
      nextArgs =
        opt.value === "auto"
          ? cleaned
          : `${cleaned} --n-cpu-moe ${opt.value}`.trim();
      break;
    }
    case "gpuBackend": {
      const base = nextStrata ?? {};
      nextStrata = {
        ...base,
        gpuBackend:
          opt.value === "auto"
            ? null
            : (opt.value as RustingStrataGpuBackend),
      };
      break;
    }
    case "kvHost": {
      const base = nextStrata ?? {};
      nextStrata = {
        ...base,
        kvHost: opt.value === "host" ? true : null,
      };
      break;
    }
    case "arena": {
      const base = nextStrata ?? {};
      nextStrata = {
        ...base,
        arena: opt.value === "on" ? true : null,
      };
      break;
    }
  }

  return { nextVariant, nextKv, nextArgs, nextStrata };
}

export function computeAppliedBestDraft(params: {
  suite: BenchmarkSuiteResult;
  isRustingStrata: boolean;
  formVariant: string;
  resolvedVariant: string;
  kvCache: "" | KvCachePreset;
  args: string;
  strata?: RustingStrataOptions | null;
}): {
  nextVariant: string;
  nextKv: "" | KvCachePreset;
  nextArgs: string;
  nextStrata: RustingStrataOptions | null;
} {
  let state = {
    nextVariant: params.formVariant,
    nextKv: params.kvCache,
    nextArgs: params.args,
    nextStrata: params.strata ? { ...params.strata } : null,
  };
  for (const group of params.suite.groups) {
    const winner = group.options.find(
      (o) => o.id === group.bestOptionId && !o.failed,
    );
    if (!winner) continue;
    state = computeAppliedOptionDraft({
      groupId: group.id,
      opt: winner,
      isRustingStrata: params.isRustingStrata,
      formVariant: state.nextVariant,
      resolvedVariant: params.resolvedVariant,
      kvCache: state.nextKv,
      args: state.nextArgs,
      strata: state.nextStrata,
    });
  }
  return state;
}

export function hasBetterBenchmarkSettingsThanDraft(params: {
  suite: BenchmarkSuiteResult | null;
  formVariant: string;
  resolvedVariant: string;
  kvCache: "" | KvCachePreset;
  args: string;
  strata?: RustingStrataOptions | null;
}): boolean {
  const { suite, formVariant, resolvedVariant, kvCache, args, strata } = params;
  if (!suite || suite.groups.length === 0) return false;
  return suite.groups.some((g) => {
    const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
    return win
      ? !isBenchmarkOptionActive({
          groupId: g.id,
          opt: win,
          formVariant,
          resolvedVariant,
          kvCache,
          args,
          strata,
        })
      : false;
  });
}

/**
 * Picks the recommended winner for a single setting group while applying
 * noise and quality guardrails.
 */
export function finalizeGroup(
  id: BenchmarkGroupId,
  title: string,
  options: BenchmarkOption[],
): BenchmarkGroup {
  const succeeded = options.filter((o) => !o.failed);
  const baseline = succeeded.find((o) => o.isDefault) ?? succeeded[0];
  const sorted = succeeded.slice().sort((a, b) => b.decode - a.decode);

  // For KV cache, avoid auto-picking Q4_0 unless it beats the best higher-precision option by >= 15%
  let winner = sorted[0];
  if (winner && id === "kv" && winner.qualityWarning) {
    const bestSafe = sorted.find((o) => !o.qualityWarning);
    if (
      bestSafe &&
      bestSafe.decode > 0 &&
      (winner.decode - bestSafe.decode) / bestSafe.decode < Q4_GAIN_THRESHOLD
    ) {
      winner = bestSafe;
    }
  }

  const gainOverBaseline =
    baseline && winner && baseline.decode > 0
      ? (winner.decode - baseline.decode) / baseline.decode
      : 0;
  const tied =
    !baseline ||
    !winner ||
    (succeeded.length > 1 &&
      (winner.id === baseline.id || gainOverBaseline < NOISE_THRESHOLD));

  const group: BenchmarkGroup = {
    id,
    title,
    baselineOptionId: baseline?.id ?? "",
    bestOptionId: !winner ? "" : tied && baseline ? baseline.id : winner.id,
    tied,
    options,
  };
  return {
    ...group,
    options: sortGroupOptions(group),
  };
}

/**
 * Orders a benchmark group's options from best/fastest at the top to slowest at the bottom,
 * with failed options placed at the end.
 * When a non-tied winner exists (e.g. a safe option preferred over a quality-warned option),
 * it is pinned first; otherwise options are ordered by decode throughput descending.
 */
export function sortGroupOptions(group: BenchmarkGroup): BenchmarkOption[] {
  return group.options.slice().sort((a, b) => {
    if (Boolean(a.failed) !== Boolean(b.failed)) {
      return a.failed ? 1 : -1;
    }
    if (a.failed && b.failed) return 0;
    if (!group.tied) {
      if (a.id === group.bestOptionId && b.id !== group.bestOptionId) return -1;
      if (b.id === group.bestOptionId && a.id !== group.bestOptionId) return 1;
    }
    if (b.decode !== a.decode) return b.decode - a.decode;
    if (a.id === group.bestOptionId && b.id !== group.bestOptionId) return -1;
    if (b.id === group.bestOptionId && a.id !== group.bestOptionId) return 1;
    return Number(Boolean(b.isDefault)) - Number(Boolean(a.isDefault));
  });
}

export function buildBenchmarkCacheKey(params: {
  ctx: number;
  filePath: string;
  sizeBytes: number;
  variant: string;
  version: string;
  cpuName?: string;
  gpuName?: string;
  threads: number;
}): string {
  return JSON.stringify([
    "tonic-bench-v4",
    params.ctx,
    params.filePath,
    params.sizeBytes,
    params.variant,
    params.version,
    params.cpuName ?? "",
    params.gpuName ?? "",
    params.threads,
  ]);
}

function isValidSuite(raw: unknown): raw is BenchmarkSuiteResult {
  if (!raw || typeof raw !== "object") return false;
  const r = raw as Partial<BenchmarkSuiteResult>;
  return (
    r.version === 4 &&
    Array.isArray(r.groups) &&
    Number.isFinite(r.baselineDecode) &&
    Number.isFinite(r.bestDecode)
  );
}

export function readBenchmarkSuite(key: string): BenchmarkSuiteResult | null {
  try {
    const raw = JSON.parse(localStorage.getItem(key) ?? "null");
    if (!isValidSuite(raw)) return null;
    const groups = raw.groups.filter((g) => (g.id as string) !== "offload");
    return groups.length === raw.groups.length ? raw : { ...raw, groups };
  } catch {
    return null;
  }
}

export function writeBenchmarkSuite(
  key: string,
  suite: BenchmarkSuiteResult,
): void {
  try {
    localStorage.setItem(key, JSON.stringify(suite));
  } catch {
    /* Ignore unavailable localStorage */
  }
}

function historyStorageKey(filePath: string): string {
  return `tonic-bench-history-v1:${filePath}`;
}

/**
 * Strip bulky rawOutput strings when persisting history so localStorage stays lean.
 */
function compactForHistory(run: BenchmarkSuiteResult): BenchmarkSuiteResult {
  return {
    ...run,
    groups: run.groups.map((g) => ({
      ...g,
      options: g.options.map((o) => ({
        ...o,
        rawOutput: o.rawOutput ? o.rawOutput.slice(0, 1200) : undefined,
      })),
    })),
    scalingPoints: run.scalingPoints?.map((p) => ({
      ...p,
      rawOutput: p.rawOutput ? p.rawOutput.slice(0, 800) : undefined,
    })),
    commands: run.commands?.slice(0, 16).map((c) => ({
      ...c,
      rawOutput: c.rawOutput ? c.rawOutput.slice(0, 1500) : undefined,
    })),
  };
}

export function readBenchmarkHistory(filePath: string): BenchmarkSuiteResult[] {
  try {
    const raw = JSON.parse(
      localStorage.getItem(historyStorageKey(filePath)) ?? "[]",
    );
    if (!Array.isArray(raw)) return [];
    return raw.filter(isValidSuite);
  } catch {
    return [];
  }
}

export function appendBenchmarkHistory(
  filePath: string,
  run: BenchmarkSuiteResult,
): BenchmarkSuiteResult[] {
  const existing = readBenchmarkHistory(filePath);
  const runId = run.runId ?? `${run.measuredAt}-${Math.random().toString(36).slice(2, 8)}`;
  const entry = compactForHistory({ ...run, runId });
  const next = [
    entry,
    ...existing.filter((r) => r.runId !== entry.runId),
  ].slice(0, MAX_HISTORY_PER_MODEL);
  try {
    localStorage.setItem(historyStorageKey(filePath), JSON.stringify(next));
  } catch {
    // If quota is tight, keep fewer entries
    try {
      localStorage.setItem(
        historyStorageKey(filePath),
        JSON.stringify(next.slice(0, 3)),
      );
    } catch {
      /* Ignore unavailable localStorage */
    }
  }
  return next;
}

export function deleteBenchmarkHistoryRun(
  filePath: string,
  runId: string,
): BenchmarkSuiteResult[] {
  const next = readBenchmarkHistory(filePath).filter((r) => r.runId !== runId);
  try {
    if (next.length === 0) {
      localStorage.removeItem(historyStorageKey(filePath));
    } else {
      localStorage.setItem(historyStorageKey(filePath), JSON.stringify(next));
    }
  } catch {
    /* Ignore unavailable localStorage */
  }
  return next;
}

export function getDropdownSpeedHints(
  suite: BenchmarkSuiteResult | null,
): DropdownSpeedHints {
  const hints: DropdownSpeedHints = { variant: {}, kv: {} };
  if (!suite) return hints;

  for (const group of suite.groups) {
    const baseline =
      group.options.find(
        (o) => o.id === group.baselineOptionId && !o.failed,
      ) ?? group.options.find((o) => !o.failed);
    const targetMap =
      group.id === "variant"
        ? hints.variant
        : group.id === "kv"
          ? hints.kv
          : null;
    if (!targetMap) continue;

    for (const opt of group.options) {
      if (opt.failed) {
        targetMap[opt.value] = formatFailureLabel(opt.error).toLowerCase();
        continue;
      }
      const isWinner = opt.id === group.bestOptionId;
      const deltaPct =
        baseline && baseline.decode > 0 && opt.id !== baseline.id
          ? ((opt.decode - baseline.decode) / baseline.decode) * 100
          : null;
      const parts = [`${opt.decode.toFixed(1)} t/s`];
      if (isWinner && !group.tied) {
        parts.push("fastest");
      } else if (deltaPct !== null && Math.abs(deltaPct) >= 1) {
        parts.push(`${deltaPct >= 0 ? "+" : ""}${deltaPct.toFixed(1)}%`);
      } else if (isWinner && group.tied) {
        parts.push("recommended");
      }
      if (opt.qualityWarning) {
        parts.push("lower quality");
      }
      targetMap[opt.value] = parts.join(" · ");
    }
  }

  return hints;
}

export function getBenchmarkBestPrompt(suite: BenchmarkSuiteResult): number {
  if (suite.bestPrompt && suite.bestPrompt > 0) return suite.bestPrompt;
  if (suite.bestOption && suite.bestOption.prompt > 0) {
    return suite.bestOption.prompt;
  }
  // Fall back to the last group's winning option prompt speed
  for (let i = suite.groups.length - 1; i >= 0; i--) {
    const g = suite.groups[i];
    const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
    if (win && win.prompt > 0) return win.prompt;
  }
  const firstPoint = suite.scalingPoints?.find((p) => !p.failed && p.prompt > 0);
  return firstPoint?.prompt ?? 0;
}

export function formatBenchmarkMarkdownReport(
  modelName: string,
  run: BenchmarkSuiteResult,
): string {
  const modeLabel =
    run.mode === "quick"
      ? "Quick Check"
      : run.mode === "scaling"
        ? "Context Scaling"
        : "Tuning Suite";
  const lines: string[] = [
    `# Benchmark Report: ${modelName}`,
    "",
    `- **Mode:** ${modeLabel}`,
    `- **Date:** ${new Date(run.measuredAt).toLocaleString()}`,
    `- **Context:** ${run.ctx.toLocaleString()} tokens${run.depth > 0 ? ` (depth ${run.depth.toLocaleString()})` : ""}`,
  ];
  if (run.env) {
    const runtime = [run.env.backend, run.env.variant, run.env.version]
      .filter(Boolean)
      .join(" · ");
    lines.push(`- **Runtime:** ${runtime}`);
    if (run.env.gpuName) lines.push(`- **GPU:** ${run.env.gpuName}`);
    if (run.env.cpuName) {
      lines.push(
        `- **CPU:** ${run.env.cpuName}${run.env.physicalCores ? ` (${run.env.physicalCores} cores)` : ""}`,
      );
    }
    lines.push(
      `- **Workload:** pp=${run.env.promptTokens}, tg=${run.env.genTokens}, reps=${run.env.reps}`,
    );
  }
  if (run.telemetry?.peakVramMb) {
    const vramLine = run.telemetry.vramTotalMb
      ? `${(run.telemetry.peakVramMb / 1024).toFixed(2)} / ${(run.telemetry.vramTotalMb / 1024).toFixed(1)} GB`
      : `${(run.telemetry.peakVramMb / 1024).toFixed(2)} GB`;
    lines.push(
      `- **Peak Telemetry:** VRAM ${vramLine}${run.telemetry.peakGpuTempC ? `, ${Math.round(run.telemetry.peakGpuTempC)}°C` : ""}${run.telemetry.peakGpuUtilPct != null ? `, ${Math.round(run.telemetry.peakGpuUtilPct)}% GPU` : ""}`,
    );
  }
  const bestPrompt = getBenchmarkBestPrompt(run);
  lines.push(
    `- **Best Decode:** ${run.bestDecode.toFixed(1)} t/s (baseline ${run.baselineDecode.toFixed(1)} t/s)`,
  );
  if (bestPrompt > 0) {
    lines.push(`- **Prompt Processing:** ${bestPrompt.toFixed(1)} t/s`);
  }

  for (const group of run.groups) {
    lines.push("", `## ${group.title}`, "");
    lines.push("| Option | Decode (t/s) | Prompt (t/s) | Spread | Status |");
    lines.push("| --- | ---: | ---: | ---: | --- |");
    for (const opt of sortGroupOptions(group)) {
      if (opt.failed) {
        lines.push(
          `| ${opt.label} | — | — | — | ${formatFailureLabel(opt.error)} |`,
        );
      } else {
        const spread =
          opt.decodeStddev !== undefined
            ? `±${opt.decodeStddev.toFixed(2)}`
            : opt.decodeMin !== undefined && opt.decodeMax !== undefined
              ? `${opt.decodeMin.toFixed(1)}–${opt.decodeMax.toFixed(1)}`
              : "—";
        const status =
          opt.id === group.bestOptionId && !group.tied
            ? "Best"
            : opt.isDefault
              ? "Baseline"
              : "";
        lines.push(
          `| ${opt.label} | ${opt.decode.toFixed(1)} | ${opt.prompt.toFixed(1)} | ${spread} | ${status} |`,
        );
      }
    }
  }

  if (run.scalingPoints && run.scalingPoints.length > 0) {
    const colLabel =
      run.scalingMetric === "prompt" ? "Prompt Tokens" : "Context Depth";
    lines.push("", `## Context Scaling`, "");
    lines.push(`| ${colLabel} | Decode (t/s) | Prompt (t/s) | Est. KV |`);
    lines.push("| ---: | ---: | ---: | ---: |");
    for (const pt of run.scalingPoints) {
      const kvGb = `${(pt.kvBytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
      if (pt.failed) {
        lines.push(
          `| ${pt.depth.toLocaleString()} | ${formatFailureLabel(pt.error)} | — | ${kvGb} |`,
        );
      } else {
        lines.push(
          `| ${pt.depth.toLocaleString()} | ${pt.decode.toFixed(1)} | ${pt.prompt.toFixed(1)} | ${kvGb} |`,
        );
      }
    }
  }

  return lines.join("\n");
}
