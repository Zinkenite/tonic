export type BenchmarkGroupId = "variant" | "kv" | "threads" | "moe";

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
  isDefault?: boolean;
  qualityWarning?: boolean;
  failed?: boolean;
  error?: string;
}

export function formatFailureLabel(error?: string): string {
  if (error && /timed?\s*out/i.test(error)) return "Timed out";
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
  ctx: number;
  depth: number;
  measuredAt: number;
  baselineDecode: number;
  bestDecode: number;
  groups: BenchmarkGroup[];
}

export interface DropdownSpeedHints {
  variant: Record<string, string>;
  kv: Record<string, string>;
}

const NOISE_THRESHOLD = 0.03; // 3% — avoid recommending overrides for jitter
const Q4_GAIN_THRESHOLD = 0.15; // 15% — Q4_0 only auto-wins on major speedup (e.g. prevents VRAM spill)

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

export function readBenchmarkSuite(key: string): BenchmarkSuiteResult | null {
  try {
    const raw = JSON.parse(localStorage.getItem(key) ?? "null");
    if (
      !raw ||
      raw.version !== 4 ||
      !Array.isArray(raw.groups) ||
      !Number.isFinite(raw.baselineDecode) ||
      !Number.isFinite(raw.bestDecode)
    ) {
      return null;
    }
    const suite = raw as BenchmarkSuiteResult;
    const groups = suite.groups.filter(
      (g) => (g.id as string) !== "offload",
    );
    return groups.length === suite.groups.length
      ? suite
      : { ...suite, groups };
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
