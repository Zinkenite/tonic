import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  Gauge,
  RefreshCw,
  Square,
  X,
} from "lucide-react";
import {
  buildBenchmarkCacheKey,
  formatFailureLabel,
  readBenchmarkSuite,
  sortGroupOptions,
  type BenchmarkGroupId,
  type BenchmarkOption,
  type BenchmarkSuiteResult,
} from "../lib/advisor/benchmark";
import {
  startBenchmarkSuite,
  stopBenchmarkSuite,
  useBenchmarkRunner,
} from "../lib/advisor/benchmarkRunner";
import {
  formatBytes,
  type BackendCliCaps,
  type KvCachePreset,
  type LocalModel,
  type SystemSnapshot,
} from "../types";
import { type plan } from "../lib/advisor/plan";
import { formatCtxShort } from "./models/modelUtils";

type Props = {
  model: LocalModel;
  backend: string;
  variant: string;
  installedVariants: string[];
  version: string;
  caps: BackendCliCaps | null;
  advice: ReturnType<typeof plan>;
  system: SystemSnapshot | null;
  draftCtx: number | null;
  formVariant: string;
  setFormVariant: (v: string) => void;
  kvCache: "" | KvCachePreset;
  setKvCache: (v: "" | KvCachePreset) => void;
  args: string;
  setArgs: (v: string) => void;
  onSuiteChange?: (suite: BenchmarkSuiteResult | null) => void;
};

const THREADS_RE = /(?:^|\s)(?:-t|--threads)(?:=|\s+)(\d+)(?=\s|$)/;
const THREADS_STRIP_RE = /(?:^|\s)(?:-t|--threads)(?:=|\s+)\d+(?=\s|$)/g;
const FLASH_OFF_RE = /(?:^|\s)(?:-fa|--flash-attn)(?:=|\s+)off(?=\s|$)/;
const FLASH_STRIP_RE = /(?:^|\s)(?:-fa|--flash-attn)(?:=|\s+)\S+(?=\s|$)/g;
const CPU_MOE_RE = /(?:^|\s)--n-cpu-moe(?:=|\s+)(\d+)(?=\s|$)/;
const CPU_MOE_STRIP_RE = /(?:^|\s)--n-cpu-moe(?:=|\s+)\d+(?=\s|$)/g;

function stripFlag(args: string, pattern: RegExp): string {
  return args.replace(pattern, " ").replace(/\s+/g, " ").trim();
}

function parseNumberFlag(args: string, pattern: RegExp): number | null {
  const m = args.match(pattern);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isFinite(n) ? n : null;
}

export function AdvisorTools({
  model,
  backend,
  variant,
  installedVariants,
  version,
  caps,
  advice: a,
  system,
  draftCtx,
  formVariant,
  setFormVariant,
  kvCache,
  setKvCache,
  args,
  setArgs,
  onSuiteChange,
}: Props) {
  const [expanded, setExpanded] = useState(false);
  const runner = useBenchmarkRunner();

  const threads = system?.physicalCores ?? 0;
  const moe = (model.ggufMeta?.expertCount ?? 0) > 1;
  const effectiveCtx = draftCtx ?? a.ctx;
  const canBenchmark = backend === "llama.cpp" && Boolean(variant);

  const cacheKey = buildBenchmarkCacheKey({
    ctx: effectiveCtx,
    filePath: model.filePath,
    sizeBytes: model.sizeBytes,
    variant,
    version,
    cpuName: system?.cpuName,
    gpuName: a.hw.device?.name,
    threads,
  });
  const suite = readBenchmarkSuite(cacheKey);
  const activeRun = runner.activeRun;
  const busy = activeRun !== null;
  const isThisRun = activeRun?.cacheKey === cacheKey;
  const errorText = runner.errorsByKey[cacheKey] ?? "";

  useEffect(() => {
    onSuiteChange?.(suite);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cacheKey, runner.revision]);

  useEffect(() => {
    if (runner.revision > 0 && runner.lastCompletedKey === cacheKey) {
      setExpanded(true);
    }
  }, [cacheKey, runner.lastCompletedKey, runner.revision]);

  const isOptionActive = (
    groupId: BenchmarkGroupId,
    opt: BenchmarkOption,
  ): boolean => {
    const activeThreads = parseNumberFlag(args, THREADS_RE);
    const activeFlashOff = FLASH_OFF_RE.test(args);
    const activeCpuMoe = parseNumberFlag(args, CPU_MOE_RE);

    switch (groupId) {
      case "variant":
        return (formVariant || variant) === opt.value;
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
    }
  };

  const applyOption = (groupId: BenchmarkGroupId, opt: BenchmarkOption) => {
    if (opt.failed) return;
    switch (groupId) {
      case "variant":
        setFormVariant(opt.value === variant && !formVariant ? "" : opt.value);
        break;
      case "kv":
        if (opt.value === "f16") {
          setKvCache("");
          setArgs(stripFlag(args, FLASH_STRIP_RE));
        } else if (opt.value === "f16_no_flash") {
          setKvCache("");
          const cleaned = stripFlag(args, FLASH_STRIP_RE);
          setArgs(`${cleaned} --flash-attn off`.trim());
        } else if (opt.value === "q8_0" || opt.value === "q4_0") {
          setKvCache(opt.value);
          setArgs(stripFlag(args, FLASH_STRIP_RE));
        }
        break;
      case "threads": {
        const cleaned = stripFlag(args, THREADS_STRIP_RE);
        if (opt.value === "auto") {
          setArgs(cleaned);
        } else {
          setArgs(`${cleaned} --threads ${opt.value}`.trim());
        }
        break;
      }
      case "moe": {
        const cleaned = stripFlag(args, CPU_MOE_STRIP_RE);
        if (opt.value === "auto") {
          setArgs(cleaned);
        } else {
          setArgs(`${cleaned} --n-cpu-moe ${opt.value}`.trim());
        }
        break;
      }
    }
  };

  const applyAllBest = () => {
    if (!suite) return;
    let nextArgs = args;
    let nextKv = kvCache;
    let nextVariant = formVariant;

    for (const group of suite.groups) {
      const winner = group.options.find(
        (o) => o.id === group.bestOptionId && !o.failed,
      );
      if (!winner) continue;
      switch (group.id) {
        case "variant":
          nextVariant =
            winner.value === variant && !formVariant ? "" : winner.value;
          break;
        case "kv":
          if (winner.value === "f16") {
            nextKv = "";
            nextArgs = stripFlag(nextArgs, FLASH_STRIP_RE);
          } else if (winner.value === "f16_no_flash") {
            nextKv = "";
            nextArgs = `${stripFlag(nextArgs, FLASH_STRIP_RE)} --flash-attn off`.trim();
          } else if (winner.value === "q8_0" || winner.value === "q4_0") {
            nextKv = winner.value;
            nextArgs = stripFlag(nextArgs, FLASH_STRIP_RE);
          }
          break;
        case "threads":
          nextArgs = stripFlag(nextArgs, THREADS_STRIP_RE);
          if (winner.value !== "auto") {
            nextArgs = `${nextArgs} --threads ${winner.value}`.trim();
          }
          break;
        case "moe":
          nextArgs = stripFlag(nextArgs, CPU_MOE_STRIP_RE);
          if (winner.value !== "auto") {
            nextArgs = `${nextArgs} --n-cpu-moe ${winner.value}`.trim();
          }
          break;
      }
    }

    setFormVariant(nextVariant);
    setKvCache(nextKv);
    setArgs(nextArgs);
  };

  const runSuite = () => {
    void startBenchmarkSuite({
      model,
      variant,
      installedVariants,
      version,
      caps,
      advice: a,
      system,
      effectiveCtx,
      threads,
      moe,
      cacheKey,
    });
  };

  const statusTone = !system
    ? "text-[#8b95aa]"
    : a.insufficient
      ? "text-rose-300"
      : a.spill && a.hw.capacity
        ? "text-amber-300"
        : "text-emerald-300";

  const statusLine = !system
    ? "Waiting for hardware telemetry…"
    : a.insufficient
      ? "Exceeds free RAM — lower context or free memory."
      : a.spill && a.hw.capacity
        ? `Partial offload (~${formatBytes(a.spill)} spills to RAM)`
        : a.hw.capacity
          ? "Fits current GPU budget"
          : "Host RAM estimate";

  const hasBetterSettingsThanDraft = Boolean(
    suite &&
      suite.groups.some((g) => {
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        return win ? !isOptionActive(g.id, win) : false;
      }),
  );

  const overallGainPct =
    suite && suite.baselineDecode > 0
      ? ((suite.bestDecode - suite.baselineDecode) / suite.baselineDecode) * 100
      : 0;

  return (
    <div className="space-y-2.5 text-[11px] text-[#9aa4b8]">
      {/* State 1: Idle Status Line + Benchmark Trigger */}
      {!busy && !suite && (
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center flex-wrap gap-x-2 gap-y-0.5">
            <span className={`font-medium ${statusTone}`}>{statusLine}</span>
            <span className="text-[#566074]">·</span>
            <span className="font-mono text-[#aeb8cb]">
              {formatBytes(a.mem.totalBytes)} est.
            </span>
          </div>

          {canBenchmark && (
            <button
              type="button"
              disabled={a.insufficient}
              onClick={runSuite}
              title="Measures each speed setting (KV cache, CPU threads, variants) at realistic context depth without changing saved routes"
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-[11px] font-medium text-[#d5deed] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed shrink-0"
            >
              <Gauge className="w-3 h-3 text-[#f5b038]" />
              <span>Benchmark</span>
            </button>
          )}
        </div>
      )}

      {/* State 2: Running Progress Strip (visible across tab/model switches) */}
      {activeRun && (
        <div className="rounded-lg bg-[#0d121c] border border-[#1f2839] p-2.5 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-2 text-[#dce4f2] min-w-0 truncate">
              <RefreshCw className="w-3 h-3 animate-spin text-[#f5a623] shrink-0" />
              <span className="truncate">
                {activeRun.cancelling
                  ? "Stopping benchmark…"
                  : isThisRun
                    ? activeRun.stepLabel
                      ? `Benchmarking ${activeRun.stepLabel}…`
                      : "Preparing benchmark…"
                    : activeRun.stepLabel
                      ? `Benchmarking ${activeRun.modelName} · ${activeRun.stepLabel}…`
                      : `Benchmarking ${activeRun.modelName}…`}
              </span>
            </span>
            <div className="flex items-center gap-2 shrink-0">
              {activeRun.stepTotal > 0 && (
                <span className="font-mono text-[10px] text-[#7c879c]">
                  {Math.min(activeRun.stepIndex, activeRun.stepTotal)} /{" "}
                  {activeRun.stepTotal}
                </span>
              )}
              <button
                type="button"
                disabled={activeRun.cancelling}
                onClick={stopBenchmarkSuite}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-[10px] font-medium text-rose-300 transition-colors cursor-pointer disabled:opacity-50"
              >
                <Square className="w-2.5 h-2.5 fill-current" />
                <span>{activeRun.cancelling ? "Stopping" : "Stop"}</span>
              </button>
            </div>
          </div>
          <div className="h-1 w-full bg-[#1a2230] rounded-full overflow-hidden">
            <div
              className="h-full bg-[#f5a623] transition-all"
              style={{
                width: `${
                  activeRun.stepTotal > 0
                    ? Math.max(
                        8,
                        Math.min(
                          100,
                          Math.round(
                            (activeRun.stepIndex / activeRun.stepTotal) * 100,
                          ),
                        ),
                      )
                    : 12
                }%`,
              }}
            />
          </div>
        </div>
      )}

      {/* State 3: Completed Summary Bar + Compact 2-Column Setting Cards */}
      {!busy && suite && (
        <div className="space-y-2.5">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center flex-wrap gap-x-2 gap-y-0.5">
              <span className="inline-flex items-center gap-1 font-mono font-medium text-[#f3f6fb]">
                <Gauge className="w-3 h-3 text-[#f5b038]" />
                {suite.bestDecode.toFixed(1)} t/s
              </span>
              <span className="text-[#566074]">·</span>
              <span className="text-[#7c879c] font-mono">
                {formatCtxShort(suite.ctx)} ctx
                {suite.depth > 0 ? ` (${formatCtxShort(suite.depth)} depth)` : ""}
              </span>
              {hasBetterSettingsThanDraft && overallGainPct >= 3 ? (
                <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 border border-emerald-500/25 text-emerald-300 text-[10px] font-mono">
                  +{overallGainPct.toFixed(0)}% available
                </span>
              ) : !hasBetterSettingsThanDraft ? (
                <span className="text-emerald-300/80 text-[10px]">
                  Optimal in draft
                </span>
              ) : null}
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              {hasBetterSettingsThanDraft && (
                <button
                  type="button"
                  onClick={applyAllBest}
                  className="px-2.5 py-1 rounded-lg bg-[#261e12] hover:bg-[#332716] border border-[#f5a623]/35 text-[11px] font-medium text-[#f5b038] transition-colors cursor-pointer"
                >
                  Apply best
                </button>
              )}
              <button
                type="button"
                onClick={() => setExpanded((v) => !v)}
                aria-expanded={expanded}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#151c28] hover:bg-[#1c2536] border border-[#222c3e] text-[11px] text-[#aeb8cb] hover:text-[#f3f6fb] transition-colors cursor-pointer"
              >
                <span>Details</span>
                <ChevronDown
                  className={`w-3 h-3 transition-transform ${
                    expanded ? "rotate-180 text-[#f5b038]" : ""
                  }`}
                />
              </button>
              {canBenchmark && (
                <button
                  type="button"
                  disabled={a.insufficient}
                  onClick={runSuite}
                  title="Re-run per-setting benchmark"
                  aria-label="Re-run benchmark"
                  className="p-1.5 rounded-lg bg-[#151c28] hover:bg-[#1c2536] border border-[#222c3e] text-[#8b95aa] hover:text-[#f3f6fb] transition-colors cursor-pointer disabled:opacity-40"
                >
                  <RefreshCw className="w-3 h-3" />
                </button>
              )}
            </div>
          </div>

          {expanded && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {suite.groups.map((group) => {
                const baseline =
                  group.options.find(
                    (o) => o.id === group.baselineOptionId && !o.failed,
                  ) ?? group.options.find((o) => !o.failed);
                const winner = group.options.find(
                  (o) => o.id === group.bestOptionId && !o.failed,
                );
                const succeededCount = group.options.filter(
                  (o) => !o.failed,
                ).length;
                const headerStatus =
                  succeededCount === 0
                    ? "All failed"
                    : succeededCount === 1 && group.options.length > 1
                      ? "Only passing"
                      : group.tied
                        ? "Tied (within 3%)"
                        : `Fastest: ${winner?.shortLabel ?? ""}`;
                const headerTone =
                  succeededCount === 0
                    ? "text-rose-400"
                    : group.tied || succeededCount === 1
                      ? "text-[#6e798f]"
                      : "text-emerald-300";
                return (
                  <div
                    key={group.id}
                    className="rounded-lg border border-[#1e2636] bg-[#0d121c] p-2.5 space-y-1.5"
                  >
                    {/* Card Header */}
                    <div className="flex items-center justify-between gap-2 pb-1 border-b border-[#18202e]">
                      <span className="text-[11px] font-semibold text-[#dce4f2]">
                        {group.title}
                      </span>
                      <span className={`text-[10px] truncate ${headerTone}`}>
                        {headerStatus}
                      </span>
                    </div>

                    {/* Compact Option Rows */}
                    <div className="space-y-1">
                      {sortGroupOptions(group).map((opt) => {
                        const failed = Boolean(opt.failed);
                        const active = isOptionActive(group.id, opt);
                        const isWinner =
                          !failed &&
                          opt.id === group.bestOptionId &&
                          !group.tied &&
                          succeededCount > 1;
                        const deltaPct =
                          !failed &&
                          baseline &&
                          baseline.decode > 0 &&
                          opt.id !== baseline.id
                            ? ((opt.decode - baseline.decode) /
                                baseline.decode) *
                              100
                            : null;
                        const tooltip = failed
                          ? [opt.label, opt.error || "Hardware test failed"]
                              .filter(Boolean)
                              .join("\n")
                          : [
                              `${opt.label}`,
                              `Decode: ${opt.decode.toFixed(1)} t/s`,
                              `Prompt: ${opt.prompt.toFixed(1)} t/s`,
                              opt.initialDecode
                                ? `First sample: ${opt.initialDecode.toFixed(1)} t/s decode`
                                : "",
                              opt.qualityWarning
                                ? "Lower KV precision may reduce output quality."
                                : "",
                            ]
                              .filter(Boolean)
                              .join("\n");

                        return (
                          <div
                            key={opt.id}
                            title={tooltip}
                            className={`flex items-center justify-between gap-2 px-2 py-1 rounded-md text-[11px] ${
                              failed
                                ? "hover:bg-rose-500/[0.06]"
                                : isWinner
                                  ? "bg-emerald-500/8"
                                  : "hover:bg-[#131a27]"
                            }`}
                          >
                            <div className="flex items-center gap-1 min-w-0">
                              <span
                                className={`truncate ${
                                  failed
                                    ? "text-[#7c879c]"
                                    : isWinner || active
                                      ? "text-[#f3f6fb] font-medium"
                                      : "text-[#aeb8cb]"
                                }`}
                              >
                                {opt.label}
                              </span>
                              {!failed && opt.qualityWarning && (
                                <AlertTriangle
                                  className="w-3 h-3 text-amber-400 shrink-0"
                                  aria-label="Lower quality tradeoff"
                                />
                              )}
                            </div>

                            <div className="flex items-center gap-2 shrink-0">
                              {failed ? (
                                <span className="font-mono text-[10px] text-rose-400/90">
                                  {formatFailureLabel(opt.error)}
                                </span>
                              ) : (
                                <>
                                  <span className="font-mono text-[#e6ecf5]">
                                    {opt.decode.toFixed(1)}
                                    <span className="text-[#6e798f] text-[10px]">
                                      {" "}
                                      t/s
                                    </span>
                                  </span>
                                  {deltaPct !== null &&
                                    Math.abs(deltaPct) >= 0.5 && (
                                      <span
                                        className={`font-mono text-[10px] w-10 text-right ${
                                          deltaPct >= 3
                                            ? "text-emerald-400"
                                            : deltaPct <= -3
                                              ? "text-rose-400"
                                              : "text-[#687389]"
                                        }`}
                                      >
                                        {deltaPct >= 0 ? "+" : ""}
                                        {deltaPct.toFixed(1)}%
                                      </span>
                                    )}
                                </>
                              )}
                              {failed ? (
                                <span
                                  className="w-8 flex justify-end text-rose-400"
                                  title={opt.error || "Benchmark failed"}
                                  aria-label="Benchmark failed"
                                >
                                  <X className="w-3.5 h-3.5" />
                                </span>
                              ) : active ? (
                                <span
                                  className="w-8 flex justify-end text-emerald-400"
                                  title="Active in draft"
                                >
                                  <Check className="w-3.5 h-3.5" />
                                </span>
                              ) : (
                                <button
                                  type="button"
                                  onClick={() => applyOption(group.id, opt)}
                                  className="w-8 text-center py-0.5 rounded bg-[#18202e] hover:bg-[#261e12] border border-[#263145] hover:border-[#f5a623]/40 text-[10px] font-medium text-[#b8c2d4] hover:text-[#f5b038] transition-colors cursor-pointer"
                                >
                                  Use
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {a.kvPreset === "q4_0" && (
        <p className="text-amber-300/90">
          Q4 KV cache trades precision for memory and may reduce output quality.
        </p>
      )}

      {errorText && (
        <div className="flex items-start gap-2 rounded-lg bg-rose-500/10 border border-rose-500/25 px-2.5 py-2 text-[11px] text-rose-200">
          <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
          <span className="whitespace-pre-wrap break-words">{errorText}</span>
        </div>
      )}
    </div>
  );
}
