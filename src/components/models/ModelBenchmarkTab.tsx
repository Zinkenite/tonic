import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronRight,
  Clock,
  Copy,
  Gauge,
  History,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { Select } from "../Select";
import {
  buildBenchmarkCacheKey,
  computeAppliedBestDraft,
  computeAppliedOptionDraft,
  CPU_MOE_RE,
  deleteBenchmarkHistoryRun,
  FLASH_OFF_RE,
  FLASH_ON_RE,
  formatBenchmarkMarkdownReport,
  formatFailureLabel,
  getBenchmarkBestPrompt,
  hasBetterBenchmarkSettingsThanDraft,
  isBenchmarkOptionActive,
  parseNumberCliFlag,
  readBenchmarkHistory,
  readBenchmarkSuite,
  sortGroupOptions,
  THREADS_RE,
  type BenchmarkGroupId,
  type BenchmarkMode,
  type BenchmarkOption,
  type BenchmarkSuiteResult,
  type ContextScalingPoint,
} from "../../lib/advisor/benchmark";
import {
  clearBenchmarkError,
  startBenchmarkRun,
  stopBenchmarkSuite,
  useBenchmarkRunner,
  type DraftBenchmarkSettings,
} from "../../lib/advisor/benchmarkRunner";
import {
  budget,
  estimateModelMemory,
  placedBytes,
  rustingStrataDefaultsToNativeCtx,
} from "../../lib/advisor/memory";
import { assessModelForHardware } from "../../lib/modelAdvisor";
import {
  formatBytes,
  type BackendCliCaps,
  type KvCachePreset,
  type LocalModel,
  type RustingStrataOptions,
  type SystemSnapshot,
} from "../../types";
import { formatCtxShort } from "./modelUtils";
import { RustingStrataCalibrationCard } from "./RustingStrataCalibrationCard";
import { useStrataCalibrationRunner } from "../../lib/advisor/strataCalibrationRunner";

export interface ModelBenchmarkTabProps {
  model: LocalModel;
  backend: string;
  variant: string;
  installedVariants: string[];
  version: string;
  caps: BackendCliCaps | null;
  system: SystemSnapshot | null;
  draftCtx: number | null;
  draftSlots: number;
  draftGpuLayers: number | null;
  draftMmproj: string;
  draftStrata: RustingStrataOptions | null;
  onApplyStrata: (next: RustingStrataOptions | null) => void;
  formVariant: string;
  setFormVariant: (v: string) => void;
  kvCache: "" | KvCachePreset;
  setKvCache: (v: "" | KvCachePreset) => void;
  args: string;
  setArgs: (v: string) => void;
  hasCustomCmd: boolean;
  onSuiteChange?: (suite: BenchmarkSuiteResult | null) => void;
  onGoToBackends: () => void;
  onGoToConfig: () => void;
}

const MODE_META: {
  id: BenchmarkMode;
  label: string;
  desc: string;
}[] = [
  {
    id: "suite",
    label: "Tuning Suite",
    desc: "Sweeps backend/variant, KV cache, host-RAM KV / arena (RustingStrata) or Flash Attention, CPU threads & MoE split (llama.cpp).",
  },
  {
    id: "quick",
    label: "Quick Check",
    desc: "Runs a single fast pass using your exact current Configuration draft (no tuning sweep).",
  },
  {
    id: "scaling",
    label: "Context Scaling",
    desc: "Measures how decode speed and KV memory scale as context fills up.",
  },
];

function formatElapsed(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function formatDurationShort(ms?: number): string {
  if (!ms || ms <= 0) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const secs = ms / 1000;
  if (secs < 60) return `${secs.toFixed(1)}s`;
  const m = Math.floor(secs / 60);
  const s = Math.round(secs % 60);
  return `${m}m ${s}s`;
}

function formatRelativeTime(ts: number): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 60) return "just now";
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  const days = Math.floor(hrs / 24);
  if (days < 7) return `${days}d ago`;
  return new Date(ts).toLocaleDateString();
}

function formatSpread(
  stddev?: number,
  min?: number,
  max?: number,
): { text: string; title?: string } {
  if (stddev !== undefined && Number.isFinite(stddev)) {
    const range =
      min !== undefined && max !== undefined
        ? `Range: ${min.toFixed(1)}–${max.toFixed(1)} t/s`
        : undefined;
    return {
      text: `±${stddev >= 10 ? stddev.toFixed(1) : stddev.toFixed(2)}`,
      title: range,
    };
  }
  if (min !== undefined && max !== undefined) {
    return {
      text: `${min.toFixed(1)}–${max.toFixed(1)}`,
      title: "Min–max across repetitions",
    };
  }
  return { text: "—" };
}

function formatPrefillEstimate(promptTokPerSec: number, tokens = 2048): string {
  if (!promptTokPerSec || promptTokPerSec <= 0) return "";
  const secs = tokens / promptTokPerSec;
  if (secs < 1) return `~${Math.round(secs * 1000)}ms / 2K tok`;
  if (secs < 60) return `~${secs.toFixed(1)}s / 2K tok`;
  return `~${(secs / 60).toFixed(1)}m / 2K tok`;
}

function modeBadgeLabel(mode?: BenchmarkMode): string {
  if (mode === "quick") return "Quick";
  if (mode === "scaling") return "Scaling";
  return "Suite";
}

function modeBadgeClass(mode?: BenchmarkMode): string {
  if (mode === "quick") {
    return "bg-sky-500/12 text-sky-300 border-sky-500/25";
  }
  if (mode === "scaling") {
    return "bg-violet-500/12 text-violet-300 border-violet-500/25";
  }
  return "bg-[#261e12] text-[#f5b038] border-[#f5a623]/30";
}

const ContextScalingChart: React.FC<{
  points: ContextScalingPoint[];
  metric: "depth" | "prompt";
}> = ({ points, metric }) => {
  const passing = points.filter((p) => !p.failed && p.decode > 0);
  if (points.length === 0) return null;

  const maxDecode = Math.max(...passing.map((p) => p.decode), 1);
  const minDecode = Math.min(...passing.map((p) => p.decode), maxDecode);
  const yCeiling = maxDecode * 1.12;
  const yFloor = Math.max(0, minDecode * 0.72);
  const ySpan = Math.max(1, yCeiling - yFloor);

  const width = 640;
  const height = 168;
  const padL = 48;
  const padR = 24;
  const padT = 20;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const xAt = (idx: number) =>
    points.length === 1
      ? padL + plotW / 2
      : padL + (idx / (points.length - 1)) * plotW;
  const yAt = (val: number) =>
    padT + plotH - ((val - yFloor) / ySpan) * plotH;

  const polyPoints = points
    .map((p, idx) => (!p.failed && p.decode > 0 ? { x: xAt(idx), y: yAt(p.decode), p, idx } : null))
    .filter((v): v is { x: number; y: number; p: ContextScalingPoint; idx: number } => v !== null);

  const linePath = polyPoints
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
    .join(" ");

  const areaPath =
    polyPoints.length >= 2
      ? `${linePath} L ${polyPoints[polyPoints.length - 1].x.toFixed(1)} ${(padT + plotH).toFixed(1)} L ${polyPoints[0].x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`
      : "";

  const gridTicks = [0, 0.5, 1].map((t) => {
    const val = yFloor + t * ySpan;
    return { val, y: padT + plotH - t * plotH };
  });

  const baseDecode = passing[0]?.decode ?? 0;

  return (
    <div className="space-y-3">
      {/* SVG Line Chart */}
      <div className="rounded-lg bg-[#0c111a] border border-[#1a2232] p-3">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto block"
          role="img"
          aria-label="Decode speed across context depth"
        >
          <defs>
            <linearGradient id="tonicScalingFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#f5a623" stopOpacity="0.22" />
              <stop offset="100%" stopColor="#f5a623" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {gridTicks.map((tick, i) => (
            <g key={i}>
              <line
                x1={padL}
                y1={tick.y}
                x2={width - padR}
                y2={tick.y}
                stroke="#1c2434"
                strokeDasharray={i === 0 ? undefined : "3 3"}
              />
              <text
                x={padL - 8}
                y={tick.y + 3.5}
                textAnchor="end"
                fill="#687389"
                fontSize="10"
                fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
              >
                {tick.val.toFixed(0)}
              </text>
            </g>
          ))}

          {areaPath && <path d={areaPath} fill="url(#tonicScalingFill)" />}
          {linePath && (
            <path
              d={linePath}
              fill="none"
              stroke="#f5a623"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {points.map((pt, idx) => {
            const x = xAt(idx);
            const label =
              pt.depth === 0 ? "0" : formatCtxShort(pt.depth);
            if (pt.failed) {
              return (
                <g key={pt.depth}>
                  <circle
                    cx={x}
                    cy={padT + plotH - 6}
                    r="4"
                    fill="#f43f5e"
                    stroke="#0c111a"
                    strokeWidth="1.5"
                  />
                  <text
                    x={x}
                    y={padT + plotH - 14}
                    textAnchor="middle"
                    fill="#fda4af"
                    fontSize="9.5"
                    fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                  >
                    {formatFailureLabel(pt.error)}
                  </text>
                  <text
                    x={x}
                    y={height - 8}
                    textAnchor="middle"
                    fill="#7c879c"
                    fontSize="10"
                    fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                  >
                    {label}
                  </text>
                </g>
              );
            }
            const y = yAt(pt.decode);
            return (
              <g key={pt.depth}>
                <circle
                  cx={x}
                  cy={y}
                  r="4"
                  fill="#f5b038"
                  stroke="#0c111a"
                  strokeWidth="2"
                />
                <text
                  x={x}
                  y={Math.max(12, y - 9)}
                  textAnchor="middle"
                  fill="#e6ecf5"
                  fontSize="10"
                  fontWeight="600"
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                >
                  {pt.decode.toFixed(1)}
                </text>
                <text
                  x={x}
                  y={height - 8}
                  textAnchor="middle"
                  fill="#8b95aa"
                  fontSize="10"
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                >
                  {label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Numeric Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] border-collapse">
          <thead>
            <tr className="border-b border-[#1c2332] text-[#687389] text-left">
              <th className="py-1.5 pr-3 font-medium">
                {metric === "prompt" ? "Prompt Length" : "Context Depth"}
              </th>
              <th className="py-1.5 px-2 font-medium text-right">Decode</th>
              <th className="py-1.5 px-2 font-medium text-right">vs Start</th>
              <th className="py-1.5 px-2 font-medium text-right">Prompt</th>
              <th className="py-1.5 px-2 font-medium text-right">Spread</th>
              <th className="py-1.5 pl-2 font-medium text-right">Est. KV</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#161e2c]">
            {points.map((pt, idx) => {
              const delta =
                !pt.failed && baseDecode > 0 && idx > 0
                  ? ((pt.decode - baseDecode) / baseDecode) * 100
                  : null;
              const spread = formatSpread(
                pt.decodeStddev,
                pt.decodeMin,
                pt.decodeMax,
              );
              return (
                <tr key={pt.depth} className="hover:bg-[#131a27]/60">
                  <td className="py-1.5 pr-3 font-mono text-[#cfd8e8]">
                    {pt.depth.toLocaleString()} tok
                  </td>
                  <td className="py-1.5 px-2 font-mono text-right">
                    {pt.failed ? (
                      <span
                        className="text-rose-400"
                        title={pt.error || "Failed"}
                      >
                        {formatFailureLabel(pt.error)}
                      </span>
                    ) : (
                      <span className="text-[#f3f6fb] font-medium">
                        {pt.decode.toFixed(1)}{" "}
                        <span className="text-[#687389]">t/s</span>
                      </span>
                    )}
                  </td>
                  <td className="py-1.5 px-2 font-mono text-right">
                    {delta === null ? (
                      <span className="text-[#566074]">base</span>
                    ) : (
                      <span
                        className={
                          delta <= -15
                            ? "text-rose-400"
                            : delta <= -5
                              ? "text-amber-300"
                              : "text-[#8b95aa]"
                        }
                      >
                        {delta >= 0 ? "+" : ""}
                        {delta.toFixed(1)}%
                      </span>
                    )}
                  </td>
                  <td className="py-1.5 px-2 font-mono text-right text-[#aeb8cb]">
                    {pt.failed ? "—" : `${pt.prompt.toFixed(0)} t/s`}
                  </td>
                  <td
                    className="py-1.5 px-2 font-mono text-right text-[#7c879c]"
                    title={spread.title}
                  >
                    {pt.failed ? "—" : spread.text}
                  </td>
                  <td className="py-1.5 pl-2 font-mono text-right text-[#8b95aa]">
                    {formatBytes(pt.kvBytes)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export const ModelBenchmarkTab: React.FC<ModelBenchmarkTabProps> = ({
  model,
  backend,
  variant,
  installedVariants,
  version,
  caps,
  system,
  draftCtx,
  draftSlots,
  draftGpuLayers,
  draftMmproj,
  draftStrata,
  onApplyStrata,
  formVariant,
  setFormVariant,
  kvCache,
  setKvCache,
  args,
  setArgs,
  hasCustomCmd,
  onSuiteChange,
  onGoToBackends,
  onGoToConfig,
}) => {
  const runner = useBenchmarkRunner();
  const isRustingStrata = backend === "rustingstrata";
  const canBenchmark =
    model.format === "GGUF" &&
    (backend === "llama.cpp" || isRustingStrata) &&
    Boolean(variant) &&
    !hasCustomCmd;

  const threads = system?.physicalCores ?? 0;
  const moe = (model.ggufMeta?.expertCount ?? 0) > 1;
  const nativeCtx = model.ggufMeta?.contextLength ?? null;
  const fallbackCtx = isRustingStrata
    ? rustingStrataDefaultsToNativeCtx(model.ggufMeta?.architecture)
      ? nativeCtx
        ? Math.min(nativeCtx, 8192)
        : 8192
      : 4096
    : nativeCtx
      ? Math.min(nativeCtx, 8192)
      : 8192;
  const defaultCtx = draftCtx ?? fallbackCtx;
  const cpuDraft =
    draftGpuLayers === 0 || (formVariant || variant).startsWith("cpu");
  const hwBudget = budget(system, cpuDraft);

  const [mode, setMode] = useState<BenchmarkMode>("suite");
  const [selectedCtx, setSelectedCtx] = useState<number>(defaultCtx);
  const [depthSelection, setDepthSelection] = useState<string>("auto");
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [promptTokens, setPromptTokens] = useState<number>(
    isRustingStrata ? 512 : 128,
  );
  const [genTokens, setGenTokens] = useState<number>(64);
  const [reps, setReps] = useState<number>(3);

  const [selectedHistoryId, setSelectedHistoryId] = useState<string | null>(
    null,
  );
  const [historyVersion, setHistoryVersion] = useState(0);
  const [envOpen, setEnvOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [rawOpen, setRawOpen] = useState(false);
  const [reportCopied, setReportCopied] = useState(false);
  const [copiedCmdIdx, setCopiedCmdIdx] = useState<number | null>(null);
  const [nowTick, setNowTick] = useState(() => Date.now());

  // Reset local view state when switching models or backend
  useEffect(() => {
    setSelectedCtx(defaultCtx);
    setDepthSelection("auto");
    setSelectedHistoryId(null);
    setPromptTokens(backend === "rustingstrata" ? 512 : 128);
    setGenTokens(64);
    setReps(3);
  }, [model.id, backend, defaultCtx]);

  // Tick elapsed timer while benchmark is running
  useEffect(() => {
    if (!runner.activeRun) return;
    setNowTick(Date.now());
    const id = setInterval(() => setNowTick(Date.now()), 500);
    return () => clearInterval(id);
  }, [runner.activeRun]);

  const effectiveCtx = selectedCtx || defaultCtx;
  const cacheKey = buildBenchmarkCacheKey({
    ctx: effectiveCtx,
    filePath: model.filePath,
    sizeBytes: model.sizeBytes,
    variant,
    version,
    cpuName: system?.cpuName,
    gpuName: hwBudget.device?.name,
    threads,
  });

  const cachedSuite = useMemo(
    () => readBenchmarkSuite(cacheKey),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [cacheKey, runner.revision],
  );

  const history = useMemo(
    () => readBenchmarkHistory(model.filePath),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [model.filePath, runner.revision, historyVersion],
  );

  // Notify parent when cached suite updates so header badge & dropdown hints stay synced
  useEffect(() => {
    onSuiteChange?.(cachedSuite);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cachedSuite]);

  // When a run completes for this model, switch view to that newly completed run
  useEffect(() => {
    if (
      runner.revision > 0 &&
      runner.lastCompletedRun &&
      runner.lastCompletedKey === cacheKey
    ) {
      setSelectedHistoryId(runner.lastCompletedRun.runId ?? null);
    }
  }, [runner.revision, runner.lastCompletedKey, runner.lastCompletedRun, cacheKey]);

  const activeRun = runner.activeRun;
  const strataCalRunner = useStrataCalibrationRunner();
  const busy = activeRun !== null || strataCalRunner.activeRun !== null;
  const isThisModelRun = activeRun?.modelId === model.id;
  const errorText = runner.errorsByKey[cacheKey] ?? "";

  // Determine which benchmark result to display:
  // 1) Explicitly chosen history entry, 2) latest history entry if newer than cachedSuite, 3) cachedSuite
  const latestRun: BenchmarkSuiteResult | null = useMemo(() => {
    const latestHist = history[0] ?? null;
    if (cachedSuite && latestHist) {
      return latestHist.measuredAt >= cachedSuite.measuredAt
        ? latestHist
        : cachedSuite;
    }
    return latestHist ?? cachedSuite;
  }, [cachedSuite, history]);

  const displayRun: BenchmarkSuiteResult | null = useMemo(() => {
    if (selectedHistoryId) {
      const found = history.find((r) => r.runId === selectedHistoryId);
      if (found) return found;
    }
    return latestRun;
  }, [selectedHistoryId, history, latestRun]);

  const isViewingArchived = Boolean(
    displayRun &&
      latestRun &&
      displayRun.runId &&
      latestRun.runId &&
      displayRun.runId !== latestRun.runId,
  );

  // Secondary scaling result (if user is looking at a Tuning Suite but also has a Scaling run in history)
  const companionScalingRun = useMemo(() => {
    if (!displayRun || displayRun.mode === "scaling") return null;
    return (
      history.find(
        (r) =>
          r.mode === "scaling" &&
          r.scalingPoints &&
          r.scalingPoints.length > 0 &&
          (!r.env?.backend || r.env.backend === backend),
      ) ?? null
    );
  }, [displayRun, history, backend]);

  const ctxOptions = useMemo(() => {
    const base = [2048, 4096, 8192, 16384, 32768, 65536];
    const native = model.ggufMeta?.contextLength ?? null;
    const set = new Set<number>(
      base.filter((c) => !native || c <= native || c === defaultCtx),
    );
    set.add(defaultCtx);
    if (draftCtx) set.add(draftCtx);
    if (native && native <= 131072) set.add(native);
    return Array.from(set)
      .filter((c) => c >= 512)
      .sort((x, y) => x - y)
      .map((c) => ({
        value: String(c),
        label: `${c.toLocaleString()} ctx`,
        hint:
          c === draftCtx
            ? "Current draft"
            : c === native
              ? "Model native"
              : undefined,
      }));
  }, [model.ggufMeta?.contextLength, defaultCtx, draftCtx]);

  const depthOptions = useMemo(() => {
    const maxAllowed = Math.max(0, effectiveCtx - promptTokens - genTokens);
    const autoDepth =
      !variant.startsWith("cpu") && effectiveCtx >= 1024
        ? Math.min(2048, Math.floor(effectiveCtx / 2))
        : 0;
    const opts: { value: string; label: string; hint?: string }[] = [
      {
        value: "auto",
        label: autoDepth > 0 ? `Auto (${formatCtxShort(autoDepth)})` : "Auto (0)",
        hint: "Realistic conversation fill",
      },
      { value: "0", label: "0 (empty prompt)" },
    ];
    for (const d of [512, 1024, 2048, 4096, 8192, 16384]) {
      if (d <= maxAllowed) {
        opts.push({ value: String(d), label: `${d.toLocaleString()} depth` });
      }
    }
    return opts;
  }, [effectiveCtx, promptTokens, genTokens, variant]);

  const buildDraftSettings = (): DraftBenchmarkSettings => {
    const activeVariant = formVariant || variant;
    const activeThreads = parseNumberCliFlag(args, THREADS_RE) ?? undefined;
    const activeCpuMoe = parseNumberCliFlag(args, CPU_MOE_RE) ?? undefined;
    const activeFlash = isRustingStrata
      ? undefined
      : FLASH_OFF_RE.test(args)
        ? false
        : FLASH_ON_RE.test(args) || Boolean(kvCache)
          ? true
          : undefined;
    const parts = [
      activeVariant,
      kvCache
        ? isRustingStrata
          ? `${kvCache.replace("_0", "").toUpperCase()} KV`
          : `${kvCache.toUpperCase()} + FA`
        : activeFlash === false
          ? "FP16 (no-FA)"
          : "FP16 KV",
      draftGpuLayers === 0
        ? "CPU only"
        : isRustingStrata && draftStrata?.gpuBackend
          ? draftStrata.gpuBackend.toUpperCase()
          : draftGpuLayers !== null
            ? `${draftGpuLayers} GPU layers`
            : "Auto GPU",
    ];
    if (isRustingStrata && draftStrata?.kvHost) parts.push("Host KV");
    if (isRustingStrata && draftStrata?.arena) parts.push("Arena");
    if (isRustingStrata && draftStrata?.mtpDrafts != null) {
      parts.push(`MTP ${draftStrata.mtpDrafts}`);
    }
    if (activeThreads) parts.push(`${activeThreads}T`);
    if (activeCpuMoe) parts.push(`${activeCpuMoe} CPU MoE`);
    return {
      variant: activeVariant,
      kvCache,
      flash: activeFlash,
      gpuLayers: draftGpuLayers ?? undefined,
      threads: activeThreads,
      cpuExperts: activeCpuMoe,
      strata: isRustingStrata ? draftStrata : null,
      summary: parts.join(" · "),
    };
  };

  const triggerRun = (runMode: BenchmarkMode) => {
    const parsedDepth =
      depthSelection === "auto" ? null : Number(depthSelection);
    const safePrompt = Math.max(16, Math.min(32768, Math.round(promptTokens) || 128));
    const safeGen = Math.max(8, Math.min(4096, Math.round(genTokens) || 64));
    const safeReps = Math.max(1, Math.min(10, Math.round(reps) || 3));
    void startBenchmarkRun({
      mode: runMode,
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
      depthOverride: parsedDepth,
      promptTokens: safePrompt,
      genTokens: safeGen,
      reps: safeReps,
      draft: buildDraftSettings(),
    });
  };

  const applyOption = (groupId: BenchmarkGroupId, opt: BenchmarkOption) => {
    const next = computeAppliedOptionDraft({
      groupId,
      opt,
      isRustingStrata,
      formVariant,
      resolvedVariant: variant,
      kvCache,
      args,
      strata: draftStrata,
    });
    setFormVariant(next.nextVariant);
    setKvCache(next.nextKv);
    setArgs(next.nextArgs);
    if (isRustingStrata) onApplyStrata(next.nextStrata);
  };

  const applyAllBest = (targetSuite: BenchmarkSuiteResult) => {
    const next = computeAppliedBestDraft({
      suite: targetSuite,
      isRustingStrata,
      formVariant,
      resolvedVariant: variant,
      kvCache,
      args,
      strata: draftStrata,
    });
    setFormVariant(next.nextVariant);
    setKvCache(next.nextKv);
    setArgs(next.nextArgs);
    if (isRustingStrata) onApplyStrata(next.nextStrata);
  };

  const handleCopyReport = () => {
    if (!displayRun) return;
    navigator.clipboard.writeText(
      formatBenchmarkMarkdownReport(model.name, displayRun),
    );
    setReportCopied(true);
    setTimeout(() => setReportCopied(false), 1600);
  };

  const handleDeleteHistory = (runId?: string) => {
    if (!runId) return;
    deleteBenchmarkHistoryRun(model.filePath, runId);
    if (selectedHistoryId === runId) {
      setSelectedHistoryId(null);
    }
    setHistoryVersion((v) => v + 1);
  };

  // Memory estimate for current benchmark context
  const benchMem = useMemo(
    () =>
      estimateModelMemory(
        { ...model, backendId: backend, rustingstrata: draftStrata },
        {
          ctx: displayRun?.ctx ?? effectiveCtx,
          slots: draftSlots,
          kvPreset: kvCache,
          mmprojOverride: draftMmproj,
          kvHost: isRustingStrata && Boolean(draftStrata?.kvHost),
        },
      ),
    [
      model,
      backend,
      draftStrata,
      displayRun?.ctx,
      effectiveCtx,
      draftSlots,
      kvCache,
      draftMmproj,
      isRustingStrata,
    ],
  );

  const projectedBytes = hwBudget.capacity
    ? placedBytes(benchMem, model.ggufMeta, draftGpuLayers)
    : benchMem.totalBytes;
  const budgetBytes = hwBudget.capacity > 0 ? hwBudget.gpu : hwBudget.ram;
  const spillBytes = hwBudget.capacity
    ? Math.max(0, projectedBytes - hwBudget.gpu)
    : 0;
  const insufficientRam = Boolean(
    system &&
      Math.max(spillBytes, benchMem.totalBytes - hwBudget.gpu) >
        hwBudget.ram * 0.9,
  );
  const fitEstimate = useMemo(
    () =>
      assessModelForHardware({
        cpuOnly: cpuDraft,
        sizeBytes: model.sizeBytes,
        totalMemoryBytes: benchMem.totalBytes,
        quantization: model.quantization,
        ggufMeta: model.ggufMeta,
        mmprojBytes: benchMem.mmprojBytes,
        system,
      }),
    [cpuDraft, model, benchMem, system],
  );

  // ── BLOCKED / UNSUPPORTED STATE ─────────────────────────────────────────
  if (!canBenchmark) {
    const needsInstall =
      model.format === "GGUF" &&
      (backend === "llama.cpp" || isRustingStrata) &&
      !variant;
    return (
      <div className="mt-5 rounded-xl border border-[#1e2636] bg-[#101621] p-6 text-center space-y-3">
        <div className="w-10 h-10 rounded-xl bg-[#161e2e] border border-[#243047] flex items-center justify-center mx-auto text-[#8b95aa]">
          <Gauge className="w-5 h-5" />
        </div>
        <div className="space-y-1 max-w-md mx-auto">
          <h3 className="text-sm font-semibold text-[#f3f6fb]">
            {hasCustomCmd
              ? "Benchmarking disabled for custom commands"
              : needsInstall
                ? `Install ${backend} to run benchmarks`
                : "Benchmarking not available for this model"}
          </h3>
          <p className="text-xs text-[#8b95aa] leading-relaxed">
            {hasCustomCmd
              ? "Clear the Full Custom Command Override in Configuration to run isolated hardware benchmarks."
              : needsInstall
                ? `Hardware benchmarks run the managed ${backend} benchmark utility beside the server binary. Install a variant in Backends first.`
                : `Isolated hardware benchmarking currently supports managed llama.cpp and RustingStrata GGUF models. This model uses ${model.format} (${backend}).`}
          </p>
        </div>
        <div className="pt-1 flex items-center justify-center gap-2">
          {needsInstall ? (
            <button
              type="button"
              onClick={onGoToBackends}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer"
            >
              <span>Open Backends</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onGoToConfig}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#18202e] hover:bg-[#222d40] border border-[#28344a] text-xs font-medium text-[#dce4f2] transition-colors cursor-pointer"
            >
              <span>Back to Configuration</span>
            </button>
          )}
        </div>
      </div>
    );
  }

  const activeModeMeta = MODE_META.find((m) => m.id === mode) ?? MODE_META[0];
  const displayPrompt = displayRun ? getBenchmarkBestPrompt(displayRun) : 0;
  const suiteBetterThanDraft = displayRun
    ? hasBetterBenchmarkSettingsThanDraft({
        suite: displayRun,
        formVariant,
        resolvedVariant: variant,
        kvCache,
        args,
        strata: draftStrata,
      })
    : false;
  const overallGainPct =
    displayRun && displayRun.baselineDecode > 0
      ? ((displayRun.bestDecode - displayRun.baselineDecode) /
          displayRun.baselineDecode) *
        100
      : 0;
  const displayEstimatedDecode =
    displayRun?.estimatedDecode ?? fitEstimate?.estimatedTokPerSec ?? null;

  const scalingPassing =
    displayRun?.scalingPoints?.filter((p) => !p.failed && p.decode > 0) ?? [];
  const scalingRetentionPct =
    scalingPassing.length >= 2 && scalingPassing[0].decode > 0
      ? (scalingPassing[scalingPassing.length - 1].decode /
          scalingPassing[0].decode) *
        100
      : null;

  const peakVramGb = displayRun?.telemetry?.peakVramMb
    ? displayRun.telemetry.peakVramMb / 1024
    : null;
  const totalVramGb = displayRun?.telemetry?.vramTotalMb
    ? displayRun.telemetry.vramTotalMb / 1024
    : null;

  const memToneClass = !system
    ? "text-[#cfd8e8]"
    : insufficientRam
      ? "text-rose-300"
      : spillBytes > 0 && hwBudget.capacity > 0
        ? "text-amber-300"
        : "text-emerald-300";

  return (
    <div className="mt-5 space-y-5">
      {isRustingStrata && (
        <RustingStrataCalibrationCard
          model={model}
          variant={formVariant || variant}
          effectiveCtx={effectiveCtx}
          kvCache={kvCache}
          draftStrata={draftStrata}
          benchmarkBusy={activeRun !== null}
          insufficientRam={insufficientRam}
        />
      )}

      {/* ── 1. CONTROL BAR ─────────────────────────────────────────────── */}
      <section className="rounded-xl border border-[#222c3e] bg-[#101621] p-4 space-y-3">
        <div className="flex items-center justify-between gap-3 flex-wrap">
          {/* Mode Segmented Control */}
          <div
            role="tablist"
            aria-label="Benchmark mode"
            className="inline-flex items-center p-0.5 rounded-lg bg-[#0c1018] border border-[#1e2636]"
          >
            {MODE_META.map((m) => {
              const active = mode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setMode(m.id)}
                  className={`px-2.5 py-1.5 rounded-md text-[11px] font-medium transition-colors cursor-pointer ${
                    active
                      ? "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30"
                      : "text-[#8b95aa] hover:text-[#dce4f2] border border-transparent"
                  }`}
                >
                  {m.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            disabled={busy || insufficientRam}
            onClick={() => triggerRun(mode)}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed shrink-0"
          >
            {busy ? (
              <RefreshCw className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3 h-3 fill-current" />
            )}
            <span>
              {busy
                ? "Running…"
                : displayRun && (displayRun.mode ?? "suite") === mode
                  ? `Re-run ${activeModeMeta.label}`
                  : `Run ${activeModeMeta.label}`}
            </span>
          </button>
        </div>

        <p className="text-[11px] text-[#7c879c] leading-relaxed">
          {activeModeMeta.desc} Runs isolated{" "}
          <span className="font-mono text-[#aeb8cb]">
            {isRustingStrata ? "rustingstrata bench" : "llama-bench"}
          </span>{" "}
          without starting the router or changing saved routes.
        </p>

        {/* Inline Parameters Row */}
        <div className="flex items-center flex-wrap gap-2.5 pt-0.5">
          <Select
            size="sm"
            prefix="Context"
            className="w-44"
            aria-label="Benchmark context size"
            disabled={busy}
            value={String(effectiveCtx)}
            onChange={(v) => setSelectedCtx(Number(v) || defaultCtx)}
            options={ctxOptions}
          />

          {mode !== "scaling" && !isRustingStrata && (
            <Select
              size="sm"
              prefix="Depth"
              className="w-44"
              aria-label="Benchmark KV depth"
              disabled={busy}
              value={depthSelection}
              onChange={setDepthSelection}
              options={depthOptions}
            />
          )}

          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#0d121c] border border-[#1d2536] text-[11px] text-[#8b95aa] font-mono">
            <span>{backend}</span>
            <span className="text-[#3e485c]">·</span>
            <span className="text-[#cfd8e8]">{formVariant || variant}</span>
            {version && (
              <>
                <span className="text-[#3e485c]">·</span>
                <span className="text-[#7c879c]">{version}</span>
              </>
            )}
          </div>

          <button
            type="button"
            onClick={() => setAdvancedOpen((v) => !v)}
            aria-expanded={advancedOpen}
            className={`ml-auto inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] transition-colors cursor-pointer ${
              advancedOpen
                ? "bg-[#1a2232] border-[#33486b] text-[#f3f6fb]"
                : "bg-[#131822] hover:bg-[#18202e] border-[#222c3e] text-[#8b95aa] hover:text-[#dce4f2]"
            }`}
          >
            <SlidersHorizontal className="w-3 h-3" />
            <span>Workload</span>
          </button>
        </div>

        {/* Collapsible Workload Options */}
        {advancedOpen && (
          <div className="pt-2.5 border-t border-[#1c2332] grid grid-cols-1 sm:grid-cols-4 gap-3 items-end">
            <div>
              <label className="block text-[11px] text-[#8b95aa] mb-1">
                Prompt tokens (<span className="font-mono">-p</span>)
              </label>
              <input
                type="number"
                min={16}
                max={32768}
                step={64}
                disabled={busy}
                value={promptTokens}
                onChange={(e) => setPromptTokens(Number(e.target.value) || 128)}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#8b95aa] mb-1">
                Gen tokens (<span className="font-mono">-n</span>)
              </label>
              <input
                type="number"
                min={8}
                max={4096}
                step={32}
                disabled={busy}
                value={genTokens}
                onChange={(e) => setGenTokens(Number(e.target.value) || 64)}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#8b95aa] mb-1">
                Repetitions (<span className="font-mono">-r</span>)
              </label>
              <input
                type="number"
                min={1}
                max={10}
                step={1}
                disabled={busy}
                value={reps}
                onChange={(e) => setReps(Number(e.target.value) || 3)}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#131822] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]"
              />
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                setPromptTokens(isRustingStrata ? 512 : 128);
                setGenTokens(64);
                setReps(3);
                setDepthSelection("auto");
              }}
              className="inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#151c28] hover:bg-[#1d2636] border border-[#222c3e] text-[11px] text-[#aeb8cb] hover:text-[#f3f6fb] transition-colors cursor-pointer disabled:opacity-40"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Reset defaults</span>
            </button>
          </div>
        )}

        {insufficientRam && (
          <div className="flex items-start gap-2 p-2.5 rounded-lg bg-rose-500/10 border border-rose-500/25 text-[11px] text-rose-200">
            <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
            <span>
              Estimated memory exceeds currently available system RAM — lower
              context size above or free memory before benchmarking.
            </span>
          </div>
        )}
      </section>

      {/* ── 2. LIVE ACTIVE RUN BANNER ──────────────────────────────────── */}
      {activeRun && (
        <section className="rounded-xl bg-[#0d121c] border border-[#f5a623]/30 p-4 space-y-2.5">
          <div className="flex items-center justify-between gap-3 flex-wrap">
            <div className="flex items-center gap-2 min-w-0">
              <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#f5a623] shrink-0" />
              <span className="text-xs font-medium text-[#f3f6fb] truncate">
                {activeRun.cancelling
                  ? "Stopping benchmark…"
                  : isThisModelRun
                    ? activeRun.stepLabel
                      ? `Running ${activeRun.stepLabel}…`
                      : "Preparing benchmark…"
                    : `Benchmarking ${activeRun.modelName}${activeRun.stepLabel ? ` · ${activeRun.stepLabel}` : ""}…`}
              </span>
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[#8b95aa]">
                <Clock className="w-3 h-3" />
                {formatElapsed(nowTick - activeRun.startedAt)}
              </span>
              {activeRun.stepTotal > 0 && (
                <span className="font-mono text-[11px] text-[#cfd8e8]">
                  {Math.min(activeRun.stepIndex, activeRun.stepTotal)} /{" "}
                  {activeRun.stepTotal}
                </span>
              )}
              <button
                type="button"
                disabled={activeRun.cancelling}
                onClick={stopBenchmarkSuite}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-[11px] font-medium text-rose-300 transition-colors cursor-pointer disabled:opacity-50"
              >
                <Square className="w-2.5 h-2.5 fill-current" />
                <span>{activeRun.cancelling ? "Stopping" : "Stop"}</span>
              </button>
            </div>
          </div>

          <div className="h-1.5 w-full bg-[#1a2230] rounded-full overflow-hidden">
            <div
              className="h-full bg-[#f5a623] transition-all duration-300"
              style={{
                width: `${
                  activeRun.stepTotal > 0
                    ? Math.max(
                        6,
                        Math.min(
                          100,
                          Math.round(
                            (activeRun.stepIndex / activeRun.stepTotal) * 100,
                          ),
                        ),
                      )
                    : 10
                }%`,
              }}
            />
          </div>

          {activeRun.liveTelemetry &&
            (activeRun.liveTelemetry.peakVramMb != null ||
              activeRun.liveTelemetry.peakGpuTempC != null ||
              activeRun.liveTelemetry.peakGpuUtilPct != null) && (
              <div className="flex items-center flex-wrap gap-x-3 gap-y-1 text-[11px] font-mono text-[#7c879c]">
                <span className="inline-flex items-center gap-1 text-[#9aa4b8]">
                  <Activity className="w-3 h-3 text-emerald-400" />
                  Peak during run:
                </span>
                {activeRun.liveTelemetry.peakVramMb != null && (
                  <span>
                    VRAM{" "}
                    <span className="text-[#cfd8e8]">
                      {(activeRun.liveTelemetry.peakVramMb / 1024).toFixed(1)}
                      {activeRun.liveTelemetry.vramTotalMb
                        ? ` / ${(activeRun.liveTelemetry.vramTotalMb / 1024).toFixed(0)} GB`
                        : " GB"}
                    </span>
                  </span>
                )}
                {activeRun.liveTelemetry.peakGpuUtilPct != null && (
                  <span>
                    GPU{" "}
                    <span className="text-[#cfd8e8]">
                      {Math.round(activeRun.liveTelemetry.peakGpuUtilPct)}%
                    </span>
                  </span>
                )}
                {activeRun.liveTelemetry.peakGpuTempC != null && (
                  <span>
                    Temp{" "}
                    <span className="text-[#cfd8e8]">
                      {Math.round(activeRun.liveTelemetry.peakGpuTempC)}°C
                    </span>
                  </span>
                )}
                {activeRun.liveTelemetry.peakGpuPowerW != null && (
                  <span>
                    Power{" "}
                    <span className="text-[#cfd8e8]">
                      {Math.round(activeRun.liveTelemetry.peakGpuPowerW)}W
                    </span>
                  </span>
                )}
              </div>
            )}
        </section>
      )}

      {/* ── ERROR BANNER ───────────────────────────────────────────────── */}
      {errorText && (
        <div className="flex items-start justify-between gap-2.5 rounded-xl bg-rose-500/10 border border-rose-500/25 px-3.5 py-2.5 text-xs text-rose-200">
          <div className="flex items-start gap-2 min-w-0">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
            <span className="whitespace-pre-wrap break-words">{errorText}</span>
          </div>
          <button
            type="button"
            onClick={() => clearBenchmarkError(cacheKey)}
            className="text-rose-300/70 hover:text-rose-200 cursor-pointer shrink-0"
            aria-label="Dismiss error"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* ── ARCHIVED RUN BANNER ────────────────────────────────────────── */}
      {isViewingArchived && displayRun && (
        <div className="flex items-center justify-between gap-3 px-3.5 py-2 rounded-xl bg-sky-500/10 border border-sky-500/25 text-xs text-sky-200">
          <div className="flex items-center gap-2 min-w-0">
            <History className="w-3.5 h-3.5 text-sky-400 shrink-0" />
            <span className="truncate">
              Viewing archived {modeBadgeLabel(displayRun.mode)} run from{" "}
              <span className="font-mono">
                {new Date(displayRun.measuredAt).toLocaleString()}
              </span>
            </span>
          </div>
          <button
            type="button"
            onClick={() => setSelectedHistoryId(null)}
            className="px-2.5 py-1 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/30 text-[11px] font-medium text-sky-200 transition-colors cursor-pointer shrink-0"
          >
            Return to latest
          </button>
        </div>
      )}

      {/* ── 3. EMPTY STATE (NO RESULTS YET) ────────────────────────────── */}
      {!displayRun && !busy && (
        <section className="rounded-xl border border-[#1e2636] bg-[#101621] p-6 space-y-4">
          <div className="flex items-start gap-3.5">
            <div className="w-10 h-10 rounded-xl bg-[#261e12] border border-[#f5a623]/30 flex items-center justify-center text-[#f5b038] shrink-0">
              <Gauge className="w-5 h-5" />
            </div>
            <div className="space-y-1 min-w-0">
              <h3 className="text-sm font-semibold text-[#f3f6fb]">
                Measure real throughput on your hardware
              </h3>
              <p className="text-xs text-[#8b95aa] leading-relaxed">
                Benchmarking measures steady-state token generation (
                <span className="font-mono text-[#cfd8e8]">tg</span>), prompt
                processing (<span className="font-mono text-[#cfd8e8]">pp</span>
                ), sample variance, and peak GPU telemetry—then lets you apply
                the fastest settings straight to your draft.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-[11px]">
            <div className="rounded-lg bg-[#0d121c] border border-[#1b2333] p-3 space-y-0.5">
              <div className="text-[#687389] uppercase tracking-wider text-[10px] font-semibold">
                Hardware Estimate
              </div>
              <div className="font-mono text-sm font-semibold text-[#e6ecf5]">
                {fitEstimate?.estimatedTokPerSec
                  ? `~${fitEstimate.estimatedTokPerSec.toFixed(0)} t/s`
                  : "Unknown"}
              </div>
              <div className="text-[#7c879c]">
                {fitEstimate?.label ?? "Run a test to calibrate"}
              </div>
            </div>
            <div className="rounded-lg bg-[#0d121c] border border-[#1b2333] p-3 space-y-0.5">
              <div className="text-[#687389] uppercase tracking-wider text-[10px] font-semibold">
                Est. Memory @ {formatCtxShort(effectiveCtx)}
              </div>
              <div className={`font-mono text-sm font-semibold ${memToneClass}`}>
                {formatBytes(projectedBytes)}
              </div>
              <div className="text-[#7c879c] font-mono">
                {budgetBytes > 0
                  ? `of ${formatBytes(budgetBytes)} ${hwBudget.capacity > 0 ? "VRAM" : "RAM"}`
                  : `${formatBytes(benchMem.weightsBytes)} weights`}
              </div>
            </div>
            <div className="rounded-lg bg-[#0d121c] border border-[#1b2333] p-3 space-y-0.5">
              <div className="text-[#687389] uppercase tracking-wider text-[10px] font-semibold">
                Runtime Target
              </div>
              <div className="font-mono text-sm font-semibold text-[#e6ecf5] truncate">
                {variant}
              </div>
              <div className="text-[#7c879c] truncate">
                {hwBudget.device?.name ?? system?.cpuName ?? backend}
              </div>
            </div>
          </div>

          <div className="flex items-center flex-wrap gap-2 pt-1">
            <button
              type="button"
              disabled={insufficientRam}
              onClick={() => {
                setMode("suite");
                triggerRun("suite");
              }}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40"
            >
              <Play className="w-3 h-3 fill-current" />
              <span>Run Tuning Suite</span>
            </button>
            <button
              type="button"
              disabled={insufficientRam}
              onClick={() => {
                setMode("quick");
                triggerRun("quick");
              }}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#161e2c] hover:bg-[#1e283b] border border-[#263248] text-xs font-medium text-[#dce4f2] transition-colors cursor-pointer disabled:opacity-40"
            >
              <span>Quick Check (Current Draft)</span>
            </button>
          </div>
        </section>
      )}

      {/* ── 4. KPI SUMMARY STRIP ───────────────────────────────────────── */}
      {displayRun && (
        <section className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          {/* KPI 1: Decode Speed */}
          <div className="rounded-xl border border-[#1e2636] bg-[#131822] p-3.5 space-y-1">
            <div className="text-[10px] font-semibold tracking-wider uppercase text-[#687389]">
              Decode (TG)
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className="font-mono text-lg font-semibold text-[#f3f6fb]">
                {displayRun.bestDecode.toFixed(1)}
              </span>
              <span className="font-mono text-[11px] text-[#7c879c]">t/s</span>
            </div>
            <div className="text-[11px] text-[#8b95aa] font-mono flex items-center flex-wrap gap-1.5">
              {displayRun.mode !== "quick" &&
              displayRun.mode !== "scaling" &&
              overallGainPct >= 1 ? (
                <>
                  <span>base {displayRun.baselineDecode.toFixed(1)}</span>
                  <span className="text-emerald-400">
                    +{overallGainPct.toFixed(1)}%
                  </span>
                </>
              ) : displayRun.bestOption?.decodeStddev !== undefined ? (
                <span>
                  spread ±{displayRun.bestOption.decodeStddev.toFixed(2)} t/s
                </span>
              ) : (
                <span>{formatCtxShort(displayRun.ctx)} ctx</span>
              )}
            </div>
            {displayEstimatedDecode && displayEstimatedDecode > 0 && (
              <div className="text-[10px] text-[#687389] font-mono">
                Est. ~{displayEstimatedDecode.toFixed(0)} t/s
              </div>
            )}
          </div>

          {/* KPI 2: Prompt Speed */}
          <div className="rounded-xl border border-[#1e2636] bg-[#131822] p-3.5 space-y-1">
            <div className="text-[10px] font-semibold tracking-wider uppercase text-[#687389]">
              Prompt (PP)
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className="font-mono text-lg font-semibold text-[#f3f6fb]">
                {displayPrompt >= 100
                  ? displayPrompt.toFixed(0)
                  : displayPrompt > 0
                    ? displayPrompt.toFixed(1)
                    : "—"}
              </span>
              {displayPrompt > 0 && (
                <span className="font-mono text-[11px] text-[#7c879c]">
                  t/s
                </span>
              )}
            </div>
            <div className="text-[11px] text-[#8b95aa] font-mono">
              {displayPrompt > 0
                ? formatPrefillEstimate(displayPrompt, 2048)
                : "Not measured"}
            </div>
            {displayRun.bestOption?.initialPrompt !== undefined && (
              <div className="text-[10px] text-[#687389] font-mono">
                1st sample {displayRun.bestOption.initialPrompt.toFixed(0)} t/s
              </div>
            )}
          </div>

          {/* KPI 3: Memory & Peak Telemetry */}
          <div className="rounded-xl border border-[#1e2636] bg-[#131822] p-3.5 space-y-1">
            <div className="text-[10px] font-semibold tracking-wider uppercase text-[#687389]">
              {peakVramGb !== null ? "Peak VRAM" : "Est. Memory"}
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className={`font-mono text-lg font-semibold ${memToneClass}`}>
                {peakVramGb !== null
                  ? `${peakVramGb.toFixed(1)} GB`
                  : formatBytes(projectedBytes)}
              </span>
            </div>
            <div className="text-[11px] text-[#8b95aa] font-mono">
              {peakVramGb !== null && totalVramGb !== null
                ? `of ${totalVramGb.toFixed(0)} GB GPU${displayRun.telemetry?.peakGpuTempC ? ` · ${Math.round(displayRun.telemetry.peakGpuTempC)}°C` : ""}`
                : budgetBytes > 0
                  ? `of ${formatBytes(budgetBytes)} ${hwBudget.capacity > 0 ? "VRAM" : "RAM"}`
                  : "Host RAM"}
            </div>
            <div className="text-[10px] text-[#687389] font-mono truncate">
              {formatBytes(benchMem.weightsBytes)} wt ·{" "}
              {formatBytes(benchMem.kvBytes)} KV
            </div>
          </div>

          {/* KPI 4: Config Alignment / Mode Summary */}
          <div className="rounded-xl border border-[#1e2636] bg-[#131822] p-3.5 flex flex-col justify-between gap-1.5">
            <div className="text-[10px] font-semibold tracking-wider uppercase text-[#687389]">
              {displayRun.mode === "scaling"
                ? "Scaling Retention"
                : displayRun.mode === "quick"
                  ? "Draft Snapshot"
                  : "Config Status"}
            </div>

            {displayRun.mode === "scaling" ? (
              <>
                <div className="font-mono text-lg font-semibold text-[#f3f6fb]">
                  {scalingRetentionPct !== null
                    ? `${scalingRetentionPct.toFixed(0)}%`
                    : `${scalingPassing.length} pts`}
                </div>
                <div className="text-[11px] text-[#8b95aa]">
                  {scalingPassing.length >= 2
                    ? `${formatCtxShort(scalingPassing[0].depth)} → ${formatCtxShort(scalingPassing[scalingPassing.length - 1].depth)}`
                    : "Measured"}
                </div>
              </>
            ) : displayRun.mode === "quick" ? (
              <>
                <div className="text-xs font-medium text-sky-300 flex items-center gap-1">
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                  <span>Current draft</span>
                </div>
                <div
                  className="text-[10px] text-[#7c879c] font-mono truncate"
                  title={displayRun.draftSummary}
                >
                  {displayRun.draftSummary || variant}
                </div>
              </>
            ) : suiteBetterThanDraft ? (
              <>
                <div className="text-xs font-medium text-[#f5b038] flex items-center gap-1">
                  <Sparkles className="w-3.5 h-3.5 shrink-0" />
                  <span>
                    {overallGainPct >= 3
                      ? `+${overallGainPct.toFixed(0)}% faster found`
                      : "Faster option found"}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => applyAllBest(displayRun)}
                  className="w-full px-2.5 py-1 rounded-lg bg-[#261e12] hover:bg-[#332716] border border-[#f5a623]/35 text-[11px] font-medium text-[#f5b038] transition-colors cursor-pointer text-center"
                >
                  Apply best to draft
                </button>
              </>
            ) : (
              <>
                <div className="text-xs font-medium text-emerald-300 flex items-center gap-1">
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                  <span>Optimal in draft</span>
                </div>
                <div className="text-[10px] text-[#687389]">
                  {formatRelativeTime(displayRun.measuredAt)}
                </div>
              </>
            )}
          </div>
        </section>
      )}

      {/* ── 5. SETTING SWEEP RESULTS ───────────────────────────────────── */}
      {displayRun && displayRun.groups.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2">
              <span className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                Setting Sweep Results
              </span>
              <span className="text-[11px] font-mono text-[#7c879c]">
                {formatCtxShort(displayRun.ctx)} ctx
                {displayRun.depth > 0
                  ? ` · ${formatCtxShort(displayRun.depth)} depth`
                  : ""}
              </span>
            </div>

            <div className="flex items-center gap-2">
              {suiteBetterThanDraft && (
                <button
                  type="button"
                  onClick={() => applyAllBest(displayRun)}
                  className="px-2.5 py-1 rounded-lg bg-[#261e12] hover:bg-[#332716] border border-[#f5a623]/35 text-[11px] font-medium text-[#f5b038] transition-colors cursor-pointer"
                >
                  Apply best
                </button>
              )}
              <button
                type="button"
                onClick={handleCopyReport}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#151c28] hover:bg-[#1d2636] border border-[#222c3e] text-[11px] text-[#cfd8e8] transition-colors cursor-pointer"
                title="Copy Markdown benchmark report"
              >
                {reportCopied ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3 text-[#8b95aa]" />
                )}
                <span>{reportCopied ? "Copied" : "Copy Report"}</span>
              </button>
            </div>
          </div>

          <div className="space-y-3">
            {displayRun.groups.map((group) => {
              const sorted = sortGroupOptions(group);
              const baseline =
                group.options.find(
                  (o) => o.id === group.baselineOptionId && !o.failed,
                ) ?? group.options.find((o) => !o.failed);
              const winner = group.options.find(
                (o) => o.id === group.bestOptionId && !o.failed,
              );
              const succeeded = group.options.filter((o) => !o.failed);
              const maxGroupDecode = Math.max(
                ...succeeded.map((o) => o.decode),
                1,
              );
              const winnerGainPct =
                winner &&
                baseline &&
                baseline.decode > 0 &&
                winner.id !== baseline.id
                  ? ((winner.decode - baseline.decode) / baseline.decode) * 100
                  : null;

              const headerStatus =
                succeeded.length === 0
                  ? "All failed"
                  : succeeded.length === 1 && group.options.length > 1
                    ? "Only passing"
                    : group.tied
                      ? "Tied (within 3%)"
                      : `Fastest: ${winner?.shortLabel ?? ""}${
                          winnerGainPct !== null
                            ? ` (+${winnerGainPct.toFixed(1)}%)`
                            : ""
                        }`;
              const headerTone =
                succeeded.length === 0
                  ? "text-rose-400"
                  : group.tied || succeeded.length === 1
                    ? "text-[#7c879c]"
                    : "text-emerald-300";

              return (
                <div
                  key={group.id}
                  className="rounded-xl border border-[#1e2636] bg-[#101621] overflow-hidden"
                >
                  <div className="flex items-center justify-between gap-2 px-4 py-2.5 border-b border-[#1a2232] bg-[#0e131d]">
                    <span className="text-xs font-semibold text-[#e6ecf5]">
                      {group.title}
                    </span>
                    <span className={`text-[11px] font-mono ${headerTone}`}>
                      {headerStatus}
                    </span>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-[11px] border-collapse">
                      <thead>
                        <tr className="border-b border-[#18202e] text-[#687389] text-left">
                          <th className="py-2 pl-4 pr-3 font-medium">Option</th>
                          <th className="py-2 px-3 font-medium">
                            Decode (t/s)
                          </th>
                          <th className="py-2 px-3 font-medium text-right">
                            Prompt (t/s)
                          </th>
                          <th className="py-2 px-3 font-medium text-right hidden sm:table-cell">
                            Spread
                          </th>
                          <th className="py-2 pl-2 pr-4 font-medium text-right w-20">
                            Draft
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#161e2c]">
                        {sorted.map((opt) => {
                          const failed = Boolean(opt.failed);
                          const active = isBenchmarkOptionActive({
                            groupId: group.id,
                            opt,
                            formVariant,
                            resolvedVariant: variant,
                            kvCache,
                            args,
                            strata: draftStrata,
                          });
                          const isWinner =
                            !failed &&
                            opt.id === group.bestOptionId &&
                            !group.tied &&
                            succeeded.length > 1;
                          const decodeDelta =
                            !failed &&
                            baseline &&
                            baseline.decode > 0 &&
                            opt.id !== baseline.id
                              ? ((opt.decode - baseline.decode) /
                                  baseline.decode) *
                                100
                              : null;
                          const promptDelta =
                            !failed &&
                            baseline &&
                            baseline.prompt > 0 &&
                            opt.id !== baseline.id
                              ? ((opt.prompt - baseline.prompt) /
                                  baseline.prompt) *
                                100
                              : null;
                          const barPct = failed
                            ? 0
                            : Math.max(
                                6,
                                Math.round(
                                  (opt.decode / maxGroupDecode) * 100,
                                ),
                              );
                          const spread = formatSpread(
                            opt.decodeStddev,
                            opt.decodeMin,
                            opt.decodeMax,
                          );

                          return (
                            <tr
                              key={opt.id}
                              className={
                                failed
                                  ? "bg-rose-500/[0.03]"
                                  : isWinner
                                    ? "bg-emerald-500/[0.06]"
                                    : "hover:bg-[#131a27]/70"
                              }
                            >
                              {/* Option Name */}
                              <td className="py-2.5 pl-4 pr-3">
                                <div className="flex items-center gap-1.5 min-w-0">
                                  <span
                                    className={
                                      failed
                                        ? "text-[#7c879c]"
                                        : isWinner || active
                                          ? "text-[#f3f6fb] font-medium"
                                          : "text-[#c5cfe0]"
                                    }
                                  >
                                    {opt.label}
                                  </span>
                                  {opt.isDefault && (
                                    <span className="px-1.5 py-0.2 rounded bg-[#18202e] border border-[#243047] text-[9.5px] text-[#7c879c]">
                                      base
                                    </span>
                                  )}
                                  {!failed && opt.qualityWarning && (
                                    <span
                                      title="Lower KV precision may reduce output quality on long or subtle tasks"
                                      className="inline-flex items-center text-amber-400"
                                    >
                                      <AlertTriangle className="w-3 h-3" />
                                    </span>
                                  )}
                                </div>
                                {failed && opt.error && (
                                  <div className="text-[10px] text-rose-300/80 font-mono mt-0.5 break-words max-w-md">
                                    {opt.error}
                                  </div>
                                )}
                              </td>

                              {/* Decode + Proportional Bar */}
                              <td className="py-2.5 px-3 min-w-[170px]">
                                {failed ? (
                                  <span className="font-mono text-rose-400">
                                    {formatFailureLabel(opt.error)}
                                  </span>
                                ) : (
                                  <div className="space-y-1">
                                    <div className="flex items-center justify-between gap-2 font-mono">
                                      <span
                                        className="text-[#f3f6fb] font-medium"
                                        title={
                                          opt.initialDecode !== undefined
                                            ? `First sample: ${opt.initialDecode.toFixed(1)} t/s`
                                            : undefined
                                        }
                                      >
                                        {opt.decode.toFixed(1)}
                                      </span>
                                      {decodeDelta !== null &&
                                        Math.abs(decodeDelta) >= 0.5 && (
                                          <span
                                            className={`text-[10px] ${
                                              decodeDelta >= 3
                                                ? "text-emerald-400"
                                                : decodeDelta <= -3
                                                  ? "text-rose-400"
                                                  : "text-[#687389]"
                                            }`}
                                          >
                                            {decodeDelta >= 0 ? "+" : ""}
                                            {decodeDelta.toFixed(1)}%
                                          </span>
                                        )}
                                    </div>
                                    <div className="h-1 w-full rounded-full bg-[#18202e] overflow-hidden">
                                      <div
                                        className={`h-full rounded-full ${
                                          isWinner
                                            ? "bg-emerald-400"
                                            : active
                                              ? "bg-[#f5a623]"
                                              : "bg-[#3d4f6e]"
                                        }`}
                                        style={{ width: `${barPct}%` }}
                                      />
                                    </div>
                                  </div>
                                )}
                              </td>

                              {/* Prompt Speed */}
                              <td className="py-2.5 px-3 text-right font-mono whitespace-nowrap">
                                {failed ? (
                                  <span className="text-[#566074]">—</span>
                                ) : (
                                  <div className="flex flex-col items-end">
                                    <span className="text-[#cfd8e8]">
                                      {opt.prompt >= 100
                                        ? opt.prompt.toFixed(0)
                                        : opt.prompt.toFixed(1)}
                                    </span>
                                    {promptDelta !== null &&
                                      Math.abs(promptDelta) >= 1 && (
                                        <span
                                          className={`text-[10px] ${
                                            promptDelta >= 3
                                              ? "text-emerald-400/90"
                                              : promptDelta <= -3
                                                ? "text-rose-400/90"
                                                : "text-[#687389]"
                                          }`}
                                        >
                                          {promptDelta >= 0 ? "+" : ""}
                                          {promptDelta.toFixed(1)}%
                                        </span>
                                      )}
                                  </div>
                                )}
                              </td>

                              {/* Spread / Variance */}
                              <td
                                className="py-2.5 px-3 text-right font-mono text-[#7c879c] whitespace-nowrap hidden sm:table-cell"
                                title={spread.title}
                              >
                                {failed ? "—" : spread.text}
                              </td>

                              {/* Apply Action */}
                              <td className="py-2.5 pl-2 pr-4 text-right whitespace-nowrap">
                                {failed ? (
                                  <span className="inline-flex items-center justify-end text-rose-400">
                                    <X className="w-3.5 h-3.5" />
                                  </span>
                                ) : active ? (
                                  <span className="inline-flex items-center gap-1 text-[10px] font-medium text-emerald-400">
                                    <Check className="w-3 h-3" />
                                    Active
                                  </span>
                                ) : (
                                  <button
                                    type="button"
                                    onClick={() => applyOption(group.id, opt)}
                                    className="px-2.5 py-0.5 rounded-md bg-[#18202e] hover:bg-[#261e12] border border-[#263145] hover:border-[#f5a623]/40 text-[10px] font-medium text-[#b8c2d4] hover:text-[#f5b038] transition-colors cursor-pointer"
                                  >
                                    Use
                                  </button>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* ── 5B. QUICK CHECK / SINGLE-TRIAL BREAKDOWN ──────────────────── */}
      {displayRun &&
        displayRun.groups.length === 0 &&
        displayRun.mode !== "scaling" &&
        displayRun.bestOption && (
          <section className="rounded-xl border border-[#1e2636] bg-[#101621] overflow-hidden">
            <div className="flex items-center justify-between gap-2 px-4 py-2.5 border-b border-[#1a2232] bg-[#0e131d]">
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold text-[#e6ecf5]">
                  {displayRun.mode === "quick"
                    ? "Quick Check Result"
                    : "Baseline Result"}
                </span>
                {displayRun.draftSummary && (
                  <span className="text-[11px] font-mono text-[#7c879c]">
                    {displayRun.draftSummary}
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={handleCopyReport}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#151c28] hover:bg-[#1d2636] border border-[#222c3e] text-[11px] text-[#cfd8e8] transition-colors cursor-pointer"
              >
                {reportCopied ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3 text-[#8b95aa]" />
                )}
                <span>{reportCopied ? "Copied" : "Copy Report"}</span>
              </button>
            </div>
            <div className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <div className="rounded-lg bg-[#0d121c] border border-[#1a2232] p-3 space-y-1.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-[#687389]">
                  Token Generation (Decode)
                </div>
                <div className="font-mono text-base font-semibold text-[#f3f6fb]">
                  {displayRun.bestOption.decode.toFixed(2)} t/s
                </div>
                <div className="flex items-center flex-wrap gap-x-3 gap-y-0.5 text-[11px] font-mono text-[#7c879c]">
                  {displayRun.bestOption.initialDecode !== undefined && (
                    <span>
                      1st: {displayRun.bestOption.initialDecode.toFixed(1)} t/s
                    </span>
                  )}
                  {displayRun.bestOption.decodeMin !== undefined &&
                    displayRun.bestOption.decodeMax !== undefined && (
                      <span>
                        range: {displayRun.bestOption.decodeMin.toFixed(1)}–
                        {displayRun.bestOption.decodeMax.toFixed(1)}
                      </span>
                    )}
                  {displayRun.bestOption.decodeStddev !== undefined && (
                    <span>
                      ±{displayRun.bestOption.decodeStddev.toFixed(2)}
                    </span>
                  )}
                </div>
              </div>

              <div className="rounded-lg bg-[#0d121c] border border-[#1a2232] p-3 space-y-1.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-[#687389]">
                  Prompt Processing (Prefill)
                </div>
                <div className="font-mono text-base font-semibold text-[#f3f6fb]">
                  {displayRun.bestOption.prompt.toFixed(1)} t/s
                </div>
                <div className="flex items-center flex-wrap gap-x-3 gap-y-0.5 text-[11px] font-mono text-[#7c879c]">
                  {displayRun.bestOption.initialPrompt !== undefined && (
                    <span>
                      1st: {displayRun.bestOption.initialPrompt.toFixed(0)} t/s
                    </span>
                  )}
                  {displayRun.bestOption.promptMin !== undefined &&
                    displayRun.bestOption.promptMax !== undefined && (
                      <span>
                        range: {displayRun.bestOption.promptMin.toFixed(0)}–
                        {displayRun.bestOption.promptMax.toFixed(0)}
                      </span>
                    )}
                  {displayRun.bestOption.promptStddev !== undefined && (
                    <span>
                      ±{displayRun.bestOption.promptStddev.toFixed(1)}
                    </span>
                  )}
                </div>
              </div>
            </div>
          </section>
        )}

      {/* ── 6. CONTEXT SCALING PANEL ───────────────────────────────────── */}
      {(displayRun?.scalingPoints?.length ||
        companionScalingRun?.scalingPoints?.length) && (
        <section className="rounded-xl border border-[#1e2636] bg-[#101621] p-4 space-y-3">
          {(() => {
            const scalingSrc = displayRun?.scalingPoints?.length
              ? displayRun
              : companionScalingRun!;
            const isCompanion = scalingSrc !== displayRun;
            return (
              <>
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-[#e6ecf5]">
                        Context Depth Scaling
                      </span>
                      {isCompanion && (
                        <span className="text-[10px] text-[#7c879c]">
                          from {formatRelativeTime(scalingSrc.measuredAt)}
                        </span>
                      )}
                    </div>
                    {scalingSrc.draftSummary && (
                      <div className="text-[11px] font-mono text-[#7c879c]">
                        {scalingSrc.draftSummary} ·{" "}
                        {formatCtxShort(scalingSrc.ctx)} ctx
                      </div>
                    )}
                  </div>

                  {!isCompanion && (
                    <button
                      type="button"
                      onClick={handleCopyReport}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#151c28] hover:bg-[#1d2636] border border-[#222c3e] text-[11px] text-[#cfd8e8] transition-colors cursor-pointer"
                    >
                      {reportCopied ? (
                        <Check className="w-3 h-3 text-emerald-400" />
                      ) : (
                        <Copy className="w-3 h-3 text-[#8b95aa]" />
                      )}
                      <span>{reportCopied ? "Copied" : "Copy Report"}</span>
                    </button>
                  )}
                </div>

                <ContextScalingChart
                  points={scalingSrc.scalingPoints!}
                  metric={scalingSrc.scalingMetric ?? "depth"}
                />
              </>
            );
          })()}
        </section>
      )}

      {/* ── 7. COLLAPSIBLE DRAWERS (ENV / HISTORY / RAW OUTPUT) ────────── */}
      {displayRun && (
        <div className="space-y-2.5">
          {/* Drawer A: Test Environment & Telemetry */}
          <div className="rounded-xl border border-[#1e2636] bg-[#0e131d] overflow-hidden">
            <button
              type="button"
              aria-expanded={envOpen}
              onClick={() => setEnvOpen((v) => !v)}
              className="w-full flex items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[#131a27] transition-colors cursor-pointer"
            >
              <div className="flex items-center gap-2 min-w-0">
                <Activity className="w-3.5 h-3.5 text-[#7c879c] shrink-0" />
                <span className="text-xs font-medium text-[#dce4f2]">
                  Test environment &amp; telemetry
                </span>
                <span className="text-[11px] text-[#687389] truncate font-mono">
                  {displayRun.env?.gpuName ||
                    displayRun.env?.cpuName ||
                    displayRun.env?.variant ||
                    variant}
                  {displayRun.env?.durationMs
                    ? ` · ${formatDurationShort(displayRun.env.durationMs)}`
                    : ""}
                </span>
              </div>
              <ChevronRight
                className={`w-4 h-4 text-[#7c879c] shrink-0 transition-transform ${
                  envOpen ? "rotate-90 text-[#f5b038]" : ""
                }`}
              />
            </button>

            {envOpen && (
              <div className="px-4 pb-4 pt-3 border-t border-[#1c2332] grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2 text-[11px]">
                <div className="flex justify-between gap-2">
                  <span className="text-[#6e798f]">Measured</span>
                  <span className="font-mono text-[#cfd8e8]">
                    {new Date(displayRun.measuredAt).toLocaleString()}
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-[#6e798f]">Runtime</span>
                  <span className="font-mono text-[#cfd8e8] truncate">
                    {[
                      displayRun.env?.backend ?? backend,
                      displayRun.env?.variant ?? variant,
                      displayRun.env?.version ?? version,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-[#6e798f]">GPU</span>
                  <span className="font-mono text-[#cfd8e8] truncate">
                    {displayRun.env?.gpuName ??
                      hwBudget.device?.name ??
                      "None / CPU"}
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-[#6e798f]">CPU</span>
                  <span className="font-mono text-[#cfd8e8] truncate">
                    {displayRun.env?.cpuName ?? system?.cpuName ?? "Unknown"}
                    {displayRun.env?.physicalCores
                      ? ` (${displayRun.env.physicalCores}c)`
                      : ""}
                  </span>
                </div>
                {displayRun.env && (
                  <div className="flex justify-between gap-2">
                    <span className="text-[#6e798f]">Workload</span>
                    <span className="font-mono text-[#cfd8e8]">
                      pp {displayRun.env.promptTokens} · tg{" "}
                      {displayRun.env.genTokens} · {displayRun.env.reps} reps
                    </span>
                  </div>
                )}
                {displayRun.env?.durationMs !== undefined && (
                  <div className="flex justify-between gap-2">
                    <span className="text-[#6e798f]">Duration</span>
                    <span className="font-mono text-[#cfd8e8]">
                      {formatDurationShort(displayRun.env.durationMs)}
                    </span>
                  </div>
                )}
                {displayRun.telemetry?.peakVramMb != null && (
                  <div className="flex justify-between gap-2">
                    <span className="text-[#6e798f]">Peak VRAM</span>
                    <span className="font-mono text-[#cfd8e8]">
                      {(displayRun.telemetry.peakVramMb / 1024).toFixed(2)} GB
                      {displayRun.telemetry.vramTotalMb
                        ? ` / ${(displayRun.telemetry.vramTotalMb / 1024).toFixed(1)} GB`
                        : ""}
                    </span>
                  </div>
                )}
                {(displayRun.telemetry?.peakGpuUtilPct != null ||
                  displayRun.telemetry?.peakGpuTempC != null) && (
                  <div className="flex justify-between gap-2">
                    <span className="text-[#6e798f]">Peak GPU Load / Temp</span>
                    <span className="font-mono text-[#cfd8e8]">
                      {[
                        displayRun.telemetry.peakGpuUtilPct != null
                          ? `${Math.round(displayRun.telemetry.peakGpuUtilPct)}%`
                          : null,
                        displayRun.telemetry.peakGpuTempC != null
                          ? `${Math.round(displayRun.telemetry.peakGpuTempC)}°C`
                          : null,
                        displayRun.telemetry.peakGpuPowerW != null
                          ? `${Math.round(displayRun.telemetry.peakGpuPowerW)}W`
                          : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  </div>
                )}
                {displayRun.telemetry?.peakRamUsedBytes != null && (
                  <div className="flex justify-between gap-2">
                    <span className="text-[#6e798f]">Peak System RAM</span>
                    <span className="font-mono text-[#cfd8e8]">
                      {formatBytes(displayRun.telemetry.peakRamUsedBytes)}
                      {displayRun.telemetry.ramTotalBytes
                        ? ` / ${formatBytes(displayRun.telemetry.ramTotalBytes)}`
                        : ""}
                    </span>
                  </div>
                )}
                {displayRun.env?.gpuDriver && (
                  <div className="flex justify-between gap-2">
                    <span className="text-[#6e798f]">Driver / CUDA</span>
                    <span className="font-mono text-[#cfd8e8]">
                      {displayRun.env.gpuDriver}
                      {displayRun.env.cudaVersion
                        ? ` · CUDA ${displayRun.env.cudaVersion}`
                        : ""}
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Drawer B: Run History */}
          {history.length > 0 && (
            <div className="rounded-xl border border-[#1e2636] bg-[#0e131d] overflow-hidden">
              <button
                type="button"
                aria-expanded={historyOpen}
                onClick={() => setHistoryOpen((v) => !v)}
                className="w-full flex items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[#131a27] transition-colors cursor-pointer"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <History className="w-3.5 h-3.5 text-[#7c879c] shrink-0" />
                  <span className="text-xs font-medium text-[#dce4f2]">
                    Run history
                  </span>
                  <span className="px-1.5 py-0.2 rounded bg-[#18202e] border border-[#243047] text-[10px] font-mono text-[#9aa4b8]">
                    {history.length} saved
                  </span>
                </div>
                <ChevronRight
                  className={`w-4 h-4 text-[#7c879c] shrink-0 transition-transform ${
                    historyOpen ? "rotate-90 text-[#f5b038]" : ""
                  }`}
                />
              </button>

              {historyOpen && (
                <div className="px-3 pb-3 pt-2 border-t border-[#1c2332] space-y-1">
                  {history.map((item) => {
                    const isSelected =
                      displayRun.runId && item.runId === displayRun.runId;
                    const itemPrompt = getBenchmarkBestPrompt(item);
                    return (
                      <div
                        key={item.runId ?? item.measuredAt}
                        className={`flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg border text-[11px] transition-colors ${
                          isSelected
                            ? "bg-[#1d273b] border-[#384c70] text-[#f3f6fb]"
                            : "bg-[#101621] border-transparent hover:border-[#222c3e] hover:bg-[#141c2a] text-[#aeb8cb]"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() =>
                            setSelectedHistoryId(item.runId ?? null)
                          }
                          className="flex-1 flex items-center justify-between gap-3 min-w-0 text-left cursor-pointer"
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <span
                              className={`px-1.5 py-0.2 rounded border text-[10px] font-medium shrink-0 ${modeBadgeClass(item.mode)}`}
                            >
                              {modeBadgeLabel(item.mode)}
                            </span>
                            <span className="font-mono text-[#cfd8e8] truncate">
                              {item.env?.variant || variant}
                              {item.env?.version ? ` ${item.env.version}` : ""}
                            </span>
                            <span className="text-[#687389] font-mono hidden sm:inline">
                              {formatCtxShort(item.ctx)} ctx
                            </span>
                            <span className="text-[#687389] truncate">
                              {formatRelativeTime(item.measuredAt)}
                            </span>
                          </div>

                          <div className="flex items-center gap-3 font-mono shrink-0">
                            <span className="text-[#f3f6fb] font-medium">
                              {item.bestDecode.toFixed(1)} t/s
                            </span>
                            {itemPrompt > 0 && (
                              <span className="text-[#7c879c] hidden sm:inline">
                                pp {itemPrompt.toFixed(0)}
                              </span>
                            )}
                          </div>
                        </button>

                        {item.runId && (
                          <button
                            type="button"
                            onClick={() => handleDeleteHistory(item.runId)}
                            title="Delete run from history"
                            aria-label="Delete run from history"
                            className="p-1 rounded text-[#687389] hover:text-rose-300 hover:bg-rose-500/15 transition-colors cursor-pointer shrink-0"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Drawer C: Commands & Raw Output */}
          {displayRun.commands && displayRun.commands.length > 0 && (
            <div className="rounded-xl border border-[#1e2636] bg-[#0e131d] overflow-hidden">
              <button
                type="button"
                aria-expanded={rawOpen}
                onClick={() => setRawOpen((v) => !v)}
                className="w-full flex items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[#131a27] transition-colors cursor-pointer"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <Terminal className="w-3.5 h-3.5 text-[#7c879c] shrink-0" />
                  <span className="text-xs font-medium text-[#dce4f2]">
                    Commands &amp; raw output
                  </span>
                  <span className="text-[11px] text-[#687389] font-mono">
                    {displayRun.commands.length} trial
                    {displayRun.commands.length === 1 ? "" : "s"}
                  </span>
                </div>
                <ChevronRight
                  className={`w-4 h-4 text-[#7c879c] shrink-0 transition-transform ${
                    rawOpen ? "rotate-90 text-[#f5b038]" : ""
                  }`}
                />
              </button>

              {rawOpen && (
                <div className="px-4 pb-4 pt-3 border-t border-[#1c2332] space-y-3">
                  {displayRun.commands.map((cmd, idx) => (
                    <div
                      key={`${cmd.label}-${idx}`}
                      className="rounded-lg bg-[#0b0f17] border border-[#1a2232] p-3 space-y-2"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-medium text-[#cfd8e8]">
                          {cmd.label}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            navigator.clipboard.writeText(cmd.command);
                            setCopiedCmdIdx(idx);
                            setTimeout(() => setCopiedCmdIdx(null), 1500);
                          }}
                          className="inline-flex items-center gap-1 text-[10px] text-[#8b95aa] hover:text-[#f3f6fb] cursor-pointer"
                        >
                          {copiedCmdIdx === idx ? (
                            <Check className="w-3 h-3 text-emerald-400" />
                          ) : (
                            <Copy className="w-3 h-3" />
                          )}
                          <span>{copiedCmdIdx === idx ? "Copied" : "Copy"}</span>
                        </button>
                      </div>
                      <pre className="text-[10.5px] font-mono text-[#f5b038]/90 whitespace-pre-wrap break-all leading-relaxed">
                        {cmd.command}
                      </pre>
                      {cmd.error && (
                        <pre className="text-[10.5px] font-mono text-rose-300/90 whitespace-pre-wrap break-words bg-rose-500/8 border border-rose-500/20 rounded p-2">
                          {cmd.error}
                        </pre>
                      )}
                      {cmd.rawOutput && (
                        <pre className="text-[10px] font-mono text-[#7c879c] whitespace-pre-wrap break-all max-h-28 overflow-y-auto bg-[#090c13] rounded p-2 border border-[#151c29]">
                          {cmd.rawOutput}
                        </pre>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
