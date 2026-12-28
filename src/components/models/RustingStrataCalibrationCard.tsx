import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FolderOpen,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../../api";
import { ConfirmDialog } from "../ConfirmDialog";
import { Select } from "../Select";
import {
  clearCalibrationError,
  startStrataCalibration,
  stopStrataCalibration,
  useStrataCalibrationRunner,
} from "../../lib/advisor/strataCalibrationRunner";
import type {
  KvCachePreset,
  LocalModel,
  RustingStrataCalibrationInfo,
  RustingStrataOptions,
} from "../../types";

interface RustingStrataCalibrationCardProps {
  model: LocalModel;
  variant: string;
  effectiveCtx: number;
  kvCache: "" | KvCachePreset;
  draftStrata: RustingStrataOptions | null;
  benchmarkBusy: boolean;
  insufficientRam: boolean;
}

type CalibTaskPreset = "prose" | "coding" | "both";

function formatElapsed(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function formatDurationShort(ms?: number | null): string {
  if (!ms || ms <= 0) return "";
  const secs = ms / 1000;
  if (secs < 60) return `${secs.toFixed(1)}s`;
  const m = Math.floor(secs / 60);
  const s = Math.round(secs % 60);
  return `${m}m ${s}s`;
}

export const RustingStrataCalibrationCard: React.FC<
  RustingStrataCalibrationCardProps
> = ({
  model,
  variant,
  effectiveCtx,
  kvCache,
  draftStrata,
  benchmarkBusy,
  insufficientRam,
}) => {
  const runner = useStrataCalibrationRunner();
  const [info, setInfo] = useState<RustingStrataCalibrationInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [samples, setSamples] = useState<string>("24");
  const [minutes, setMinutes] = useState<string>("15");
  const [taskPreset, setTaskPreset] = useState<CalibTaskPreset>("prose");
  const [confirmReset, setConfirmReset] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [nowTick, setNowTick] = useState(() => Date.now());

  const gpuBackend = draftStrata?.gpuBackend ?? null;
  const activeRun = runner.activeRun;
  const isThisModelCalibrating = activeRun?.modelId === model.id;
  const anyCalibrating = activeRun !== null;
  const errorText = runner.errorsByModel[model.id] ?? "";

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .rustingstrataGetCalibration(model.id, gpuBackend)
      .then((res) => {
        if (!cancelled) setInfo(res);
      })
      .catch(() => {
        if (!cancelled) setInfo(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [model.id, gpuBackend, runner.revision]);

  useEffect(() => {
    if (!activeRun) return;
    setNowTick(Date.now());
    const id = setInterval(() => setNowTick(Date.now()), 500);
    return () => clearInterval(id);
  }, [activeRun]);

  const handleCalibrate = () => {
    const tasks =
      taskPreset === "both" ? ["prose", "coding"] : [taskPreset];
    void startStrataCalibration(model.name, {
      modelId: model.id,
      variant,
      ctx: effectiveCtx,
      kv: kvCache || "f16",
      gpuBackend,
      vramMarginMb: draftStrata?.vramMarginMb ?? null,
      pleRows: draftStrata?.pleRows ?? null,
      arena: draftStrata?.arena ?? null,
      samples: Number(samples) || 24,
      minutes: Number(minutes) || 15,
      tasks,
    });
  };

  const handleDelete = async () => {
    setResetting(true);
    try {
      const next = await api.rustingstrataDeleteCalibration(
        model.id,
        gpuBackend,
      );
      setInfo(next);
      setConfirmReset(false);
    } catch {
      setConfirmReset(false);
    } finally {
      setResetting(false);
    }
  };

  const isCalibrated = Boolean(info?.exists && !info.staleSize);
  const isStale = Boolean(info?.exists && info.staleSize);
  const controlsDisabled = anyCalibrating || benchmarkBusy;

  const knobChips: { label: string; value: string }[] = [];
  if (info?.exists) {
    if (info.chunk != null) {
      knobChips.push({ label: "Chunk", value: String(info.chunk) });
    }
    if (info.mtp != null) {
      knobChips.push({ label: "MTP", value: String(info.mtp) });
    }
    if (info.shortThreshold != null) {
      knobChips.push({ label: "Short", value: String(info.shortThreshold) });
    }
    if (info.threads != null) {
      knobChips.push({ label: "Threads", value: String(info.threads) });
    }
    if (info.avxVnni != null) {
      knobChips.push({
        label: "AVX-VNNI",
        value: info.avxVnni === 1 ? "on" : "off",
      });
    }
  }

  const hasExplicitMtpOverride = draftStrata?.mtpDrafts != null;

  return (
    <section className="rounded-xl border border-[#222c3e] bg-[#101621] p-4 space-y-3">
      {/* Header row */}
      <div className="flex items-start justify-between gap-3 flex-wrap">
        <div className="space-y-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <Sparkles className="w-3.5 h-3.5 text-[#f5b038] shrink-0" />
            <h3 className="text-xs font-semibold text-[#f3f6fb]">
              Engine Auto-Calibration
            </h3>
            {loading ? (
              <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-[#18202e] text-[#8b95aa] border border-[#253046]">
                Checking…
              </span>
            ) : isCalibrated ? (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-emerald-500/12 text-emerald-300 border border-emerald-500/25">
                <CheckCircle2 className="w-2.5 h-2.5" />
                Calibrated ({info?.backend?.toUpperCase()})
              </span>
            ) : isStale ? (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-amber-500/12 text-amber-300 border border-amber-500/25">
                <AlertTriangle className="w-2.5 h-2.5" />
                Model size changed — re-calibrate
              </span>
            ) : (
              <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-[#18202e] text-[#8b95aa] border border-[#253046]">
                Not calibrated
              </span>
            )}
          </div>
          <p className="text-[11px] text-[#7c879c] leading-relaxed">
            Runs{" "}
            <span className="font-mono text-[#aeb8cb]">
              rustingstrata calibrate
            </span>{" "}
            once for this model &amp; GPU to tune prefill chunk, MTP drafts,
            short-prompt threshold, threads, and AVX-VNNI. RustingStrata loads
            the saved profile automatically on every start.
          </p>
        </div>

        {/* Action buttons */}
        <div className="flex items-center gap-2 shrink-0">
          {info?.exists && !isThisModelCalibrating && (
            <>
              <button
                type="button"
                title="Reveal calibration JSON in Explorer"
                onClick={() => void api.openInExplorer(info.path)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#161e2c] hover:bg-[#1e283b] border border-[#253147] text-[11px] font-medium text-[#cfd8e8] transition-colors cursor-pointer"
              >
                <FolderOpen className="w-3 h-3 text-[#8b95aa]" />
                <span>File</span>
              </button>
              <button
                type="button"
                disabled={controlsDisabled}
                title="Delete calibration file and return to RustingStrata defaults"
                onClick={() => setConfirmReset(true)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#161e2c] hover:bg-rose-500/15 border border-[#253147] hover:border-rose-500/35 text-[11px] font-medium text-[#9aa4b8] hover:text-rose-300 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <Trash2 className="w-3 h-3" />
                <span>Reset</span>
              </button>
            </>
          )}

          {isThisModelCalibrating ? (
            <button
              type="button"
              disabled={activeRun.cancelling}
              onClick={stopStrataCalibration}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-xs font-semibold text-rose-300 transition-colors cursor-pointer disabled:opacity-50"
            >
              <Square className="w-3 h-3 fill-current" />
              <span>{activeRun.cancelling ? "Stopping…" : "Stop"}</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={controlsDisabled || insufficientRam}
              onClick={handleCalibrate}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                isCalibrated
                  ? "bg-[#1a2230] hover:bg-[#232e42] border border-[#2c3952] text-[#e6ecf5]"
                  : "bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14]"
              }`}
            >
              {anyCalibrating ? (
                <RefreshCw className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <SlidersHorizontal className="w-3.5 h-3.5" />
              )}
              <span>{isCalibrated ? "Re-calibrate" : "Calibrate Model"}</span>
            </button>
          )}
        </div>
      </div>

      {/* Inline Calibration Parameters */}
      <div className="flex items-center flex-wrap gap-2.5 pt-0.5">
        <Select
          size="sm"
          prefix="Samples"
          className="w-36"
          aria-label="Calibration samples"
          disabled={controlsDisabled}
          value={samples}
          onChange={setSamples}
          options={[
            { value: "12", label: "12 (faster)" },
            { value: "24", label: "24 (default)" },
            { value: "32", label: "32 (thorough)" },
          ]}
        />
        <Select
          size="sm"
          prefix="Limit"
          className="w-36"
          aria-label="Calibration time limit"
          disabled={controlsDisabled}
          value={minutes}
          onChange={setMinutes}
          options={[
            { value: "5", label: "5 min" },
            { value: "15", label: "15 min" },
            { value: "30", label: "30 min" },
          ]}
        />
        <Select
          size="sm"
          prefix="Task"
          className="w-40"
          aria-label="Calibration workload task"
          disabled={controlsDisabled}
          value={taskPreset}
          onChange={(v) => setTaskPreset(v as CalibTaskPreset)}
          options={[
            { value: "prose", label: "Prose (default)" },
            { value: "coding", label: "Coding" },
            { value: "both", label: "Prose + Coding" },
          ]}
        />
        <span className="text-[11px] text-[#687389] font-mono">
          ctx {effectiveCtx.toLocaleString()} · kv{" "}
          {(kvCache || "f16").replace("_0", "")}
        </span>
      </div>

      {/* Live running banner */}
      {isThisModelCalibrating && activeRun && (
        <div className="rounded-lg border border-[#f5a623]/30 bg-[#17130d] px-3.5 py-2.5 space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-2 text-[#f5b038] font-medium">
              <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
              <span>
                Calibrating ({activeRun.samples} samples, {activeRun.minutes}m
                cap)…
              </span>
            </div>
            <span className="font-mono text-[#c9b48a]">
              {formatElapsed(nowTick - activeRun.startedAt)}
            </span>
          </div>
          <div className="text-[11px] font-mono text-[#aeb8cb] truncate">
            {activeRun.lastLine}
          </div>
        </div>
      )}

      {/* Another model calibrating notice */}
      {anyCalibrating && !isThisModelCalibrating && activeRun && (
        <div className="rounded-lg border border-[#243047] bg-[#131926] px-3 py-2 text-[11px] text-[#9aa4b8]">
          Calibration is currently running for{" "}
          <span className="font-medium text-[#e6ecf5]">
            {activeRun.modelName}
          </span>
          . Stop or wait for it to finish before calibrating this model.
        </div>
      )}

      {/* Error banner */}
      {errorText && (
        <div className="flex items-start justify-between gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-200">
          <div className="flex items-start gap-2 min-w-0">
            <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
            <span className="break-words">{errorText}</span>
          </div>
          <button
            type="button"
            onClick={() => clearCalibrationError(model.id)}
            className="text-rose-300/70 hover:text-rose-200 cursor-pointer shrink-0"
            aria-label="Dismiss error"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Saved Calibration Summary */}
      {info?.exists && !isThisModelCalibrating && (
        <div className="rounded-lg border border-[#1c2536] bg-[#0c1018] px-3.5 py-2.5 space-y-2">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center flex-wrap gap-1.5">
              {knobChips.length > 0 ? (
                knobChips.map((chip) => (
                  <span
                    key={chip.label}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#141b28] border border-[#222d42] text-[11px]"
                  >
                    <span className="text-[#7c879c]">{chip.label}</span>
                    <span className="font-mono font-medium text-[#e6ecf5]">
                      {chip.value}
                    </span>
                  </span>
                ))
              ) : (
                <span className="text-[11px] text-[#8b95aa]">
                  Profile recorded (no tunable knobs for this architecture)
                </span>
              )}
            </div>

            {(info.decodeTokS != null || info.prefillTokS != null) && (
              <div className="flex items-center gap-3 text-[11px] font-mono">
                {info.prefillTokS != null && (
                  <span className="text-[#9aa4b8]">
                    PP{" "}
                    <span className="text-[#e6ecf5]">
                      {info.prefillTokS.toFixed(0)} t/s
                    </span>
                  </span>
                )}
                {info.decodeTokS != null && (
                  <span className="text-[#9aa4b8]">
                    TG{" "}
                    <span className="text-emerald-300">
                      {info.decodeTokS.toFixed(1)} t/s
                    </span>
                  </span>
                )}
                {info.score != null && (
                  <span className="text-[#f5b038]">
                    {info.score.toFixed(2)}×
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="flex items-center justify-between gap-2 flex-wrap text-[10px] text-[#687389] font-mono">
            <span className="truncate">
              {info.gpu || "GPU"}
              {info.samplesUsed != null ? ` · ${info.samplesUsed} samples` : ""}
              {info.elapsedMs ? ` · ${formatDurationShort(info.elapsedMs)}` : ""}
            </span>
            {hasExplicitMtpOverride && (
              <span className="text-amber-300 font-sans">
                Explicit MTP override in Configuration takes precedence over
                calibrated MTP.
              </span>
            )}
          </div>
        </div>
      )}

      <ConfirmDialog
        open={confirmReset}
        title="Reset RustingStrata calibration?"
        description={`This deletes ${info?.path ?? "the saved calibration file"} so RustingStrata returns to its built-in defaults for ${model.name}.`}
        confirmLabel="Delete Calibration"
        destructive
        busy={resetting}
        onCancel={() => setConfirmReset(false)}
        onConfirm={() => void handleDelete()}
      />
    </section>
  );
};
