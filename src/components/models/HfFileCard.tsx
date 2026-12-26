import React from "react";
import { CheckCircle2, Download, Lock, Sparkles, X } from "lucide-react";
import {
  formatBytes,
  formatEta,
  formatSpeed,
  type LocalModel,
  type TrackedDownload,
} from "../../types";
import { FIT_BADGE_CLASSES, type FitTone } from "./modelUtils";

export interface HfFileCardProps {
  title: string;
  fullName: string;
  sizeBytes: number;
  quantization?: string | null;
  partCount?: number;
  activePartIndex?: number;
  incomplete?: boolean;
  highlighted?: boolean;
  highlightBadge?: string | null;
  secondaryBadge?: string | null;
  fit?: {
    label: string;
    tone: FitTone;
    title: string;
    estimated?: boolean;
  } | null;
  liveWarning?: {
    label: string;
    tone: "amber" | "rose";
  } | null;
  activeDownload?: TrackedDownload | null;
  starting?: boolean;
  downloadBlocked?: boolean;
  installedModel?: LocalModel | null;
  onOpenInstalled: (model: LocalModel) => void;
  onDownload: () => void;
  onCancel: (downloadId: string) => void;
}

export const HfFileCard: React.FC<HfFileCardProps> = ({
  title,
  fullName,
  sizeBytes,
  quantization,
  partCount = 1,
  activePartIndex,
  incomplete = false,
  highlighted = false,
  highlightBadge,
  secondaryBadge,
  fit,
  liveWarning,
  activeDownload,
  starting = false,
  downloadBlocked = false,
  installedModel,
  onOpenInstalled,
  onDownload,
  onCancel,
}) => {
  const isBusy = Boolean(
    activeDownload &&
      (activeDownload.status === "downloading" ||
        activeDownload.status === "extracting"),
  );
  const isExtracting = activeDownload?.status === "extracting";
  const pct =
    activeDownload && activeDownload.totalBytes > 0
      ? Math.min(
          100,
          Math.round(
            (activeDownload.downloadedBytes / activeDownload.totalBytes) * 100,
          ),
        )
      : 0;
  const speed = formatSpeed(activeDownload?.speedBps);
  const eta = formatEta(activeDownload?.etaSecs);

  return (
    <div
      className={`rounded-xl border p-3.5 transition-colors flex flex-col gap-2.5 ${
        highlighted
          ? "bg-[#151e2e] border-[#33486b]"
          : "bg-[#131822] border-[#1e2636] hover:border-[#2a354b]"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-1.5">
          {/* Top line: filename + quant + recommended pill */}
          <div className="flex items-center gap-2 flex-wrap">
            <span
              className="text-xs font-mono font-medium text-[#f3f6fb] truncate max-w-full"
              title={fullName}
            >
              {title}
            </span>
            {quantization && (
              <span className="text-[10px] font-mono font-medium px-1.5 py-0.5 rounded bg-[#1c2433] border border-[#29344a] text-[#cfd8e8] shrink-0">
                {quantization}
              </span>
            )}
            {highlightBadge && (
              <span className="inline-flex items-center gap-1 text-[10px] font-medium px-1.5 py-0.5 rounded bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30 shrink-0">
                <Sparkles className="w-2.5 h-2.5" />
                <span>{highlightBadge}</span>
              </span>
            )}
            {secondaryBadge && (
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#171e2b] text-[#9aa4b8] border border-[#263145] shrink-0">
                {secondaryBadge}
              </span>
            )}
          </div>

          {/* Second line: size + compact estimate badge (details live in hover tooltip) */}
          <div className="flex items-center flex-wrap gap-x-2.5 gap-y-1 text-[11px] text-[#8b95aa]">
            <span className="font-mono text-[#aeb8cb]">
              {sizeBytes > 0 ? formatBytes(sizeBytes) : "Size unknown"}
            </span>
            {partCount > 1 && (
              <span className="text-[#7c879c] font-mono">
                {partCount} parts
              </span>
            )}
            {incomplete ? (
              <span className="text-[10px] px-1.5 py-0.5 rounded border bg-rose-500/12 text-rose-300 border-rose-500/25">
                Incomplete split set
              </span>
            ) : fit ? (
              <span
                title={fit.title}
                className={`inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded border font-medium cursor-help ${FIT_BADGE_CLASSES[fit.tone]}`}
              >
                {fit.estimated && (
                  <Sparkles className="w-2.5 h-2.5 shrink-0 opacity-85" />
                )}
                <span>{fit.label}</span>
              </span>
            ) : null}
            {liveWarning && (
              <span
                className={
                  liveWarning.tone === "rose"
                    ? "text-rose-300/90"
                    : "text-amber-300/90"
                }
              >
                {liveWarning.label}
              </span>
            )}
          </div>
        </div>

        {/* Right Action Button */}
        <div className="shrink-0">
          {isBusy && activeDownload ? (
            isExtracting ? (
              <span className="inline-flex items-center px-3 py-1.5 rounded-lg bg-[#261e12] border border-[#f5a623]/30 text-xs font-medium text-[#f5b038]">
                Extracting… {pct}%
              </span>
            ) : (
              <button
                type="button"
                onClick={() => onCancel(activeDownload.id)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-xs font-medium text-rose-300 transition-colors cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                <span>Cancel ({pct}%)</span>
              </button>
            )
          ) : installedModel ? (
            <button
              type="button"
              onClick={() => onOpenInstalled(installedModel)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500/12 hover:bg-emerald-500/20 border border-emerald-500/30 text-xs font-medium text-emerald-300 transition-colors cursor-pointer"
              title="Already downloaded — inspect in Library"
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              <span>In Library</span>
            </button>
          ) : downloadBlocked ? (
            <span
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#161c27] border border-[#253045] text-xs font-medium text-[#7c879c] cursor-not-allowed"
              title="Accept the license on Hugging Face and add an HF token in Settings to download"
            >
              <Lock className="w-3.5 h-3.5 text-amber-400/80" />
              <span>Gated</span>
            </span>
          ) : (
            <button
              type="button"
              disabled={starting || incomplete}
              onClick={onDownload}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{starting ? "Starting…" : "Download"}</span>
            </button>
          )}
        </div>
      </div>

      {/* Unified Progress Bar + Transfer Speed + ETA */}
      {isBusy && activeDownload && (
        <div className="space-y-1">
          <div className="h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
            <div
              className="h-full bg-[#f5a623] transition-all"
              style={{ width: `${pct}%` }}
            />
          </div>
          <div className="flex items-center justify-between gap-2 text-[10px] text-[#808ba0] font-mono">
            <span>
              {partCount > 1 && activePartIndex !== undefined
                ? `Part ${activePartIndex + 1}/${partCount} · `
                : ""}
              {isExtracting ? (
                `Extracting archive… ${pct}%`
              ) : (
                <>
                  {pct}%{speed ? ` · ${speed}` : ""}
                  {eta ? ` · ${eta}` : ""}
                </>
              )}
            </span>
            <span>
              {formatBytes(activeDownload.downloadedBytes)} /{" "}
              {formatBytes(activeDownload.totalBytes)}
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
