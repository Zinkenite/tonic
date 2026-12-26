import { useState } from "react";
import { Select } from "./Select";
import { HfFileCard } from "./models/HfFileCard";
import { formatCtxShort } from "./models/modelUtils";
import {
  recommend,
  type Options,
  type Preference,
} from "../lib/advisor/browser";
import {
  formatBytes,
  type HfModelDetail,
  type LocalModel,
  type SystemSnapshot,
  type TrackedDownload,
} from "../types";

type Props = {
  detail: HfModelDetail;
  system: SystemSnapshot | null;
  options: Options;
  change: (o: Options) => void;
  downloads: Record<string, TrackedDownload>;
  local: Map<string, LocalModel>;
  open: (model: LocalModel) => void;
  download: (
    repo: string,
    file: string,
    size: number,
    propagate?: boolean,
  ) => Promise<void>;
  cancel: (id: string) => void;
};

export function BrowserAdvisor({
  detail,
  system,
  options,
  change,
  downloads,
  local,
  open,
  download,
  cancel,
}: Props) {
  const { rows, best } = recommend(detail, system, options, local);
  const [startingKeys, setStartingKeys] = useState<Set<string>>(new Set());
  const vision = detail.files.some((f) => f.fileRole === "mmproj");

  const startVariant = async (
    key: string,
    parts: { rfilename: string; size: number }[],
  ) => {
    setStartingKeys((prev) => new Set(prev).add(key));
    try {
      for (const p of parts) {
        await download(detail.id, p.rfilename, p.size, true);
      }
    } catch {
      /* The application reports failures and cancellations. Stop the remaining parts. */
    } finally {
      setStartingKeys((prev) => {
        const next = new Set(prev);
        next.delete(key);
        return next;
      });
    }
  };

  return (
    <section className="space-y-3">
      {/* Compact Recommendation Controls */}
      <div className="rounded-xl bg-[#101621] border border-[#1e2636] p-3 space-y-2">
        <div className="flex items-center flex-wrap gap-2">
          <Select
            size="sm"
            className="w-32"
            aria-label="Recommendation priority"
            value={options.preference}
            options={["Balanced", "Fastest", "Quality"].map((value) => ({
              value,
              label: value,
            }))}
            onChange={(v) => change({ ...options, preference: v as Preference })}
          />
          <Select
            size="sm"
            className="w-32"
            aria-label="Target context size"
            value={String(options.ctx)}
            options={[2, 4, 8, 16, 32, 64, 128].map((k) => ({
              value: String(k * 1024),
              label: `${k}K context`,
            }))}
            onChange={(v) => change({ ...options, ctx: Number(v) })}
          />
          {vision && (
            <button
              type="button"
              role="switch"
              aria-checked={options.vision}
              onClick={() => change({ ...options, vision: !options.vision })}
              className="inline-flex items-center gap-2 px-2.5 py-1 rounded-lg bg-[#131822] hover:bg-[#18202e] border border-[#222c3e] text-[11px] text-[#b8c2d4] transition-colors cursor-pointer"
            >
              <span
                className={`w-6 h-3.5 rounded-full p-0.5 flex items-center transition-colors shrink-0 ${
                  options.vision ? "bg-[#f5a623]" : "bg-[#242d3e]"
                }`}
              >
                <span
                  className={`w-2.5 h-2.5 rounded-full bg-white transition-transform ${
                    options.vision ? "translate-x-2.5" : "translate-x-0"
                  }`}
                />
              </span>
              <span>Include vision projector</span>
            </button>
          )}
        </div>

        <p className="text-[11px] leading-relaxed text-[#8b95aa]">
          {best ? (
            <>
              Recommended:{" "}
              <strong className="font-mono text-[#e6ecf5]">
                {best.file.quantization}
              </strong>{" "}
              —{" "}
              {options.preference === "Fastest"
                ? "highest estimated decode speed."
                : options.preference === "Quality"
                  ? "highest fidelity within your hardware tier."
                  : "best balance of fidelity, speed, and headroom."}
            </>
          ) : (
            "No quantization confidently fits this machine at the selected context."
          )}
        </p>
      </div>

      {/* Unified File Cards */}
      <div className="space-y-2">
        {rows
          .slice()
          .sort((a, b) => Number(b === best) - Number(a === best))
          .map((row) => {
            const { file, fit, uncertain, tier } = row;
            const key = file.rfilename;
            const activeIdx = file.parts.findIndex((p) => {
              const d = downloads["model:" + detail.id + "/" + p.rfilename];
              return (
                d && (d.status === "downloading" || d.status === "extracting")
              );
            });
            const active =
              activeIdx >= 0
                ? downloads[
                    "model:" + detail.id + "/" + file.parts[activeIdx].rfilename
                  ]
                : null;
            const installed =
              local.get(key.split("/").pop()!.toLowerCase()) ?? null;
            const winner = best?.file === file;
            const winnerLabel =
              tier === 1
                ? "Best available"
                : uncertain
                  ? "Suggested"
                  : options.preference === "Balanced"
                    ? "Best for your PC"
                    : options.preference === "Quality"
                      ? "Quality pick"
                      : "Fastest";

            // Build a single rich tooltip for the estimated badge (keeping the card row clean)
            const tooltipLines = fit
              ? [
                  `Estimate (~${formatBytes(row.estimatedBytes)} @ ${formatCtxShort(row.effectiveCtx)} ctx)`,
                  fit.title,
                  `Live memory: ${row.availabilityLabel}`,
                  row.calibrated
                    ? "Calibrated from a local benchmark."
                    : "Approximate estimate (auto placement, FP16 KV).",
                  row.projectorBytes > 0
                    ? `Includes ${formatBytes(row.projectorBytes)} vision projector.`
                    : "",
                  ...row.caveats,
                  ...fit.warnings,
                ].filter(Boolean)
              : [];

            // Only show an inline live-pressure warning when current usage contradicts an idle VRAM fit
            const liveWarning =
              fit && !fit.spillsToCpu && row.availability === "offload"
                ? { label: "Offload likely now", tone: "amber" as const }
                : fit && !fit.exceedsRam && row.availability === "low"
                  ? { label: "Low free memory now", tone: "rose" as const }
                  : null;

            return (
              <HfFileCard
                key={key}
                title={key.replace(/-\d{5}-of-\d{5}\.gguf$/i, ".gguf")}
                fullName={key}
                sizeBytes={file.size}
                quantization={file.quantization}
                partCount={file.parts.length}
                activePartIndex={activeIdx >= 0 ? activeIdx : undefined}
                incomplete={file.incomplete}
                highlighted={winner}
                highlightBadge={winner ? winnerLabel : null}
                fit={
                  fit
                    ? {
                        label: fit.label,
                        tone: fit.tone,
                        title: tooltipLines.join("\n"),
                        estimated: true,
                      }
                    : null
                }
                liveWarning={liveWarning}
                activeDownload={active}
                starting={startingKeys.has(key)}
                installedModel={installed}
                onOpenInstalled={open}
                onDownload={() => startVariant(key, file.parts)}
                onCancel={cancel}
              />
            );
          })}
      </div>
    </section>
  );
}
