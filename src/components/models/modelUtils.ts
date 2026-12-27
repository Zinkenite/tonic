import { getTotalVramBytes } from "../../lib/advisor/memory";
import {
  formatBytes,
  type ConcurrencyMode,
  type LocalModel,
  type SystemSnapshot,
} from "../../types";

export type FitTone = "emerald" | "amber" | "sky" | "rose";

export const FIT_BADGE_CLASSES: Record<FitTone, string> = {
  emerald: "bg-emerald-500/10 text-emerald-300 border-emerald-500/25",
  amber: "bg-amber-500/12 text-amber-300 border-amber-500/25",
  sky: "bg-sky-500/12 text-sky-300 border-sky-500/25",
  rose: "bg-rose-500/12 text-rose-300 border-rose-500/25",
};

export const FIT_DOT_CLASSES: Record<FitTone, string> = {
  emerald: "bg-emerald-400",
  amber: "bg-amber-400",
  sky: "bg-sky-400",
  rose: "bg-rose-400",
};

export const GLOBAL_MODE_LABELS: Record<ConcurrencyMode, string> = {
  single: "Single Model",
  byTask: "1 per Task",
  concurrent: "Multi-Model",
};

export function getFitAssessment(
  sizeBytes: number,
  system: SystemSnapshot | null,
  coexistingRunningBytes = 0,
  opts?: { precomputedTotalBytes?: number; detailSuffix?: string },
): {
  label: string;
  tone: FitTone;
  title: string;
} | null {
  if (!sizeBytes || sizeBytes <= 0 || !system) return null;
  const estNeed = opts?.precomputedTotalBytes ?? sizeBytes * 1.15;
  const estCombined = estNeed + coexistingRunningBytes;
  const totalVramBytes = getTotalVramBytes(system);
  const totalVramGb = (totalVramBytes / (1024 * 1024 * 1024)).toFixed(1);
  const gpuLabel =
    system.gpus.length > 1
      ? `${totalVramGb} GB total GPU VRAM`
      : `${totalVramGb} GB GPU VRAM`;
  const ramBytes = system.ramTotalBytes;
  const suffix = opts?.detailSuffix ? ` (${opts.detailSuffix})` : "";

  if (
    coexistingRunningBytes > 0 &&
    totalVramBytes > 0 &&
    estNeed <= totalVramBytes &&
    estCombined > totalVramBytes
  ) {
    return {
      label: "Tight VRAM (Multi)",
      tone: "amber",
      title: `Fits alone (~${formatBytes(estNeed)}${suffix}), but ~${formatBytes(estCombined)} combined with currently loaded co-existing models exceeds ${gpuLabel}`,
    };
  }

  if (totalVramBytes > 0 && estNeed <= totalVramBytes) {
    return {
      label: "Fits VRAM",
      tone: "emerald",
      title:
        coexistingRunningBytes > 0
          ? `Estimated ~${formatBytes(estCombined)} combined with loaded models fits in ${gpuLabel}`
          : `Estimated ~${formatBytes(estNeed)}${suffix} fits in ${gpuLabel}`,
    };
  }
  if (totalVramBytes > 0 && ramBytes > 0 && estNeed <= ramBytes) {
    return {
      label: "Partial Offload",
      tone: "amber",
      title: `Estimated ~${formatBytes(estNeed)}${suffix} exceeds ${gpuLabel}, fits in ${formatBytes(ramBytes)} system RAM`,
    };
  }
  if (totalVramBytes === 0 && ramBytes > 0 && estNeed <= ramBytes) {
    return {
      label: "Fits RAM",
      tone: "sky",
      title: `Estimated ~${formatBytes(estNeed)}${suffix} fits in ${formatBytes(ramBytes)} system RAM`,
    };
  }
  if (ramBytes > 0 && estNeed > ramBytes) {
    return {
      label: "Exceeds RAM",
      tone: "rose",
      title: `Estimated ~${formatBytes(estNeed)}${suffix} exceeds ${formatBytes(ramBytes)} system RAM`,
    };
  }
  return null;
}

export function getEffectiveGroup(
  model: LocalModel,
  globalMode: ConcurrencyMode,
): { name: string; swap: boolean; exclusive: boolean; persistent: boolean } {
  if (model.concurrency === "coexist") {
    return { name: "pinned", swap: false, exclusive: false, persistent: true };
  }
  if (model.concurrency === "exclusive") {
    return {
      name: "exclusive",
      swap: true,
      exclusive: true,
      persistent: false,
    };
  }
  if (globalMode === "concurrent") {
    return {
      name: "concurrent",
      swap: false,
      exclusive: false,
      persistent: false,
    };
  }
  if (globalMode === "byTask") {
    const bucket =
      model.task === "chat" || model.task === "vision"
        ? "chat"
        : model.task === "embed" ||
            model.task === "tts" ||
            model.task === "stt" ||
            model.task === "audio" ||
            model.task === "image"
          ? model.task
          : "other";
    return {
      name: bucket,
      swap: bucket !== "embed",
      exclusive: false,
      persistent: false,
    };
  }
  return { name: "default", swap: true, exclusive: true, persistent: false };
}

export function modelsWillCoexist(
  incoming: LocalModel,
  running: LocalModel,
  globalMode: ConcurrencyMode,
): boolean {
  const inc = getEffectiveGroup(incoming, globalMode);
  const run = getEffectiveGroup(running, globalMode);
  if (run.persistent) return true;
  if (inc.name === run.name) return !inc.swap;
  return !inc.exclusive;
}

export function formatCtxShort(ctx: number): string {
  if (ctx >= 1024 && ctx % 1024 === 0) return `${ctx / 1024}K`;
  return ctx.toLocaleString();
}
