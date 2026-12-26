import { estimateHardwareProfile } from "./hardware.ts";
export { estimateHardwareProfile } from "./hardware.ts";
import { budget } from "./advisor/memory.ts";
import {
  formatBytes,
  type GgufMemoryMeta,
  type SystemSnapshot,
} from "../types.ts";

export interface HardwareProfile {
  totalVramBytes: number;
  totalRamBytes: number;
  gpuBandwidthGbs: number;
  ramBandwidthGbs: number;
  isUnifiedMemory: boolean;
  supportsFlashAttnHardware: boolean;
  gpuSummary: string;
}

export interface ArchSummary {
  isMoE: boolean;
  architecture: string | null;
  expertCount: number | null;
  expertUsedCount: number | null;
  loopCount: number | null;
  recurrentLayerCount: number | null;
  blockCount: number | null;
  slidingWindow: number | null;
  totalParams: number | null;
  activeParamsPerToken: number | null;
  routedExpertFraction: number;
  kindLabel: string | null; // e.g. "MoE 8/256", "Dense", or null if GGUF header wasn't inspected
  activeLabel: string | null; // e.g. "~3.0B active / 35B" or "30B dense"
  traits: string[]; // e.g. ["Hybrid SSM", "Looped 3×", "SWA 2k"]
}

export type FitTone = "emerald" | "amber" | "sky" | "rose";

export interface HardwareFitEstimate {
  label: string;
  tone: FitTone;
  title: string;
  estimatedTokPerSec: number | null;
  cpuReadGbPerToken: number;
  gpuReadGbPerToken: number;
  spillsToCpu: boolean;
  exceedsRam: boolean;
  isGreatFit: boolean;
  warnings: string[];
}

const GB = 1024 * 1024 * 1024;

export function formatParamCount(
  params: number | null | undefined,
): string | null {
  if (!params || params <= 0) return null;
  if (params >= 1e9) {
    const b = params / 1e9;
    return `${b >= 10 ? b.toFixed(0) : b.toFixed(1)}B`;
  }
  if (params >= 1e6) {
    return `${Math.round(params / 1e6)}M`;
  }
  return `${Math.round(params / 1e3)}K`;
}

export function describeModelArchitecture(
  meta: GgufMemoryMeta | null | undefined,
): ArchSummary | null {
  if (!meta) return null;
  const hasAny =
    Boolean(meta.architecture) ||
    Boolean(meta.blockCount) ||
    Boolean(meta.expertCount) ||
    Boolean(meta.totalParams);
  if (!hasAny) return null;

  const expertCount =
    meta.expertCount && meta.expertCount > 1 ? meta.expertCount : null;
  const expertUsedCount =
    expertCount && meta.expertUsedCount && meta.expertUsedCount > 0
      ? Math.min(meta.expertUsedCount, expertCount)
      : expertCount
        ? Math.min(8, expertCount)
        : null;
  const isMoE = expertCount !== null;
  const loopCount =
    meta.loopCount && meta.loopCount > 1 ? meta.loopCount : null;
  const recurrentLayerCount =
    meta.recurrentLayerCount && meta.recurrentLayerCount > 0
      ? meta.recurrentLayerCount
      : null;
  const slidingWindow =
    meta.slidingWindow && meta.slidingWindow > 0 ? meta.slidingWindow : null;

  const isKnownDense = !isMoE && Boolean(meta.blockCount && meta.blockCount > 0);
  const kindLabel = isMoE
    ? `MoE ${meta.expertUsedCount || "?"}/${expertCount}`
    : isKnownDense
      ? "Dense"
      : null;

  const activeFmt = formatParamCount(meta.activeParamsPerToken);
  const totalFmt = formatParamCount(meta.totalParams);
  let activeLabel: string | null = null;
  if (isMoE && activeFmt && totalFmt) {
    activeLabel = `~${activeFmt} active / ${totalFmt}`;
  } else if (isMoE && activeFmt) {
    activeLabel = `~${activeFmt} active`;
  } else if (isKnownDense && totalFmt) {
    activeLabel = loopCount
      ? `~${activeFmt ?? totalFmt} eff. (${totalFmt})`
      : `${totalFmt} dense`;
  } else if (!isMoE && totalFmt) {
    activeLabel = `${totalFmt} params`;
  }

  const traits: string[] = [];
  if (
    recurrentLayerCount &&
    meta.blockCount &&
    recurrentLayerCount < meta.blockCount
  ) {
    traits.push(`Hybrid SSM (${recurrentLayerCount}/${meta.blockCount})`);
  } else if (recurrentLayerCount) {
    traits.push("SSM / Recurrent");
  }
  if (loopCount) {
    traits.push(`Looped ${loopCount}×`);
  }
  if (slidingWindow) {
    traits.push(
      slidingWindow >= 1024
        ? `SWA ${Math.round(slidingWindow / 1024)}k`
        : `SWA ${slidingWindow}`,
    );
  }

  return {
    isMoE,
    architecture: meta.architecture ?? null,
    expertCount,
    expertUsedCount,
    loopCount,
    recurrentLayerCount,
    blockCount: meta.blockCount ?? null,
    slidingWindow,
    totalParams: meta.totalParams ?? null,
    activeParamsPerToken: meta.activeParamsPerToken ?? null,
    routedExpertFraction: meta.routedExpertFraction ?? (isMoE ? 0.85 : 0.0),
    kindLabel,
    activeLabel,
    traits,
  };
}

export function isCpuHeavyQuant(
  quantization: string | null | undefined,
): boolean {
  if (!quantization) return false;
  return /^(?:IQ[12]|TQ[12]|PTQ[12]|PQ[12]|Q[12])_/i.test(
    quantization.trim(),
  );
}

export function isCustomRuntimeQuant(
  quantization: string | null | undefined,
): boolean {
  if (!quantization) return false;
  return /^(?:PTQ|PQ)[12]_/i.test(quantization.trim());
}

/**
 * Hardware-adaptive fit & speed estimator for any PC (e.g. 8GB VRAM + 64GB RAM vs 24GB VRAM + 16GB RAM).
 */
export function assessModelForHardware(params: {
  sizeBytes: number;
  totalMemoryBytes?: number;
  coexistingRunningBytes?: number;
  quantization?: string | null;
  ggufMeta?: GgufMemoryMeta | null;
  mmprojBytes?: number;
  system: SystemSnapshot | null;
  cpuOnly?: boolean;
  detailSuffix?: string;
  placement?: ReturnType<
    typeof import("./advisor/placement.ts").nativePlacement
  >;
  calibration?: number;
  kvBytes?: number;
}): HardwareFitEstimate | null {
  const {
    sizeBytes,
    totalMemoryBytes,
    coexistingRunningBytes = 0,
    quantization,
    ggufMeta,
    mmprojBytes = 0,
    system,
    detailSuffix,
  } = params;

  if (!sizeBytes || sizeBytes <= 0 || !system) return null;

  const live = budget(system, params.cpuOnly);
  const hw = estimateHardwareProfile({
    ...system,
    gpus: live.device ? [live.device] : [],
  });
  hw.totalVramBytes = live.gpu;
  hw.totalRamBytes = live.ram;
  hw.gpuSummary = formatBytes(live.gpu) + " GPU budget after reserve";
  const arch = describeModelArchitecture(ggufMeta);
  const estNeed = totalMemoryBytes ?? sizeBytes + 1.5 * GB + mmprojBytes;
  const layout = ggufMeta?.tensors;
  // Lookup tables stay mapped on the host. Keep their full size in host accounting.
  const lookup = layout?.lookupBytes ?? 0;
  const deviceNeed = Math.max(0, estNeed - lookup);
  const estCombined = deviceNeed + coexistingRunningBytes;
  const suffix = detailSuffix ? ` (${detailSuffix})` : "";
  const warnings: string[] = [];

  // Check if model exceeds total usable memory (VRAM + RAM for hybrid, or RAM alone if CPU).
  // Note: llama.cpp still maps/holds offloaded weights in RAM, and on Windows VRAM + RAM headroom matters.
  const gpuBudget = hw.totalVramBytes;
  const effectiveHostRamBudget = hw.totalRamBytes * 0.9;
  const fitsVramAlone = hw.totalVramBytes > 0 && deviceNeed <= gpuBudget;
  const fitsVramCombined =
    hw.totalVramBytes > 0 &&
    (params.placement?.full ?? estCombined <= gpuBudget);

  // For partial offload, GPU holds up to the reserved budget and the spilled portion lives in system RAM.
  const usableVramForWeights = Math.max(
    0,
    gpuBudget - Math.max(0, estNeed - sizeBytes) - (estCombined - deviceNeed),
  );
  const spilledBytes = fitsVramCombined
    ? 0
    : Math.max(0, sizeBytes - usableVramForWeights);
  const exceedsRam =
    !fitsVramCombined &&
    system.ramTotalBytes > 0 &&
    (spilledBytes > effectiveHostRamBudget ||
      estCombined + lookup > gpuBudget + effectiveHostRamBudget);

  if (exceedsRam) {
    return {
      label: "Exceeds RAM",
      tone: "rose",
      title: `Estimated ~${formatBytes(estNeed)}${suffix} exceeds available VRAM + ${formatBytes(hw.totalRamBytes)} system RAM`,
      estimatedTokPerSec: null,
      cpuReadGbPerToken: spilledBytes / GB,
      gpuReadGbPerToken: 0,
      spillsToCpu: true,
      exceedsRam: true,
      isGreatFit: false,
      warnings: ["Model exceeds available VRAM + system RAM on this machine."],
    };
  }

  // Compute active bytes read from GPU VRAM and CPU RAM per generated token.
  const totalWeightGb =
    (layout ? layout.bytes - layout.lookupBytes : sizeBytes) / GB;
  if (!layout) warnings.push("Weight access estimated from file size.");
  if (system.gpus.length > 1)
    warnings.push(
      "Uses the device with most VRAM. Check native placement for split models.",
    );
  let gpuReadGbPerToken = 0;
  let cpuReadGbPerToken = 0;

  if (arch?.isMoE && arch.expertCount && arch.expertUsedCount) {
    const routedFrac =
      layout && totalWeightGb > 0
        ? layout.expertBytes / (totalWeightGb * GB)
        : arch.routedExpertFraction;
    const sharedWeightGb = totalWeightGb * (1 - routedFrac);
    const routedWeightGb = totalWeightGb * routedFrac;
    const activeExpertRatio = arch.expertUsedCount / arch.expertCount;

    // Loop factor increases effective reads of looped middle layers.
    const loopMult =
      arch.loopCount && arch.loopCount > 1 && arch.blockCount
        ? (() => {
            const start = ggufMeta?.loopStart ?? 0;
            const end = ggufMeta?.loopEnd ?? arch.blockCount;
            const loopedFrac = Math.max(
              0,
              Math.min(1, (end - start) / arch.blockCount),
            );
            return 1 - loopedFrac + loopedFrac * arch.loopCount;
          })()
        : 1;

    if (fitsVramCombined) {
      gpuReadGbPerToken =
        (sharedWeightGb + routedWeightGb * activeExpertRatio) * loopMult;
      cpuReadGbPerToken = 0;
    } else {
      // llama.cpp --fit on keeps attention/shared layers in VRAM first, then fills remaining VRAM with expert layers.
      const gpuBudgetGb = usableVramForWeights / GB;
      const sharedOnGpu = Math.min(sharedWeightGb, gpuBudgetGb);
      const sharedOnCpu = Math.max(0, sharedWeightGb - sharedOnGpu);
      const remainingGpuForExperts = Math.max(0, gpuBudgetGb - sharedOnGpu);
      const routedOnGpu = Math.min(routedWeightGb, remainingGpuForExperts);
      const routedOnCpu = Math.max(0, routedWeightGb - routedOnGpu);

      gpuReadGbPerToken =
        (sharedOnGpu + routedOnGpu * activeExpertRatio) * loopMult;
      cpuReadGbPerToken =
        (sharedOnCpu + routedOnCpu * activeExpertRatio) * loopMult;
    }
  } else {
    // Dense model (or unknown architecture -> conservatively assume dense).
    if (fitsVramCombined) {
      gpuReadGbPerToken = totalWeightGb;
      cpuReadGbPerToken = 0;
    } else {
      let gpuWeightGb: number;
      if (params.placement && arch?.blockCount && params.placement.layers >= 0) {
        const fraction = Math.min(
          1,
          params.placement.layers / (arch.blockCount + 1),
        );
        gpuWeightGb = fraction * totalWeightGb;
      } else if (arch?.blockCount && arch.blockCount > 0 && totalWeightGb > 0) {
        // Snap partial offload to discrete whole layers rather than a continuous byte fraction.
        const totalUnits = arch.blockCount + 1;
        const gbPerUnit = totalWeightGb / totalUnits;
        const fitUnits = Math.min(
          totalUnits - 1,
          Math.max(0, Math.floor(usableVramForWeights / GB / gbPerUnit)),
        );
        gpuWeightGb = (fitUnits / totalUnits) * totalWeightGb;
      } else {
        gpuWeightGb = Math.min(totalWeightGb, usableVramForWeights / GB);
      }
      const cpuWeightGb = Math.max(0, totalWeightGb - gpuWeightGb);
      gpuReadGbPerToken = gpuWeightGb;
      cpuReadGbPerToken = cpuWeightGb;
    }
  }

  if (arch?.loopCount && !arch.isMoE) {
    const fraction = Math.min(
      1,
      Math.max(
        0,
        ((ggufMeta?.loopEnd ?? arch.blockCount ?? 1) -
          (ggufMeta?.loopStart ?? 0)) /
          (arch.blockCount || 1),
      ),
    );
    const passes = 1 + fraction * (arch.loopCount - 1);
    gpuReadGbPerToken *= passes;
    cpuReadGbPerToken *= passes;
  }
  const gpuEffBw = hw.gpuBandwidthGbs > 0 ? hw.gpuBandwidthGbs * 0.78 : 0;
  const cpuQuantPenalty = isCpuHeavyQuant(quantization) ? 0.72 : 0.85;
  const ramEffBw = hw.ramBandwidthGbs * cpuQuantPenalty;
  // A hybrid graph synchronizes across device boundaries. Expert routing can
  // cross those boundaries in each layer, unlike a contiguous dense split.
  const hybrid = cpuReadGbPerToken > 0 && gpuReadGbPerToken > 0;
  const blocks = arch?.blockCount ?? 0;
  const syncOverheadSec =
    (hybrid ? 0.004 : 0.001) +
    blocks * (hybrid && arch?.isMoE ? 0.0002 : 0.00002);

  const gpuTime =
    gpuEffBw > 0
      ? (gpuReadGbPerToken + (params.kvBytes ?? 0) / GB / 2) / gpuEffBw
      : 0;
  const cpuTime =
    ramEffBw > 0
      ? (cpuReadGbPerToken + (gpuEffBw ? 0 : (params.kvBytes ?? 0) / GB / 2)) /
        ramEffBw
      : 0;
  const totalSecPerTok = gpuTime + cpuTime + syncOverheadSec;
  const estimatedTokPerSec =
    totalSecPerTok > 0
      ? Math.max(0.5, (params.calibration ?? 1) / totalSecPerTok)
      : null;

  if (isCustomRuntimeQuant(quantization)) {
    warnings.push(
      `${quantization} uses a non-standard ternary packing and may require a custom llama.cpp build.`,
    );
  }
  if (cpuReadGbPerToken > 0 && isCpuHeavyQuant(quantization)) {
    warnings.push(
      `${quantization} has extra CPU dequantization overhead when partially offloaded.`,
    );
  }
  if (cpuReadGbPerToken > 0 && mmprojBytes >= 250 * 1024 * 1024) {
    warnings.push(
      `Vision projector uses ${formatBytes(mmprojBytes)} VRAM that could hold extra GPU layers for text-only chat.`,
    );
  }
  if (arch?.loopCount && arch.loopCount > 1 && cpuReadGbPerToken > 0) {
    warnings.push(
      `Looped architecture (${arch.loopCount}×) re-reads CPU-offloaded middle layers multiple times per token.`,
    );
  }

  const speedTag = estimatedTokPerSec
    ? `~${+(estimatedTokPerSec * 0.7).toFixed(1)}\u2013${+(estimatedTokPerSec * 1.3).toFixed(1)} t/s`
    : "";

  if (coexistingRunningBytes > 0 && fitsVramAlone && !fitsVramCombined) {
    return {
      label: speedTag ? `Tight VRAM · ${speedTag}` : "Tight VRAM (Multi)",
      tone: "amber",
      title: `Fits alone (~${formatBytes(estNeed)}${suffix}), but ~${formatBytes(estCombined)} combined with loaded co-existing models exceeds ${hw.gpuSummary}`,
      estimatedTokPerSec,
      cpuReadGbPerToken,
      gpuReadGbPerToken,
      spillsToCpu: true,
      exceedsRam: false,
      isGreatFit: false,
      warnings,
    };
  }

  if (fitsVramCombined) {
    return {
      label: speedTag ? `Fits VRAM · ${speedTag}` : "Fits VRAM",
      tone: "emerald",
      title: `Estimated ~${formatBytes(deviceNeed)} on device${suffix} fits in ${hw.gpuSummary}${speedTag ? ` (${speedTag} est. decode)` : ""}`,
      estimatedTokPerSec,
      cpuReadGbPerToken: 0,
      gpuReadGbPerToken,
      spillsToCpu: false,
      exceedsRam: false,
      isGreatFit: (estimatedTokPerSec ?? 0) >= 10,
      warnings,
    };
  }

  if (hw.totalVramBytes === 0 && hw.totalRamBytes > 0) {
    return {
      label: speedTag ? `CPU RAM · ${speedTag}` : "Fits RAM",
      tone: "sky",
      title: `Runs in ${formatBytes(hw.totalRamBytes)} system RAM (~${cpuReadGbPerToken.toFixed(2)} GB/tok read${speedTag ? `, ${speedTag} est.` : ""})`,
      estimatedTokPerSec,
      cpuReadGbPerToken,
      gpuReadGbPerToken: 0,
      spillsToCpu: true,
      exceedsRam: false,
      isGreatFit: Boolean(estimatedTokPerSec && estimatedTokPerSec >= 15),
      warnings,
    };
  }

  // Hybrid GPU + CPU offload: distinguish fast sparse MoE from slow dense offload!
  if (
    arch?.isMoE &&
    ggufMeta?.expertUsedCount &&
    estimatedTokPerSec !== null &&
    estimatedTokPerSec >= 18
  ) {
    return {
      label: `Fast MoE · ${speedTag}`,
      tone: "emerald",
      title: `MoE hybrid offload on ${hw.gpuSummary}: only ~${cpuReadGbPerToken.toFixed(2)} GB/tok streamed from RAM (${speedTag} est. decode)${suffix}`,
      estimatedTokPerSec,
      cpuReadGbPerToken,
      gpuReadGbPerToken,
      spillsToCpu: true,
      exceedsRam: false,
      isGreatFit: true,
      warnings,
    };
  }

  if (estimatedTokPerSec !== null && estimatedTokPerSec < 8) {
    return {
      label: `Slow Offload · ${speedTag}`,
      tone: "amber",
      title: `Heavy CPU offload (~${cpuReadGbPerToken.toFixed(1)} GB/tok from system RAM, ${speedTag} est. decode)${suffix}`,
      estimatedTokPerSec,
      cpuReadGbPerToken,
      gpuReadGbPerToken,
      spillsToCpu: true,
      exceedsRam: false,
      isGreatFit: false,
      warnings,
    };
  }

  return {
    label: speedTag ? `Partial Offload · ${speedTag}` : "Partial Offload",
    tone: "amber",
    title: `Exceeds ${hw.gpuSummary}, streams ~${cpuReadGbPerToken.toFixed(2)} GB/tok from system RAM (${speedTag} est. decode)${suffix}`,
    estimatedTokPerSec,
    cpuReadGbPerToken,
    gpuReadGbPerToken,
    spillsToCpu: true,
    exceedsRam: false,
    isGreatFit: false,
    warnings,
  };
}
