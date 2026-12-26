import type { SystemSnapshot } from "../types";
import type { HardwareProfile } from "./modelAdvisor";
const GB = 1024 ** 3;
export function primaryAdapter(system: SystemSnapshot) {
  return [...system.gpus].sort(
    (a, b) => (b.vramTotalMb ?? 0) - (a.vramTotalMb ?? 0),
  )[0];
}
/**
 * Estimate GPU and system RAM memory bandwidth (GB/s) and Flash Attention suitability
 * from the detected SystemSnapshot so recommendations adapt to any PC.
 */
export function estimateHardwareProfile(
  system: SystemSnapshot | null,
): HardwareProfile {
  if (!system) {
    return {
      totalVramBytes: 0,
      totalRamBytes: 0,
      gpuBandwidthGbs: 0,
      ramBandwidthGbs: 48,
      isUnifiedMemory: false,
      supportsFlashAttnHardware: false,
      gpuSummary: "Unknown GPU",
    };
  }

  const primaryGpu = primaryAdapter(system);
  const totalRamBytes = system.ramTotalBytes || 0;
  const gpuName = (primaryGpu?.name ?? "").toLowerCase();
  const vendor = (primaryGpu?.vendor ?? "").toLowerCase();

  const isAppleUnified =
    vendor.includes("apple") || gpuName.includes("apple m");
  const isIntegrated =
    isAppleUnified ||
    gpuName.includes("radeon(tm) graphics") ||
    gpuName.includes("radeon 780m") ||
    /radeon(?:\(tm\))? (?:[678]\d{2}m|graphics)/.test(gpuName) ||
    gpuName.includes("iris") ||
    gpuName.includes("uhd graphics");

  const totalVramMb = isIntegrated ? 0 : (primaryGpu?.vramTotalMb ?? 0);
  const totalVramBytes = totalVramMb * 1024 ** 2;
  // Estimate GPU memory bandwidth in GB/s from GPU model or VRAM class.
  let gpuBw = 0;
  if (totalVramBytes > 0) {
    if (/laptop|mobile/.test(gpuName)) {
      if (gpuName.includes("5090") || gpuName.includes("5080")) gpuBw = 896;
      else if (gpuName.includes("5070 ti")) gpuBw = 672;
      else if (gpuName.includes("5070")) gpuBw = 448;
      else if (gpuName.includes("5060")) gpuBw = 384;
      else if (gpuName.includes("4090")) gpuBw = 576;
      else if (gpuName.includes("4080")) gpuBw = 432;
      else if (gpuName.includes("4070") || gpuName.includes("4060"))
        gpuBw = 256;
      else if (gpuName.includes("4050")) gpuBw = 192;
      else if (gpuName.includes("3080 ti")) gpuBw = 512;
      else if (gpuName.includes("3080") || gpuName.includes("3070"))
        gpuBw = 448;
      else if (gpuName.includes("3060")) gpuBw = 336;
      else if (gpuName.includes("3050")) gpuBw = 192;
      else gpuBw = totalVramMb >= 12288 ? 448 : totalVramMb >= 8192 ? 360 : 224;
    }
    else if (gpuName.includes("5090")) gpuBw = 1790;
    else if (gpuName.includes("4090") && !gpuName.includes("laptop"))
      gpuBw = 1008;
    else if (gpuName.includes("3090")) gpuBw = 936;
    else if (gpuName.includes("5080")) gpuBw = 960;
    else if (gpuName.includes("4080") && !gpuName.includes("laptop"))
      gpuBw = 716;
    else if (gpuName.includes("3080") && !gpuName.includes("laptop"))
      gpuBw = 760;
    else if (gpuName.includes("5070 ti")) gpuBw = 896;
    else if (gpuName.includes("4070 ti")) gpuBw = 504;
    else if (gpuName.includes("4070") && !gpuName.includes("laptop"))
      gpuBw = 504;
    else if (gpuName.includes("3070")) gpuBw = 448;
    else if (gpuName.includes("4060"))
      gpuBw = gpuName.includes("ti") ? 288 : 272;
    else if (gpuName.includes("3060"))
      gpuBw = gpuName.includes("ti") ? 448 : totalVramMb >= 12288 ? 360 : 240;
    else if (gpuName.includes("7900 xtx")) gpuBw = 960;
    else if (gpuName.includes("7900")) gpuBw = 800;
    else if (gpuName.includes("7800")) gpuBw = 624;
    else if (gpuName.includes("a770")) gpuBw = 560;
    else if (gpuName.includes("a750")) gpuBw = 512;
    else if (gpuName.includes("b580")) gpuBw = 456;
    else if (totalVramMb >= 20480) {
      gpuBw = 850;
    } else if (totalVramMb >= 12288) {
      gpuBw = 500;
    } else if (totalVramMb >= 8192) {
      gpuBw = 360;
    } else {
      gpuBw = 220;
    }
  }

  // Use detected DIMM stream bandwidth when available, else a conservative baseline.
  const ramBw =
    system.ramBandwidthGbs && system.ramBandwidthGbs > 0
      ? system.ramBandwidthGbs
      : 40;

  // Flash Attention hardware support: NVIDIA RTX (Turing/SM75+), Apple Metal, modern AMD RDNA / Intel Arc.
  const isOldNvidia =
    gpuName.includes("gtx 10") ||
    gpuName.includes("gtx 9") ||
    gpuName.includes("gtx 7") ||
    gpuName.includes("mx1") ||
    gpuName.includes("mx2") ||
    gpuName.includes("mx3");
  const supportsFlashAttnHardware =
    totalVramBytes > 0 &&
    !isOldNvidia &&
    (gpuName.includes("rtx") ||
      gpuName.includes("gtx 16") ||
      gpuName.includes("a100") ||
      gpuName.includes("h100") ||
      gpuName.includes("l40") ||
      gpuName.includes("apple") ||
      gpuName.includes("rx 6") ||
      gpuName.includes("rx 7") ||
      gpuName.includes("rx 9") ||
      gpuName.includes("arc") ||
      vendor.includes("nvidia"));

  const vramGb = (totalVramBytes / GB).toFixed(1);
  const gpuSummary =
    system.gpus.length > 1
      ? `${vramGb} GB largest available device`
      : primaryGpu
        ? `${vramGb} GB VRAM (${primaryGpu.name})`
        : "CPU only";

  return {
    totalVramBytes,
    totalRamBytes,
    gpuBandwidthGbs: gpuBw,
    ramBandwidthGbs: ramBw,
    isUnifiedMemory: isIntegrated,
    supportsFlashAttnHardware,
    gpuSummary: isIntegrated ? "Shared system memory" : gpuSummary,
  };
}
