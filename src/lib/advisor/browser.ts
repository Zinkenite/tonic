import { regime } from "./placement.ts";
import {
  formatBytes,
  type HfFileEntry,
  type HfModelDetail,
  type LocalModel,
  type SystemSnapshot,
} from "../../types.ts";
import {
  assessModelForHardware,
  estimateHardwareProfile,
} from "../modelAdvisor.ts";
import { primaryAdapter } from "../hardware.ts";
import { LLM_FLAG_BACKENDS, memoryFor } from "./memory.ts";

export type Preference = "Balanced" | "Fastest" | "Quality";
export type Options = {
  preference: Preference;
  ctx: number;
  vision: boolean;
  calibration?: {
    group?: string;
    factor: number;
    gpu: string;
    spill: boolean;
    moe: boolean;
  };
};
export type Variant = HfFileEntry & {
  parts: HfFileEntry[];
  incomplete: boolean;
};

export function variants(files: HfFileEntry[]): Variant[] {
  const groups = new Map<string, HfFileEntry[]>();
  for (const file of files) {
    if (file.fileRole && file.fileRole !== "model") continue;
    const key = /-\d{5}-of-\d{5}\.gguf$/i.test(file.rfilename)
      ? "split:" +
        file.rfilename.replace(/-\d{5}-of-(\d{5})\.gguf$/i, "-$1.gguf")
      : "single:" + file.rfilename;
    const parts = groups.get(key) ?? [];
    parts.push(file);
    groups.set(key, parts);
  }
  return [...groups.values()].map((parts) => {
    parts.sort((a, b) => a.rfilename.localeCompare(b.rfilename));
    const split = parts[0].rfilename.match(/-(\d{5})-of-(\d{5})\.gguf$/i);
    const incomplete =
      !!split &&
      (parts.length !== Number(split[2]) ||
        parts.some(
          (p, i) =>
            Number(p.rfilename.match(/-(\d{5})-of-\d{5}\.gguf$/i)?.[1]) !==
            i + 1,
        ));
    return {
      ...parts[0],
      parts,
      incomplete,
      size: parts.every((p) => p.size > 0)
        ? parts.reduce((sum, p) => sum + p.size, 0)
        : 0,
    };
  });
}

// Approximate fidelity preference, not a measured model quality score.
export function fidelity(
  quant: string | null,
  sizeBytes?: number | null,
  totalParams?: number | null,
) {
  const q = quant?.toUpperCase() ?? "";
  if (/^(BF16|F16|FP16|F32|FP32)$/.test(q)) return 1;
  if (/^MXFP4/.test(q)) return 0.76;
  if (/^MXFP8/.test(q)) return 0.98;
  // Ternary packings (TQ1_0/TQ2_0/PTQ1_0/PQ2_0) carry ~1.58-2.0 bits per weight.
  if (/^(?:PT|T)Q1_/.test(q)) return 0.19;
  if (/^(?:P|T)Q2_/.test(q)) return 0.22;
  const bits = Number(q.match(/^(?:I|T)?Q([1-8])_/)?.[1]);
  if (bits) {
    return (
      ([0, 0.08, 0.23, 0.47, 0.73, 0.86, 0.94, 0.96, 0.985][bits] ?? 0) -
      (q.endsWith("_S") ? 0.02 : 0)
    );
  }
  if (sizeBytes && sizeBytes > 0 && totalParams && totalParams > 0) {
    const bpw = (sizeBytes * 8) / totalParams;
    if (bpw >= 14) return 1;
    if (bpw >= 1) {
      const clamped = Math.min(8, Math.max(1, bpw));
      const table = [0, 0.08, 0.23, 0.47, 0.73, 0.86, 0.94, 0.96, 0.985];
      const lo = Math.floor(clamped);
      const hi = Math.min(8, Math.ceil(clamped));
      const t = clamped - lo;
      return table[lo] + (table[hi] - table[lo]) * t;
    }
  }
  return 0;
}

function familyKey(rfilename: string, quantization: string | null): string {
  const leaf = rfilename.split("/").pop() ?? rfilename;
  let stem = leaf
    .toLowerCase()
    .replace(/\.gguf$/i, "")
    .replace(/-\d{5}-of-\d{5}$/i, "");
  if (quantization) {
    const escaped = quantization
      .toLowerCase()
      .replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    stem = stem.replace(
      new RegExp(`(?:^|[-_.])(?:ud[-_]|i1[-_])?${escaped}(?:$|[-_.])`, "g"),
      "-",
    );
  }
  stem = stem
    .replace(
      /(?:^|[-_.])(?:ud[-_]|i1[-_])?(?:ptq[12]_[0-9a-z_]+|pq[12]_[0-9a-z_]+|tq[12]_[0-9a-z_]+|iq[1-4]_[a-z0-9_]+|q[1-8]_[0-9a-z_]+|mxfp[48](?:_moe)?|bf16|fp16|fp32|f16|f32|int8|int4)(?:$|[-_.])/g,
      "-",
    )
    .replace(/(?:^|[-_.])(?:ud|i1|imat|imatrix)(?:$|[-_.])/g, "-")
    .replace(/[-_.]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return stem || leaf.toLowerCase();
}

export function recommend(
  detail: HfModelDetail,
  system: SystemSnapshot | null,
  opts: Options,
  local?: Map<string, LocalModel>,
) {
  const files = variants(detail.files);
  const hw = estimateHardwareProfile(system);
  const gpu = system && primaryAdapter(system);
  const projector = opts.vision
    ? Math.max(
        0,
        ...detail.files
          .filter((f) => f.fileRole === "mmproj")
          .map((f) => f.size),
      )
    : 0;
  const familyByFile = new Map(
    files.map((f) => [f.rfilename, familyKey(f.rfilename, f.quantization)]),
  );
  const families = new Set(familyByFile.values());
  // Mirror Rust's probe_hf_gguf_meta file selection so a genuinely mixed repo still
  // applies detail.ggufMeta to the family that was actually probed.
  const sampled = files
    .filter((f) => /\.gguf$/i.test(f.rfilename) && !f.incomplete)
    .sort(
      (a, b) => Number(Boolean(b.recommended)) - Number(Boolean(a.recommended)) || b.size - a.size,
    )[0];
  const sampledFamily = sampled ? familyByFile.get(sampled.rfilename) : null;
  const rows = files.map((file) => {
    const leaf = file.rfilename.split("/").pop()!.toLowerCase();
    const installedMeta = local?.get(leaf)?.ggufMeta ?? null;
    const sameFamily =
      families.size <= 1 ||
      (sampledFamily != null &&
        familyByFile.get(file.rfilename) === sampledFamily);
    const meta = installedMeta ?? (sameFamily ? detail.ggufMeta : null);
    const ctx = Math.min(opts.ctx, meta?.contextLength || opts.ctx);
    const mem = memoryFor(file.size, meta, ctx, "", projector);
    const args = {
      sizeBytes: file.size,
      totalMemoryBytes: mem.totalBytes,
      kvBytes: mem.kvBytes,
      mmprojBytes: projector,
      quantization: file.quantization,
      ggufMeta: meta,
      system,
      detailSuffix: ctx.toLocaleString() + " ctx",
    };
    const supported =
      LLM_FLAG_BACKENDS.has(detail.inferredBackend) &&
      /\.gguf$/i.test(file.rfilename);
    let fit =
      supported && !file.incomplete && system?.ramTotalBytes
        ? assessModelForHardware(args)
        : null;
    const cal = opts.calibration;
    const calibrated =
      fit &&
      cal &&
      cal.gpu === hw.gpuSummary &&
      (!cal.group ||
        cal.group === regime(cal.moe, fit.spillsToCpu, file.size)) &&
      cal.spill === fit.spillsToCpu &&
      cal.moe === Boolean((meta?.expertCount ?? 0) > 1);
    if (calibrated)
      fit = assessModelForHardware({ ...args, calibration: cal.factor });
    const knownQuality = fidelity(file.quantization);
    const quality =
      knownQuality || fidelity(null, file.size, meta?.totalParams);
    const uncertain =
      !!(system && system.gpus.length > 1) ||
      !mem.exactKv ||
      !knownQuality ||
      !!(meta?.expertCount && !meta.expertUsedCount) ||
      !!(gpu && gpu.vramTotalMb == null) ||
      hw.isUnifiedMemory;
    const speed = fit?.estimatedTokPerSec ?? 0;
    const vramRoom = hw.totalVramBytes
      ? Math.max(0, 1 - mem.totalBytes / hw.totalVramBytes)
      : Math.max(0, 1 - mem.totalBytes / (hw.totalRamBytes || 1));
    const ramRoom =
      hw.totalVramBytes && fit?.spillsToCpu && hw.totalRamBytes
        ? 0.45 *
          Math.max(
            0,
            1 - mem.totalBytes / (hw.totalVramBytes + hw.totalRamBytes),
          )
        : 0;
    const room = fit?.spillsToCpu ? ramRoom : vramRoom;
    const score =
      opts.preference === "Fastest"
        ? speed
        : opts.preference === "Quality"
          ? quality * 100 + Math.min(speed, 20) / 100
          : 30 * quality +
            25 * Math.min(1, speed / 30) +
            20 * room +
            (15 * ctx) / opts.ctx +
            (uncertain ? 0 : 10);
    const tier =
      !fit || fit.exceedsRam || !quality
        ? 0
        : (opts.preference === "Fastest" || speed >= 10) && ctx === opts.ctx
          ? 2
          : 1;
    const free =
      hw.totalVramBytes && gpu?.vramUsedMb != null
        ? Math.max(0, hw.totalVramBytes - gpu.vramUsedMb * 1024 ** 2)
        : null;
    const ram = system
      ? Math.max(0, system.ramTotalBytes - system.ramUsedBytes) * 0.9
      : 0;
    const available =
      free === null ? 0 : free - Math.min(free * 0.2, 1024 ** 3);
    const availability: "room" | "offload" | "low" | "unknown" =
      free === null && hw.totalVramBytes
        ? "unknown"
        : mem.totalBytes > available + ram
          ? "low"
          : free !== null && mem.totalBytes > available
            ? "offload"
            : "room";
    const now =
      availability === "unknown"
        ? "VRAM usage unknown"
        : availability === "low"
          ? "Low free memory"
          : availability === "offload"
            ? "Offload likely now"
            : "Room now";
    const caveats = [
      !mem.exactKv ? "Approximate KV" : "",
      meta?.expertCount && !meta.expertUsedCount
        ? "Active experts unknown"
        : "",
      !installedMeta && !sameFamily ? "Mixed variants" : "",
      system && system.gpus.length > 1 ? "Largest GPU only" : "",
    ].filter(Boolean);
    const note = [
      formatBytes(mem.totalBytes) + " estimated",
      ctx.toLocaleString() + " ctx",
      uncertain ? "Low confidence" : "Medium confidence",
      now,
      calibrated ? "Calibrated" : "",
      projector ? formatBytes(projector) + " vision" : "",
      ...caveats,
    ]
      .filter(Boolean)
      .join(" · ");
    return {
      file,
      fit,
      score,
      tier,
      note,
      uncertain,
      estimatedBytes: mem.totalBytes,
      effectiveCtx: ctx,
      availability,
      availabilityLabel: now,
      calibrated: Boolean(calibrated),
      projectorBytes: projector,
      caveats,
    };
  });
  const best = rows
    .filter((r) => r.tier)
    .sort(
      (a, b) =>
        b.tier - a.tier || b.score - a.score || a.file.size - b.file.size,
    )[0];
  return { rows, best };
}
