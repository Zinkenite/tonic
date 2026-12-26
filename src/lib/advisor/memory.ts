import { estimateHardwareProfile } from "../hardware.ts";
import type { LocalModel, SystemSnapshot, KvCachePreset } from "../../types.ts";
export const MiB = 1024 ** 2;
export const LLM_FLAG_BACKENDS = new Set(["llama.cpp", "ik_llama.cpp"]);
export function budget(system: SystemSnapshot | null, cpu = false) {
  const devices = (system?.gpus ?? [])
    .map((g) => ({
      g,
      total: Math.max(0, g.vramTotalMb ?? 0) * MiB,
    }))
    .sort((a, b) => b.total - a.total);
  const device =
    cpu || estimateHardwareProfile(system).isUnifiedMemory
      ? undefined
      : devices[0];
  const ram = Math.max(0, system?.ramTotalBytes ?? 0);
  const capacity = device?.total ?? 0;
  return {
    device: device?.g,
    ram,
    gpu: Math.max(0, capacity - Math.min(capacity * 0.2, 1024 * MiB)),
    capacity,
  };
}
const KV_PRESET_MULTIPLIER: Record<"" | KvCachePreset, number> = {
  "": 1.0,
  q8_0: 34 / 64,
  q4_0: 18 / 64,
};

export function getTotalVramBytes(system: SystemSnapshot | null): number {
  if (!system) return 0;
  return estimateHardwareProfile(system).totalVramBytes;
}

export function getEffectiveMmprojInfo(
  model: LocalModel,
  overrideValue?: string,
): { path: string | null; sizeBytes: number } {
  const effectiveOverride =
    overrideValue !== undefined ? overrideValue : model.mmprojPath;
  if (effectiveOverride === "__disabled__" || effectiveOverride === "") {
    return { path: null, sizeBytes: 0 };
  }
  if (effectiveOverride && effectiveOverride !== "__auto__") {
    const match = model.availableMmprojFiles.find(
      (f) => f.path === effectiveOverride,
    );
    return {
      path: effectiveOverride,
      sizeBytes: match?.sizeBytes ?? model.detectedMmprojSizeBytes ?? 0,
    };
  }
  if (model.detectedMmprojPath) {
    return {
      path: model.detectedMmprojPath,
      sizeBytes: model.detectedMmprojSizeBytes ?? 0,
    };
  }
  return { path: null, sizeBytes: 0 };
}

interface MemoryBreakdown {
  weightsBytes: number;
  kvBytes: number;
  mmprojBytes: number;
  overheadBytes: number;
  totalBytes: number;
  effectiveCtx: number;
  exactKv: boolean;
}

export function estimateModelMemory(
  model: LocalModel,
  opts?: {
    ctx?: number | null;
    kvPreset?: "" | KvCachePreset;
    mmprojOverride?: string;
    slots?: number;
  },
): MemoryBreakdown {
  const weightsBytes = model.sizeBytes || 0;
  const sequences = Math.max(1, opts?.slots ?? model.parallelSlots ?? 1);
  return memoryFor(
    weightsBytes,
    model.ggufMeta,
    opts && "ctx" in opts ? opts.ctx : model.ctxSize,
    opts?.kvPreset ?? model.kvCachePreset ?? "",
    getEffectiveMmprojInfo(model, opts?.mmprojOverride).sizeBytes,
    LLM_FLAG_BACKENDS.has(model.backendId),
    sequences,
    model.extraArgs,
  );
}

export function memoryFor(
  weightsBytes: number,
  meta: LocalModel["ggufMeta"] | undefined,
  ctx?: number | null,
  kvPreset: "" | KvCachePreset = "",
  mmprojBytes = 0,
  llm = true,
  sequences = 1,
  args = "",
): MemoryBreakdown {
  const stateBytes = (meta?.recurrentLayerCount ?? 0) * sequences * 2 * MiB;
  const overheadBytes = (512 + 64 * (sequences - 1)) * MiB + stateBytes;
  const nativeCtx = meta?.contextLength ?? null;
  const fallbackCtx = nativeCtx ? Math.min(nativeCtx, 8192) : 8192;
  const effectiveCtx = ctx && ctx > 0 ? ctx : fallbackCtx;
  const kvPerTokenF16 = meta?.kvBytesPerTokenF16 ?? 128 * 1024;
  const scale = (flag: RegExp) => {
    const value = flag.exec(args)?.[1];
    if (value === "f16" || value === "bf16") return 1;
    if (value === "q8_0" || value === "q4_0")
      return KV_PRESET_MULTIPLIER[value];
    return KV_PRESET_MULTIPLIER[kvPreset];
  };
  const kvScale =
    (scale(/(?:^|\s)(?:-ctk|--cache-type-k)[=\s]+(\S+)/) +
      scale(/(?:^|\s)(?:-ctv|--cache-type-v)[=\s]+(\S+)/)) /
    2;
  const kvBytes = llm ? Math.round(kvPerTokenF16 * effectiveCtx * kvScale) : 0;

  return {
    weightsBytes,
    kvBytes,
    mmprojBytes,
    overheadBytes,
    totalBytes: weightsBytes + kvBytes + mmprojBytes + overheadBytes,
    effectiveCtx,
    exactKv: meta?.kvBytesPerTokenF16 != null && !meta?.slidingWindow,
  };
}

export function placedBytes(
  mem: MemoryBreakdown,
  meta: LocalModel["ggufMeta"],
  layers: number | null,
) {
  const count = meta?.blockCount;
  if (!count || layers == null || layers > count)
    return mem.totalBytes - (meta?.tensors?.lookupBytes ?? 0);
  if (layers <= 0) return 0;
  const weights = meta?.tensors?.layers;
  const placed = weights
    ? Object.entries(weights).reduce(
        (sum, [index, bytes]) =>
          sum + (Number(index) >= count - layers ? bytes : 0),
        0,
      )
    : (mem.weightsBytes * layers) / count;
  return (
    placed +
    (mem.kvBytes * layers) / count +
    mem.mmprojBytes +
    mem.overheadBytes
  );
}
