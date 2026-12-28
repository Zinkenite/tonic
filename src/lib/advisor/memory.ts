import { estimateHardwareProfile } from "../hardware.ts";
import type { LocalModel, SystemSnapshot, KvCachePreset } from "../../types.ts";
export const MiB = 1024 ** 2;
export const LLM_FLAG_BACKENDS = new Set([
  "llama.cpp",
  "ik_llama.cpp",
  "rustingstrata",
  "betelgeuse",
]);

const RUSTINGSTRATA_SUPPORTED_ARCHS = new Set([
  "qwen3",
  "qwen3moe",
  "qwen3next",
  "qwen35",
  "qwen35moe",
  "qwen4exp",
  "minicpm5_moe",
  "sensenova_loop",
  "flint",
  "kazet",
  "spark11",
  "gemma4",
  "deepseek41",
  "glm5-next",
  "glm5_next",
  "hy_v4_flash",
  "kolibri1",
  "gigachat4",
  "inkling2_loop",
  "inkling2",
  "raon1",
  "nemotron_h_moe",
  "nemochonk",
  "muse-glimmer",
]);

const RUSTINGSTRATA_NATIVE_CTX_ARCHS = new Set([
  "kazet",
  "spark11",
  "inkling2",
  "inkling2_loop",
  "hy_v4_flash",
  "glm5-next",
  "glm5_next",
  "deepseek41",
  "kolibri1",
  "gemma4",
]);

/** Returns `true` if supported by RustingStrata, `false` if known unsupported, or `null` if unknown. */
export function isRustingStrataSupportedArch(
  arch: string | null | undefined,
): boolean | null {
  const normalized = arch?.trim().toLowerCase();
  if (!normalized) return null;
  return RUSTINGSTRATA_SUPPORTED_ARCHS.has(normalized);
}

/** Whether `rustingstrata serve` defaults `--ctx` to trained context instead of 4096. */
export function rustingStrataDefaultsToNativeCtx(
  arch: string | null | undefined,
): boolean {
  const normalized = arch?.trim().toLowerCase();
  return Boolean(normalized && RUSTINGSTRATA_NATIVE_CTX_ARCHS.has(normalized));
}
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
  q5: 22 / 64,
  q4_0: 18 / 64,
  q2: 1 / 5.3,
  nvfp4: 18 / 64,
  turbo4: 72 / 256,
  "turbo4-3": 61 / 256,
  turbo3: 50 / 256,
  "turbo4-2": 53 / 256,
  "turbo3-2": 42 / 256,
  turbo2: 34 / 256,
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
  kvOnHost: boolean;
}

export function estimateModelMemory(
  model: LocalModel,
  opts?: {
    ctx?: number | null;
    kvPreset?: "" | KvCachePreset;
    mmprojOverride?: string;
    slots?: number;
    kvHost?: boolean;
  },
): MemoryBreakdown {
  const weightsBytes = model.sizeBytes || 0;
  const sequences = Math.max(1, opts?.slots ?? model.parallelSlots ?? 1);
  const isRustingStrata = model.backendId === "rustingstrata";
  const kvHost = Boolean(opts?.kvHost ?? model.rustingstrata?.kvHost);
  return memoryFor(
    weightsBytes,
    model.ggufMeta,
    opts && "ctx" in opts ? opts.ctx : model.ctxSize,
    opts?.kvPreset ?? model.kvCachePreset ?? "",
    getEffectiveMmprojInfo(model, opts?.mmprojOverride).sizeBytes,
    LLM_FLAG_BACKENDS.has(model.backendId),
    sequences,
    model.extraArgs,
    isRustingStrata,
    kvHost,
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
  isRustingStrata = false,
  kvHost = false,
): MemoryBreakdown {
  const stateBytes = (meta?.recurrentLayerCount ?? 0) * sequences * 2 * MiB;
  const overheadBytes = (512 + 64 * (sequences - 1)) * MiB + stateBytes;
  const nativeCtx = meta?.contextLength ?? null;
  const fallbackCtx = isRustingStrata
    ? rustingStrataDefaultsToNativeCtx(meta?.architecture)
      ? nativeCtx
        ? Math.min(nativeCtx, 8192)
        : 8192
      : 4096
    : nativeCtx
      ? Math.min(nativeCtx, 8192)
      : 8192;
  const effectiveCtx = ctx && ctx > 0 ? ctx : fallbackCtx;
  const kvPerTokenF16 = meta?.kvBytesPerTokenF16 ?? 128 * 1024;
  const scale = (flag: RegExp) => {
    const value = flag.exec(args)?.[1]?.toLowerCase();
    if (value === "f16" || value === "bf16") return 1;
    if (value === "q8_0" || value === "q8") return KV_PRESET_MULTIPLIER.q8_0;
    if (value === "q5") return KV_PRESET_MULTIPLIER.q5;
    if (value === "q4_0" || value === "q4") return KV_PRESET_MULTIPLIER.q4_0;
    if (value === "q2") return KV_PRESET_MULTIPLIER.q2;
    if (
      value === "turbo4" ||
      value === "turbo4-3" ||
      value === "turbo3" ||
      value === "turbo4-2" ||
      value === "turbo3-2" ||
      value === "turbo2"
    ) {
      return KV_PRESET_MULTIPLIER[value];
    }
    return KV_PRESET_MULTIPLIER[kvPreset];
  };
  const kvScale = isRustingStrata
    ? scale(/(?:^|\s)--kv[=\s]+(\S+)/)
    : (scale(/(?:^|\s)(?:-ctk|--cache-type-k)[=\s]+(\S+)/) +
        scale(/(?:^|\s)(?:-ctv|--cache-type-v)[=\s]+(\S+)/)) /
      2;
  const kvSlotsMultiplier = isRustingStrata ? sequences : 1;
  const kvBytes = llm
    ? Math.round(kvPerTokenF16 * effectiveCtx * kvScale * kvSlotsMultiplier)
    : 0;
  const kvOnHost =
    isRustingStrata &&
    (kvHost || /(?:^|\s)--kv-host(?:=|\s+)all(?:\s|$)/.test(args));

  return {
    weightsBytes,
    kvBytes,
    mmprojBytes,
    overheadBytes,
    totalBytes: weightsBytes + kvBytes + mmprojBytes + overheadBytes,
    effectiveCtx,
    exactKv: meta?.kvBytesPerTokenF16 != null && !meta?.slidingWindow,
    kvOnHost,
  };
}

export function placedBytes(
  mem: MemoryBreakdown,
  meta: LocalModel["ggufMeta"],
  layers: number | null,
) {
  const hostKv = mem.kvOnHost ? mem.kvBytes : 0;
  const count = meta?.blockCount;
  if (!count || layers == null || layers > count)
    return mem.totalBytes - (meta?.tensors?.lookupBytes ?? 0) - hostKv;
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
    ((mem.kvBytes - hostKv) * layers) / count +
    mem.mmprojBytes +
    mem.overheadBytes
  );
}
