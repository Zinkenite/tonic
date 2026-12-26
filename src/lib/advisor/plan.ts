import type {
  BackendCliCaps,
  KvCachePreset,
  LocalModel,
  SystemSnapshot,
} from "../../types.ts";
import { budget, estimateModelMemory, MiB } from "./memory.ts";

export type Goal =
  | "Balanced"
  | "Quality"
  | "Speed"
  | "Low memory"
  | "Long context"
  | "Throughput";
const contexts: Record<string, number> = {
  edit: 4096,
  chat: 8192,
  code: 16384,
  long: 32768,
  server: 16384,
};
export function plan(
  model: LocalModel,
  system: SystemSnapshot | null,
  profile: string,
  goal: Goal,
  caps: BackendCliCaps | null,
  variant: string,
  mmprojOverride: string,
) {
  const cpu = variant.startsWith("cpu");
  const hw = budget(system, cpu);
  const meta = model.ggufMeta;
  const target = Math.min(
    meta?.contextLength || Infinity,
    goal === "Long context" ? 65536 : (contexts[profile] ?? 8192),
  );
  const slots = profile === "server" || goal === "Throughput" ? 2 : 1;
  const supports = (bit: number) => Boolean((caps?.tuning ?? 0) & (1 << bit));
  const flash = Boolean(
    hw.gpu &&
    supports(13) &&
    caps?.supportsFaValue &&
    variant.startsWith("cuda"),
  );
  const caches: ("" | KvCachePreset)[] = [""];
  if (
    flash &&
    caps?.supportsKvQuant &&
    supports(12) &&
    supports(14) &&
    goal !== "Quality" &&
    meta?.kvBytesPerTokenF16 !== 0
  ) {
    caches.push("q8_0");
    if (goal === "Low memory" || goal === "Long context") caches.push("q4_0");
  }
  const lengths = new Set([target]);
  if (goal === "Speed" || goal === "Low memory")
    for (const n of [8192, 4096, 2048]) if (n < target) lengths.add(n);
  const candidates = [...lengths]
    .flatMap((ctx) =>
      caches.map((kvPreset) => {
        const mem = estimateModelMemory(
          { ...model, extraArgs: "" },
          {
            ctx,
            kvPreset,
            slots,
            mmprojOverride,
          },
        );
        const mapped = hw.capacity ? (meta?.tensors?.lookupBytes ?? 0) : 0;
        const spill = Math.max(0, mem.totalBytes - mapped - hw.gpu);
        const quality = kvPreset === "q4_0" ? 2 : kvPreset ? 1 : 0;
        const score =
          goal === "Low memory"
            ? mem.totalBytes
            : goal === "Speed"
              ? spill + quality * 32 * MiB + Math.log2(target / ctx) * 64 * MiB
              : (spill > 0 ? 1e12 : 0) +
                (goal === "Long context"
                  ? spill
                  : Math.min(spill, mem.kvBytes)) +
                quality * 128 * MiB;
        return { ctx, kvPreset, mem, score, spill };
      }),
    )
    .sort((a, b) => a.score - b.score);
  const best = candidates[0];
  const tight = Boolean(hw.capacity && best.mem.totalBytes > hw.gpu * 0.8);
  const uncertain =
    !meta?.tensors ||
    !caps ||
    !system ||
    system.gpus.length > 1 ||
    meta.slidingWindow ||
    meta.recurrentLayerCount ||
    (!cpu && Boolean(hw.device) && hw.device?.vramTotalMb == null);
  const moe = (meta?.expertCount ?? 0) > 1;
  return {
    ...best,
    slots,
    flash,
    tight,
    hw,
    alternative: candidates[1],
    confidence: uncertain ? "Low" : "Medium",
    insufficient: Boolean(
      system &&
      Math.max(best.spill, best.mem.totalBytes - hw.gpu) > hw.ram * 0.9,
    ),
    loadCandidate: Boolean(
      moe &&
      best.spill &&
      hw.gpu &&
      supports(9) &&
      hw.ram > best.mem.totalBytes * 1.3,
    ),
    mmprojSavingsBytes: best.spill ? best.mem.mmprojBytes : 0,
  };
}
