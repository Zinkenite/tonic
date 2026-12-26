import { useSyncExternalStore } from "react";
import { api } from "../../api";
import {
  finalizeGroup,
  writeBenchmarkSuite,
  type BenchmarkGroup,
  type BenchmarkOption,
  type BenchmarkSuiteResult,
} from "./benchmark";
import { calibration, regime } from "./placement";
import { type plan } from "./plan";
import {
  assessModelForHardware,
  estimateHardwareProfile,
} from "../modelAdvisor";
import type {
  BackendCliCaps,
  LocalModel,
  SystemSnapshot,
} from "../../types";

interface BenchJsonRow {
  n_prompt: number;
  n_gen: number;
  avg_ts?: number;
  samples_ts?: number[];
}

export interface ActiveBenchmarkRun {
  modelId: string;
  modelName: string;
  cacheKey: string;
  stepIndex: number;
  stepTotal: number;
  stepLabel: string;
  cancelling: boolean;
}

export interface BenchmarkRunnerSnapshot {
  activeRun: ActiveBenchmarkRun | null;
  errorsByKey: Record<string, string>;
  revision: number;
  lastCompletedKey: string | null;
}

export interface StartBenchmarkSuiteParams {
  model: LocalModel;
  variant: string;
  installedVariants: string[];
  version: string;
  caps?: BackendCliCaps | null;
  advice: ReturnType<typeof plan>;
  system: SystemSnapshot | null;
  effectiveCtx: number;
  threads: number;
  moe: boolean;
  cacheKey: string;
}

let snapshot: BenchmarkRunnerSnapshot = {
  activeRun: null,
  errorsByKey: {},
  revision: 0,
  lastCompletedKey: null,
};

let cancelled = false;
const listeners = new Set<() => void>();

function emit(next: BenchmarkRunnerSnapshot) {
  snapshot = next;
  for (const listener of listeners) {
    listener();
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): BenchmarkRunnerSnapshot {
  return snapshot;
}

export function useBenchmarkRunner(): BenchmarkRunnerSnapshot {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

export function clearBenchmarkError(cacheKey: string): void {
  if (!(cacheKey in snapshot.errorsByKey)) return;
  const nextErrors = { ...snapshot.errorsByKey };
  delete nextErrors[cacheKey];
  emit({ ...snapshot, errorsByKey: nextErrors });
}

export function stopBenchmarkSuite(): void {
  cancelled = true;
  if (snapshot.activeRun && !snapshot.activeRun.cancelling) {
    emit({
      ...snapshot,
      activeRun: { ...snapshot.activeRun, cancelling: true },
    });
  }
  api.advisorCancelTrial().catch(() => {});
}

export async function startBenchmarkSuite(
  params: StartBenchmarkSuiteParams,
): Promise<void> {
  if (snapshot.activeRun) return;

  const {
    model,
    variant,
    installedVariants,
    version,
    caps,
    advice: a,
    system,
    effectiveCtx,
    threads,
    moe,
    cacheKey,
  } = params;

  cancelled = false;

  const cpuOnly = variant.startsWith("cpu");
  let activeDepth =
    !cpuOnly && effectiveCtx >= 1024
      ? Math.min(2048, Math.floor(effectiveCtx / 2))
      : 0;

  const comparableVariants = installedVariants.filter(
    (v) => !v.startsWith("cpu") || cpuOnly,
  );
  const hasVariantGroup = comparableVariants.length >= 2;
  const supportsKvQuant = Boolean(
    a.flash && caps?.supportsKvQuant && model.ggufMeta?.kvBytesPerTokenF16 !== 0,
  );
  const hasThreadGroup = threads > 2;
  const hasMoeGroup = Boolean(
    moe && a.spill && (caps?.tuning ?? 0) & 64 && model.ggufMeta?.blockCount,
  );

  const plannedSteps =
    (hasVariantGroup ? comparableVariants.length : 1) +
    (supportsKvQuant ? 2 : 0) +
    (a.flash ? 1 : 0) +
    (hasThreadGroup ? 2 : 0) +
    (hasMoeGroup ? 1 : 0);

  const nextErrors = { ...snapshot.errorsByKey };
  delete nextErrors[cacheKey];
  emit({
    ...snapshot,
    errorsByKey: nextErrors,
    activeRun: {
      modelId: model.id,
      modelName: model.name || model.id,
      cacheKey,
      stepIndex: 0,
      stepTotal: plannedSteps,
      stepLabel: "",
      cancelling: false,
    },
  });

  let completed = 0;

  const runSingle = async (
    label: string,
    opts: {
      variant: string;
      cache: "f16" | "q8_0" | "q4_0";
      flash?: boolean;
      gpuLayers?: number;
      threads?: number;
      cpuExperts?: number;
    },
  ): Promise<{
    decode: number;
    prompt: number;
    initialDecode?: number;
    initialPrompt?: number;
  }> => {
    completed += 1;
    if (snapshot.activeRun) {
      emit({
        ...snapshot,
        activeRun: {
          ...snapshot.activeRun,
          stepIndex: completed,
          stepLabel: label,
        },
      });
    }

    const invokeWithDepth = async (depth: number) =>
      api.advisorTrial({
        id: model.id,
        variant: opts.variant,
        ctx: effectiveCtx,
        cache: opts.cache,
        benchmark: true,
        flash: opts.flash,
        gpuLayers: opts.gpuLayers,
        threads: opts.threads,
        cpuExperts: opts.cpuExperts,
        depth: depth > 0 ? depth : undefined,
      });

    let raw: string;
    try {
      raw = await invokeWithDepth(activeDepth);
    } catch (err) {
      if (
        !cancelled &&
        activeDepth > 0 &&
        /invalid|unknown|argument|-d/i.test(String(err))
      ) {
        activeDepth = 0;
        raw = await invokeWithDepth(0);
      } else {
        throw err;
      }
    }

    const data = JSON.parse(raw) as BenchJsonRow[];
    const gen = data.find((d) => d.n_gen > 0);
    const pp = data.find((d) => d.n_prompt > 0);
    const steady = (row: BenchJsonRow | undefined) => {
      const warm = row?.samples_ts?.slice(1);
      return warm?.length
        ? warm.reduce((sum, n) => sum + n, 0) / warm.length
        : row?.avg_ts;
    };
    const prompt = steady(pp);
    const decode = steady(gen);
    if (!decode || !prompt) throw new Error("Missing benchmark timings");
    return {
      decode,
      prompt,
      initialDecode: gen?.samples_ts?.[0],
      initialPrompt: pp?.samples_ts?.[0],
    };
  };

  try {
    const groups: BenchmarkGroup[] = [];

    let bestVariant = variant;
    let bestCache: "f16" | "q8_0" | "q4_0" = "f16";
    let bestFlash: boolean | undefined = undefined;
    let bestThreads: number | undefined = undefined;

    // 1. Baseline (and Installed Variant group if >=2 variants installed)
    const baseTiming = await runSingle(
      hasVariantGroup ? `Variant · ${variant}` : "Baseline · Default",
      { variant, cache: "f16" },
    );

    if (cancelled) return;

    // Calibrate estimator from baseline run
    const estimate = assessModelForHardware({
      sizeBytes: model.sizeBytes,
      totalMemoryBytes: a.mem.totalBytes,
      ggufMeta: model.ggufMeta,
      quantization: model.quantization,
      system,
      cpuOnly,
    });
    if (estimate?.estimatedTokPerSec) {
      const groupKey = regime(moe, Boolean(estimate.spillsToCpu), model.sizeBytes);
      const machine = JSON.stringify([
        system?.cpuName,
        a.hw.device?.name,
        variant,
        version,
        groupKey,
      ]);
      calibration(
        machine,
        model.filePath,
        baseTiming.decode / estimate.estimatedTokPerSec,
      );
      if (system && !cpuOnly) {
        const factor = calibration(machine, "");
        try {
          localStorage.setItem(
            "tonic-browser-calibration",
            JSON.stringify({
              factor,
              group: groupKey,
              gpu: estimateHardwareProfile(system).gpuSummary,
              spill: estimate.spillsToCpu,
              moe,
            }),
          );
        } catch {
          /* Ignore unavailable localStorage */
        }
      }
    }

    let currentBest = baseTiming;

    if (hasVariantGroup && !cancelled) {
      const variantOptions: BenchmarkOption[] = [
        {
          id: `variant:${variant}`,
          label: variant,
          shortLabel: variant,
          value: variant,
          ...baseTiming,
          isDefault: true,
        },
      ];
      for (const v of comparableVariants) {
        if (v === variant || cancelled) continue;
        try {
          const t = await runSingle(`Variant · ${v}`, {
            variant: v,
            cache: "f16",
          });
          variantOptions.push({
            id: `variant:${v}`,
            label: v,
            shortLabel: v,
            value: v,
            ...t,
          });
        } catch (e) {
          if (cancelled) break;
          variantOptions.push({
            id: `variant:${v}`,
            label: v,
            shortLabel: v,
            value: v,
            decode: 0,
            prompt: 0,
            failed: true,
            error: String(e),
          });
        }
      }
      if (variantOptions.length >= 2) {
        const g = finalizeGroup("variant", "Installed Variant", variantOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          bestVariant = win.value;
          currentBest = win;
        }
      }
    }

    // 2. KV Cache group (FP16 vs Q8_0 vs Q4_0 vs FP16 Flash off)
    if ((supportsKvQuant || a.flash) && !cancelled) {
      const kvOptions: BenchmarkOption[] = [
        {
          id: "kv:f16",
          label: "Default (FP16)",
          shortLabel: "FP16",
          value: "f16",
          decode: currentBest.decode,
          prompt: currentBest.prompt,
          initialDecode: currentBest.initialDecode,
          initialPrompt: currentBest.initialPrompt,
          isDefault: true,
        },
      ];
      if (supportsKvQuant && !cancelled) {
        try {
          const t = await runSingle("KV Cache · Q8_0 + Flash Attn", {
            variant: bestVariant,
            cache: "q8_0",
            flash: true,
          });
          kvOptions.push({
            id: "kv:q8_0",
            label: "Q8_0 + Flash Attn",
            shortLabel: "Q8_0",
            value: "q8_0",
            ...t,
          });
        } catch (e) {
          if (!cancelled) {
            kvOptions.push({
              id: "kv:q8_0",
              label: "Q8_0 + Flash Attn",
              shortLabel: "Q8_0",
              value: "q8_0",
              decode: 0,
              prompt: 0,
              failed: true,
              error: String(e),
            });
          }
        }
      }
      if (supportsKvQuant && !cancelled) {
        try {
          const t = await runSingle("KV Cache · Q4_0 + Flash Attn", {
            variant: bestVariant,
            cache: "q4_0",
            flash: true,
          });
          kvOptions.push({
            id: "kv:q4_0",
            label: "Q4_0 + Flash Attn",
            shortLabel: "Q4_0",
            value: "q4_0",
            qualityWarning: true,
            ...t,
          });
        } catch (e) {
          if (!cancelled) {
            kvOptions.push({
              id: "kv:q4_0",
              label: "Q4_0 + Flash Attn",
              shortLabel: "Q4_0",
              value: "q4_0",
              qualityWarning: true,
              decode: 0,
              prompt: 0,
              failed: true,
              error: String(e),
            });
          }
        }
      }
      if (a.flash && !cancelled) {
        try {
          const t = await runSingle("KV Cache · FP16 (Flash off)", {
            variant: bestVariant,
            cache: "f16",
            flash: false,
          });
          kvOptions.push({
            id: "kv:f16_no_flash",
            label: "FP16 (Flash off)",
            shortLabel: "FP16 no-FA",
            value: "f16_no_flash",
            ...t,
          });
        } catch (e) {
          if (!cancelled) {
            kvOptions.push({
              id: "kv:f16_no_flash",
              label: "FP16 (Flash off)",
              shortLabel: "FP16 no-FA",
              value: "f16_no_flash",
              decode: 0,
              prompt: 0,
              failed: true,
              error: String(e),
            });
          }
        }
      }
      if (kvOptions.length >= 2) {
        const g = finalizeGroup("kv", "KV Cache", kvOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          if (win.value === "q8_0" || win.value === "q4_0") {
            bestCache = win.value;
            bestFlash = true;
          } else if (win.value === "f16_no_flash") {
            bestCache = "f16";
            bestFlash = false;
          } else {
            bestCache = "f16";
            bestFlash = undefined;
          }
          currentBest = win;
        }
      }
    }

    // 3. CPU Threads group (Auto vs half physical vs all physical)
    if (hasThreadGroup && !cancelled) {
      const half = Math.ceil(threads / 2);
      const threadOptions: BenchmarkOption[] = [
        {
          id: "threads:auto",
          label: "Auto",
          shortLabel: "Auto",
          value: "auto",
          decode: currentBest.decode,
          prompt: currentBest.prompt,
          initialDecode: currentBest.initialDecode,
          initialPrompt: currentBest.initialPrompt,
          isDefault: true,
        },
      ];
      for (const n of [half, threads]) {
        if (cancelled) break;
        try {
          const t = await runSingle(`CPU Threads · ${n} threads`, {
            variant: bestVariant,
            cache: bestCache,
            flash: bestFlash,
            threads: n,
          });
          threadOptions.push({
            id: `threads:${n}`,
            label: `${n} threads`,
            shortLabel: `${n}T`,
            value: String(n),
            ...t,
          });
        } catch (e) {
          if (cancelled) break;
          threadOptions.push({
            id: `threads:${n}`,
            label: `${n} threads`,
            shortLabel: `${n}T`,
            value: String(n),
            decode: 0,
            prompt: 0,
            failed: true,
            error: String(e),
          });
        }
      }
      if (threadOptions.length >= 2) {
        const g = finalizeGroup("threads", "CPU Threads", threadOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) {
          bestThreads = win.value === "auto" ? undefined : Number(win.value);
          currentBest = win;
        }
      }
    }

    // 4. MoE Expert Placement group (only when MoE + spilling)
    if (hasMoeGroup && model.ggufMeta?.blockCount && !cancelled) {
      const halfBlocks = Math.ceil(model.ggufMeta.blockCount / 2);
      const moeOptions: BenchmarkOption[] = [
        {
          id: "moe:auto",
          label: "Auto placement",
          shortLabel: "Auto",
          value: "auto",
          decode: currentBest.decode,
          prompt: currentBest.prompt,
          initialDecode: currentBest.initialDecode,
          initialPrompt: currentBest.initialPrompt,
          isDefault: true,
        },
      ];
      try {
        const t = await runSingle(`MoE Experts · ${halfBlocks} CPU layers`, {
          variant: bestVariant,
          cache: bestCache,
          flash: bestFlash,
          threads: bestThreads,
          cpuExperts: halfBlocks,
        });
        moeOptions.push({
          id: `moe:${halfBlocks}`,
          label: `${halfBlocks} layers on CPU`,
          shortLabel: `${halfBlocks} CPU`,
          value: String(halfBlocks),
          ...t,
        });
      } catch (e) {
        if (!cancelled) {
          moeOptions.push({
            id: `moe:${halfBlocks}`,
            label: `${halfBlocks} layers on CPU`,
            shortLabel: `${halfBlocks} CPU`,
            value: String(halfBlocks),
            decode: 0,
            prompt: 0,
            failed: true,
            error: String(e),
          });
        }
      }
      if (moeOptions.length >= 2) {
        const g = finalizeGroup("moe", "MoE Experts", moeOptions);
        groups.push(g);
        const win = g.options.find((o) => o.id === g.bestOptionId && !o.failed);
        if (win) currentBest = win;
      }
    }

    if (groups.length > 0) {
      const nextSuite: BenchmarkSuiteResult = {
        version: 4,
        ctx: effectiveCtx,
        depth: activeDepth,
        measuredAt: Date.now(),
        baselineDecode: baseTiming.decode,
        bestDecode: currentBest.decode,
        groups,
      };
      writeBenchmarkSuite(cacheKey, nextSuite);
      emit({
        ...snapshot,
        revision: snapshot.revision + 1,
        lastCompletedKey: cacheKey,
      });
    }
  } catch (e) {
    if (!cancelled) {
      emit({
        ...snapshot,
        errorsByKey: {
          ...snapshot.errorsByKey,
          [cacheKey]: String(e),
        },
      });
    }
  } finally {
    emit({
      ...snapshot,
      activeRun: null,
    });
  }
}
