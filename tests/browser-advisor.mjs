import test from "node:test";
import assert from "node:assert/strict";
import { recommend, variants, fidelity } from "../src/lib/advisor/browser.ts";
import { estimateHardwareProfile } from "../src/lib/hardware.ts";
const G = 1024 ** 3;
const system = {
  ramTotalBytes: 32 * G,
  ramUsedBytes: G,
  gpus: [{ name: "RTX 4090", vramTotalMb: 24576, vramUsedMb: 0 }],
};
const file = (
  quantization,
  size,
  name = "model-" + quantization + ".gguf",
) => ({ rfilename: name, size: size * G, quantization });
const files = [file("Q4_K_M", 5), file("Q6_K", 7), file("Q8_0", 9)];
function run(list = files, pc = system, options = {}, meta = {}) {
  return recommend(
    {
      files: list,
      inferredBackend: "llama.cpp",
      ggufMeta: { contextLength: 32768, kvBytesPerTokenF16: 262144, ...meta },
    },
    pc,
    { ctx: 8192, preference: "Balanced", vision: false, ...options },
  );
}
test("preferences change the winner", () => {
  assert.equal(run().best.file.quantization, "Q6_K");
  assert.equal(
    run(files, system, { preference: "Quality" }).best.file.quantization,
    "Q8_0",
  );
  assert.equal(
    run(files, system, { preference: "Fastest" }).best.file.quantization,
    "Q4_K_M",
  );
  assert.ok(fidelity("Q8_0") > fidelity("Q3_K_M"));
});
test("split files are complete or ineligible", () => {
  const parts = [1, 2].map((i) =>
    file("Q4_K_M", i, "a-Q4_K_M-0000" + i + "-of-00002.gguf"),
  );
  assert.equal(variants(parts)[0].size, 3 * G);
  assert.equal(variants(parts)[0].incomplete, false);
  assert.equal(run(parts.slice(1)).best, undefined);
  assert.equal(run(parts.slice(0, 1)).best, undefined);
});
test("context matters and GPU capacities are never pooled", () => {
  const gpu = { name: "RTX 4060", vramTotalMb: 8192, vramUsedMb: 0 };
  const pc = { ...system, gpus: [gpu, gpu] };
  const list = [file("Q4_K_M", 6)];
  assert.equal(run(list, pc, { ctx: 1024 }).best.fit.spillsToCpu, false);
  assert.equal(run(list, pc).best.fit.spillsToCpu, true);
  assert.equal(run([file("Q4_K_M", 6.75)], pc).best.fit.spillsToCpu, true);
});
test("live pressure changes availability independently", () => {
  const busy = { ...system, gpus: [{ ...system.gpus[0], vramUsedMb: 21504 }] };
  assert.equal(
    run(files, busy).best.file.quantization,
    run().best.file.quantization,
  );
  assert.match(run(files, busy).best.note, /Offload likely/);
});
test("missing and incompatible data do not get strong badges", () => {
  assert.equal(run(files, null).best, undefined);
  assert.equal(run([file(null, 4)]).best, undefined);
  assert.equal(run([file("Q4_K_M", 100)]).best, undefined);
  assert.ok(run(files, system, {}, { expertCount: 128 }).best.uncertain);
  assert.ok(
    run(files, system, {}, { kvBytesPerTokenF16: null }).best.uncertain,
  );
});
test("CPU-only, shared memory and vision", () => {
  assert.equal(run(files, { ...system, gpus: [] }).best.tier, 1);
  assert.equal(
    run([file("Q4_K_M", 31)], {
      ...system,
      gpus: [{ name: "Radeon 780M", vramTotalMb: 8192 }],
    }).best,
    undefined,
  );
  const list = [...files, { ...file("F16", 2), fileRole: "mmproj" }];
  assert.equal(run(list, system, { vision: true }).rows.length, 3);
  assert.match(run(list, system, { vision: true }).best.note, /vision/);
});

test("benchmark correction is scoped to the hardware and offload class", () => {
  const baseline = run().rows[0].fit.estimatedTokPerSec;
  const calibration = {
    gpu: "24.0 GB VRAM (RTX 4090)",
    spill: false,
    moe: false,
    factor: 0.6,
  };
  const corrected = run(files, system, { calibration }).rows[0];
  assert.ok(
    Math.abs(corrected.fit.estimatedTokPerSec - baseline * 0.6) < 0.001,
  );
  assert.match(corrected.note, /Calibrated/);
  assert.equal(
    run(files, system, { calibration: { ...calibration, spill: true } }).rows[0]
      .fit.estimatedTokPerSec,
    baseline,
  );
});
test("no optimistic MoE speed badge when expert routing is unknown", () => {
  const pc = { ...system, gpus: [{ name: "RTX 4060", vramTotalMb: 8192 }] };
  const result = run([file("Q4_K_M", 18)], pc, {}, { expertCount: 128 });
  assert.doesNotMatch(result.best.fit.label, /Fast MoE/);
  assert.match(result.best.note, /Active experts unknown/);
});

test("dynamic quant prefixes and shard subfolders preserve MoE metadata and avoid picking Q8_0 on heavy offload", () => {
  const pc = {
    ramTotalBytes: 64 * G,
    ramUsedBytes: 16 * G,
    gpus: [{ name: "RTX 3070 Ti Laptop GPU", vramTotalMb: 8192, vramUsedMb: 1200 }],
  };
  const moeFiles = [
    { ...file("Q4_K_M", 21, "Qwen4-35B-A3B-Q4_K_M.gguf"), recommended: true },
    file("Q4_K_XL", 22, "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"),
    file("Q5_K_M", 25, "Qwen4-35B-A3B-Q5_K_M.gguf"),
    file("Q8_0", 37, "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"),
    file("Q8_0", 1, "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"),
    file(null, 20, "MXFP4_MOE/Qwen4-35B-A3B-MXFP4_MOE.gguf"),
  ];
  const moeMeta = {
    contextLength: 262144,
    kvBytesPerTokenF16: 49152,
    blockCount: 41,
    expertCount: 256,
    expertUsedCount: 8,
    routedExpertFraction: 0.9,
  };
  const result = run(moeFiles, pc, { preference: "Balanced" }, moeMeta);
  const q4 = result.rows.find((r) => r.file.rfilename === "Qwen4-35B-A3B-Q4_K_M.gguf");
  assert.ok(q4);
  assert.doesNotMatch(q4.note, /Mixed variants|Approximate KV/);
  assert.ok(q4.fit.estimatedTokPerSec > 15, `expected MoE speed > 15, got ${q4.fit.estimatedTokPerSec}`);
  assert.notEqual(result.best.file.quantization, "Q8_0");
});

test("installed local ggufMeta is used even in a genuinely mixed repo", () => {
  const pc = {
    ramTotalBytes: 64 * G,
    ramUsedBytes: 16 * G,
    gpus: [{ name: "RTX 3070 Ti Laptop GPU", vramTotalMb: 8192, vramUsedMb: 1200 }],
  };
  const mixed = [
    { ...file("Q4_K_M", 5, "Model-7B-Q4_K_M.gguf"), recommended: true },
    file("Q4_K_M", 32.5, "Model-35B-A3B-Q4_K_M.gguf"),
  ];
  const local = new Map([
    [
      "model-35b-a3b-q4_k_m.gguf",
      {
        ggufMeta: {
          contextLength: 262144,
          kvBytesPerTokenF16: 49152,
          blockCount: 41,
          expertCount: 256,
          expertUsedCount: 8,
          routedExpertFraction: 0.9,
        },
      },
    ],
  ]);
  const result = recommend(
    {
      files: mixed,
      inferredBackend: "llama.cpp",
      ggufMeta: { contextLength: 32768, kvBytesPerTokenF16: 131072 },
    },
    pc,
    { ctx: 8192, preference: "Balanced", vision: false },
    local,
  );
  const moeRow = result.rows.find((r) => r.file.rfilename === "Model-35B-A3B-Q4_K_M.gguf");
  assert.ok(moeRow);
  assert.doesNotMatch(moeRow.note, /Mixed variants|Approximate KV/);
  assert.ok(moeRow.fit.estimatedTokPerSec > 15);
});

test("ternary packings are ranked properly and carry custom-runtime warnings", () => {
  const pc = {
    ramTotalBytes: 64 * G,
    ramUsedBytes: 16 * G,
    ramBandwidthGbs: 55.3,
    gpus: [{ name: "NVIDIA GeForce RTX 3070 Ti Laptop GPU", vramTotalMb: 8192, vramUsedMb: 0 }],
  };
  const bonsai = [
    file("Q2_0", 7.1, "Ternary-Bonsai-2-27B-Q2_0.gguf"),
    file("PTQ1_0", 5.5, "Ternary-Bonsai-2-27B-PTQ1_0.gguf"),
    file("PQ2_0", 6.7, "Ternary-Bonsai-2-27B-PQ2_0.gguf"),
    file("F16", 50.1, "Ternary-Bonsai-2-27B-F16.gguf"),
  ];
  const result = run(
    bonsai,
    pc,
    { ctx: 8192, preference: "Balanced" },
    { contextLength: 32768, kvBytesPerTokenF16: 131072, blockCount: 64, totalParams: 27e9 },
  );
  assert.equal(result.best.file.quantization, "PTQ1_0");
  assert.ok(
    result.best.fit.warnings.some((w) => /custom llama\.cpp/i.test(w)),
    "expected custom runtime warning for PTQ1_0",
  );
  const q2 = result.rows.find((r) => r.file.quantization === "Q2_0");
  assert.ok(
    q2.fit.warnings.some((w) => /CPU dequantization/i.test(w)),
    "expected CPU dequantization warning for Q2_0 partial offload",
  );
});

test("unknown quant falls back to bits-per-weight when totalParams is known", () => {
  const result = run(
    [file(null, 5.5, "FutureModel-27B-CUSTOM1.gguf")],
    system,
    { ctx: 8192, preference: "Balanced" },
    { totalParams: 27e9 },
  );
  assert.ok(result.best);
  assert.equal(result.best.uncertain, true);
  assert.ok(fidelity(null, 5.5 * G, 27e9) > 0.15);
});

test("hardware profile distinguishes laptop GPU tiers and uses detected RAM bandwidth", () => {
  const laptop3070Ti = estimateHardwareProfile({
    ramTotalBytes: 64 * G,
    ramUsedBytes: 0,
    ramBandwidthGbs: 55.3,
    gpus: [{ name: "NVIDIA GeForce RTX 3070 Ti Laptop GPU", vramTotalMb: 8192 }],
  });
  const laptop4060 = estimateHardwareProfile({
    ramTotalBytes: 32 * G,
    ramUsedBytes: 0,
    gpus: [{ name: "NVIDIA GeForce RTX 4060 Laptop GPU", vramTotalMb: 8192 }],
  });
  assert.equal(laptop3070Ti.gpuBandwidthGbs, 448);
  assert.equal(laptop3070Ti.ramBandwidthGbs, 55.3);
  assert.equal(laptop4060.gpuBandwidthGbs, 256);
  assert.equal(laptop4060.ramBandwidthGbs, 40);
});
