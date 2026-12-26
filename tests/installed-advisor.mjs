import test from "node:test";
import assert from "node:assert/strict";
import { plan } from "../src/lib/advisor/plan.ts";
import {
  placedBytes,
  budget,
  MiB,
  memoryFor,
} from "../src/lib/advisor/memory.ts";
const system = {
  ramTotalBytes: 65536 * MiB,
  ramUsedBytes: 32000 * MiB,
  gpus: [{ name: "RTX", vramTotalMb: 8192, vramUsedMb: 2048 }],
};
const model = {
  sizeBytes: 4400 * MiB,
  backendId: "llama.cpp",
  ggufMeta: { contextLength: 32768, kvBytesPerTokenF16: 131072 },
};
const caps = { supportsFaValue: true, supportsKvQuant: true, tuning: 32767 };
function advise(
  goal,
  hw = system,
  features = caps,
  variant = "cuda-13.5",
  m = model,
) {
  return plan(m, hw, "chat", goal, features, variant, "__disabled__");
}
test("budget uses total capacity minus reserve and ignores live usage", () => {
  assert.equal(budget(system).gpu, 7168 * MiB);
  assert.equal(budget(system).ram, 65536 * MiB);
  assert.equal(
    budget({
      ...system,
      ramUsedBytes: 60000 * MiB,
      gpus: [{ name: "RTX", vramTotalMb: 8192, vramUsedMb: 7500 }],
    }).gpu,
    7168 * MiB,
  );
});
test("multi GPU budgets are not pooled", () =>
  assert.equal(
    budget({ ...system, gpus: [...system.gpus, ...system.gpus] }).gpu,
    7168 * MiB,
  ));
test("quality preserves default precision", () =>
  assert.equal(advise("Quality").kvPreset, ""));
test("speed can reduce context", () =>
  assert.ok(
    advise("Speed", {
      ...system,
      gpus: [{ name: "RTX", vramTotalMb: 6144, vramUsedMb: 0 }],
    }).ctx < 8192,
  ));
test("compression requires both cache flags and verified flash", () => {
  for (const bit of [12, 13, 14])
    assert.equal(
      advise("Low memory", system, { ...caps, tuning: 32767 ^ (1 << bit) })
        .kvPreset,
      "",
    );
  assert.equal(advise("Low memory").kvPreset, "q4_0");
});
test("CPU and unknown hardware", () => {
  assert.equal(advise("Low memory", system, caps, "cpu").hw.gpu, 0);
  assert.equal(advise("Balanced", null, null).confidence, "Low");
});
test("native context and throughput slots", () => {
  assert.equal(advise("Long context").ctx, 32768);
  assert.equal(advise("Throughput").slots, 2);
});
test("unknown geometry and recurrent-only KV are different", () => {
  assert.equal(memoryFor(0, null, 8192).kvBytes, 1024 * MiB);
  assert.equal(memoryFor(0, { kvBytesPerTokenF16: 0 }, 8192).kvBytes, 0);
});
test("MoE loading hint depends on total RAM", () => {
  const m = {
    ...model,
    sizeBytes: 12000 * MiB,
    ggufMeta: { ...model.ggufMeta, expertCount: 64 },
  };
  assert.ok(advise("Balanced", system, caps, "cuda", m).loadCandidate);
  assert.ok(
    !advise(
      "Balanced",
      { ...system, ramTotalBytes: 16384 * MiB },
      caps,
      "cuda",
      m,
    ).loadCandidate,
  );
});

test("asymmetric cache and manual layers", () => {
  const m = memoryFor(1024, null, 8192, "", 0, true, 1, "--cache-type-k q8_0");
  assert.equal(m.kvBytes, 784 * MiB);
  assert.equal(
    placedBytes(
      m,
      { blockCount: 2, tensors: { layers: { 0: 200, 1: 750 } } },
      1,
    ),
    750 + m.kvBytes / 2 + m.overheadBytes,
  );
});

import {
  nativePlacement,
  correction,
  regime,
  calibration,
} from "../src/lib/advisor/placement.ts";
test("fit overrides can place experts on CPU even with all layers selected", () => {
  assert.equal(nativePlacement("-ngl -1", 32).full, true);
  assert.equal(nativePlacement("-ngl 33 -ot experts=CPU", 32).full, false);
  assert.equal(nativePlacement("-ngl 15", 32).full, false);
  assert.equal(nativePlacement("unknown", 32), undefined);
});
test("calibration excludes the tested file and shrinks sparse evidence", () => {
  const db = new Map();
  globalThis.localStorage = {
    getItem: (k) => db.get(k),
    setItem: (k, v) => db.set(k, v),
  };
  calibration("device", "a", 2);
  assert.equal(calibration("device", "a"), 1);
  assert.ok(calibration("device", "b") > 1 && calibration("device", "b") < 1.5);
  assert.equal(calibration("other", "b"), 1);
  assert.equal(correction([NaN, -1]), 1);
  assert.notEqual(regime(true, true, 42), regime(false, true, 42));
  delete globalThis.localStorage;
});
