export function nativePlacement(raw: string, blocks?: number | null) {
  const match = raw.match(
    /(?:^|\s)(?:-ngl|--gpu-layers)\s+(-?\d+|all)(?=\s|$)/,
  );
  if (!match || !blocks) return;
  const layers = match[1] === "all" ? -1 : Number(match[1]);
  if (layers < -1) return;
  const cpuOverrides = /(?:-ot|--override-tensor)\s+.*=CPU/i.test(raw);
  return {
    full: !cpuOverrides && (layers === -1 || layers > blocks),
    layers,
    cpuOverrides,
  };
}

// Combine independent hardware observations in log space. Limit influence of
// single short runs and isolate sparse, dense and launch-bound workloads.
export function regime(moe: boolean, spill: boolean, weightBytes: number) {
  return (
    (moe ? "sparse" : "dense") +
    (spill ? "-hybrid" : weightBytes < 2 ** 31 ? "-small" : "-resident")
  );
}
export function correction(samples: number[]) {
  const valid = samples
    .filter((n) => Number.isFinite(n) && n > 0)
    .map((x) => Math.log(Math.min(2, Math.max(0.5, x))))
    .sort((a, b) => a - b);
  const n = valid.length;
  if (!n) return 1;
  return Math.exp(
    (((valid[Math.floor((n - 1) / 2)] + valid[Math.floor(n / 2)]) / 2) * n) /
      (n + 2),
  );
}
type RecordRow = { source: string; ratio: number };
export function calibration(key: string, source: string, ratio?: number) {
  try {
    const id = "tonic-hardware-v2:" + key;
    const rows: RecordRow[] = JSON.parse(localStorage.getItem(id) ?? "[]");
    const others = rows
      .filter((r) => r.source !== source && Number.isFinite(r.ratio))
      .slice(-15);
    if (ratio && Number.isFinite(ratio))
      localStorage.setItem(id, JSON.stringify([...others, { source, ratio }]));
    return correction(others.map((r) => r.ratio));
  } catch {
    return 1;
  }
}
