export interface AppSettings {
  modelsDir: string;
  extraModelDirs: string[];
  backendsDir: string;
  llamaSwapPath: string;
  listenHost: string;
  listenPort: number;
  defaultTtlSecs: number;
  autoStartRouter: boolean;
  hfToken: string;
  showTechnicalDetails: boolean;
}

export interface BackendVariantView {
  id: string;
  label: string;
  runtimeKind: string;
  description: string;
  recommendedVendor: string | null;
  latestVersion: string | null;
  assetName: string | null;
  assetSize: number | null;
  companionAssetName: string | null;
  installed: boolean;
  installedVersion: string | null;
  installDir: string | null;
  executablePath: string | null;
  updateAvailable: boolean;
  externalDetected: boolean;
}

export interface BackendCardView {
  id: string;
  name: string;
  category: "router" | "llm" | "audio" | "image" | string;
  subtitle: string;
  repo: string;
  license: string;
  primaryBinary: string;
  releaseUrl: string | null;
  variants: BackendVariantView[];
}

export interface CustomBackend {
  id: string;
  name: string;
  category: string;
  executablePath: string;
  argsTemplate: string;
  checkEndpoint: string;
  supportedExtensions: string[];
  description: string;
}

export interface BackendsPayload {
  catalog: BackendCardView[];
  custom: CustomBackend[];
}

export interface LocalModel {
  id: string;
  name: string;
  filePath: string;
  sizeBytes: number;
  backendId: string;
  task: string;
  quantization: string | null;
  format: string;
  sourceDir: string;
  favorite: boolean;
  variantId: string | null;
  ctxSize: number | null;
  gpuLayers: number | null;
  extraArgs: string;
  ttlSecs: number | null;
  customCmd: string | null;
  hasInstalledBackend: boolean;
}

export interface ModelOverride {
  id: string;
  favorite: boolean;
  backendId: string | null;
  variantId: string | null;
  ctxSize: number | null;
  gpuLayers: number | null;
  extraArgs: string;
  ttlSecs: number | null;
  customCmd: string | null;
  task: string | null;
}

export interface HfModelSummary {
  id: string;
  author: string;
  downloads: number;
  likes: number;
  pipelineTag: string | null;
  tags: string[];
  lastModified: string | null;
  inferredBackend: string;
  inferredTask: string;
}

export interface HfFileEntry {
  rfilename: string;
  size: number;
  quantization: string | null;
  recommended: boolean;
}

export interface HfModelDetail {
  id: string;
  author: string;
  downloads: number;
  likes: number;
  pipelineTag: string | null;
  tags: string[];
  inferredBackend: string;
  inferredTask: string;
  files: HfFileEntry[];
}

export interface DetectedModelDir {
  label: string;
  path: string;
  exists: boolean;
  alreadyAdded: boolean;
}

export interface RouterStatus {
  running: boolean;
  managedByTonic: boolean;
  endpointUrl: string;
  uiUrl: string;
  binaryPath: string | null;
  version: string | null;
  runningModels: string[];
  configPath: string;
}

export interface LogLine {
  timestamp: string;
  level: string;
  message: string;
}

export interface DownloadProgressEvent {
  id: string;
  kind: "backend" | "model" | string;
  label: string;
  downloadedBytes: number;
  totalBytes: number;
  status: "downloading" | "extracting" | "done" | "error" | "cancelled" | string;
  error: string | null;
}

export interface GpuInfo {
  name: string;
  vendor: string;
  vramUsedMb: number | null;
  vramTotalMb: number | null;
  utilizationPct: number | null;
  temperatureC: number | null;
}

export interface DiskStorageInfo {
  mountPoint: string;
  usedBytes: number;
  totalBytes: number;
}

export interface RunningInferenceProcess {
  pid: number;
  name: string;
  memoryMb: number;
  cmd: string;
}

export interface SystemSnapshot {
  osName: string;
  cpuUsagePct: number;
  ramUsedBytes: number;
  ramTotalBytes: number;
  gpus: GpuInfo[];
  storage: DiskStorageInfo;
  inferenceProcesses: RunningInferenceProcess[];
}

export type AppTab = "models" | "backends" | "monitor" | "settings";

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val >= 100 || idx === 0 ? val.toFixed(0) : val.toFixed(1)} ${units[idx]}`;
}

export function formatCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}
