export type ConcurrencyMode = "single" | "byTask" | "concurrent";
export type ModelConcurrency = "auto" | "coexist" | "exclusive";
export type GpuFitMode = "auto" | "off";
export type KvCachePreset =
  | "q8_0"
  | "q5"
  | "q4_0"
  | "q2"
  | "nvfp4"
  | "turbo4"
  | "turbo4-3"
  | "turbo3"
  | "turbo4-2"
  | "turbo3-2"
  | "turbo2";
export type RustingStrataGpuBackend = "cuda" | "vulkan" | "hip";
export type RustingStrataPleRows = "auto" | "ram" | "disk";
export type BetelgeuseProfile = "qwen4-fast" | "qwen4-basinkv" | "glimmer" | "generic";
export type BetelgeuseGlimmerMode = "base" | "da2" | "agent" | "solo";
export type AudioCppComputeBackend = "cuda" | "vulkan" | "cpu" | "cpu-optimized" | "hip";

export interface RustingStrataOptions {
  gpuBackend?: RustingStrataGpuBackend | null;
  kvHost?: boolean | null;
  vramMarginMb?: number | null;
  mtpDrafts?: number | null;
  pleRows?: RustingStrataPleRows | null;
  arena?: boolean | null;
  enableWebui?: boolean | null;
}

export interface BetelgeuseOptions {
  profile?: BetelgeuseProfile | null;
  moeCacheMib?: number | null;
  moeCacheCpuShare?: number | null;
  kvHostMib?: number | null;
  glimmerMode?: BetelgeuseGlimmerMode | null;
  draftPath?: string | null;
  plePath?: string | null;
  prefillUbatch?: number | null;
  prefillMinTokens?: number | null;
  enableDashboard?: boolean | null;
}

export interface RustingStrataCalibrationInfo {
  exists: boolean;
  path: string;
  backend: string;
  schema?: number | null;
  arch?: string | null;
  gpu?: string | null;
  ctx?: number | null;
  bytes?: number | null;
  staleSize: boolean;
  chunk?: number | null;
  mtp?: number | null;
  shortThreshold?: number | null;
  threads?: number | null;
  avxVnni?: number | null;
  prefillTokS?: number | null;
  decodeTokS?: number | null;
  score?: number | null;
  samplesUsed?: number | null;
  stopReason?: string | null;
  elapsedMs?: number | null;
  modifiedAt?: number | null;
}

export interface RustingStrataCalibrateRequest {
  modelId: string;
  variant: string;
  ctx?: number | null;
  kv?: string | null;
  gpuBackend?: RustingStrataGpuBackend | null;
  vramMarginMb?: number | null;
  pleRows?: RustingStrataPleRows | null;
  arena?: boolean | null;
  samples?: number | null;
  minutes?: number | null;
  tasks?: string[] | null;
}

export interface RustingStrataCalibrationProgressEvent {
  modelId: string;
  line: string;
}

export interface AudioCppOptions {
  family?: string | null;
  audioTask?: string | null;
  computeBackend?: AudioCppComputeBackend | null;
  voiceId?: string | null;
  instruct?: string | null;
  language?: string | null;
  voiceRef?: string | null;
  referenceText?: string | null;
  threads?: number | null;
}

export interface AudioSpeechTestRequest {
  requestId: string;
  modelId: string;
  input: string;
  voice?: string | null;
  instruct?: string | null;
  language?: string | null;
  voiceRef?: string | null;
  referenceText?: string | null;
}

export interface AudioSpeechTestResult {
  modelId: string;
  audioBase64: string;
  mimeType: string;
  sizeBytes: number;
  latencyMs: number;
}

export interface AudioTranscriptionTestRequest {
  requestId: string;
  modelId: string;
  filePath: string;
  language?: string | null;
}

export interface AudioTranscriptionTestResult {
  modelId: string;
  text: string;
  latencyMs: number;
}

export interface AudioModelLiveInfo {
  loaded: boolean;
  voices: string[];
  requestOptions: string[];
  requiredOptions: string[];
  languages: string[];
  supportsVoiceId: boolean;
  supportsLanguage: boolean;
  supportsInstruct: boolean;
  supportsVoiceRef: boolean;
}

export interface AudioCppSpecMeta {
  tasks: string[];
  capabilities: string[];
  requestOptions: string[];
  requiredOptions: string[];
  languages: string[];
}

export interface BackendCliCaps {
  tuning?: number;
  supportsFit: boolean;
  supportsFaValue: boolean;
  supportsKvQuant: boolean;
  supportsMmproj: boolean;
}

export interface MmprojCandidate {
  path: string;
  fileName: string;
  sizeBytes: number;
}

export interface DraftCandidate {
  path: string;
  fileName: string;
  sizeBytes: number;
  kind: "dflash2" | "solospec" | "draft" | string;
}

export interface GgufMemoryMeta {
  tensors?: { elements:number; bytes:number; expertBytes:number; lookupBytes:number; byType:Record<string,number>; fileType:number|null; layers:Record<string,number> } | null;
  architecture: string | null;
  contextLength: number | null;
  blockCount: number | null;
  kvBytesPerTokenF16: number | null;
  slidingWindow: number | null;
  embeddingLength?: number | null;
  feedForwardLength?: number | null;
  expertCount?: number | null;
  expertUsedCount?: number | null;
  expertFeedForwardLength?: number | null;
  expertSharedFeedForwardLength?: number | null;
  loopCount?: number | null;
  loopStart?: number | null;
  loopEnd?: number | null;
  recurrentLayerCount?: number | null;
  totalParams?: number | null;
  activeParamsPerToken?: number | null;
  routedExpertFraction?: number | null;
  audiocppFamily?: string | null;
  audiocppCategory?: string | null;
  audiocppSpec?: AudioCppSpecMeta | null;
}

export interface AppSettings {
  modelsDir: string;
  extraModelDirs: string[];
  backendsDir: string;
  llamaSwapPath: string;
  listenHost: string;
  listenPort: number;
  defaultTtlSecs: number;
  autoStartRouter: boolean;
  sessionOnly: boolean;
  preferredVariants: Record<string, string>;
  startRouterOnWindowsStartup: boolean;
  hfToken: string;
  showTechnicalDetails: boolean;
  concurrencyMode: ConcurrencyMode;
  autoCheckUpdates: boolean;
  skippedUpdateVersion: string | null;
  mcpEnabled: boolean;
  mcpPort: number;
  mcpToken: string;
}

export interface McpServerStatus {
  running: boolean;
  enabled: boolean;
  port: number;
  endpointUrl: string;
  requiresAuth: boolean;
  error: string | null;
}

export interface VariantRuntimeStatus {
  level: "ready" | "warning" | string;
  message: string;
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
  runtimeStatus: VariantRuntimeStatus | null;
  cliCaps?: BackendCliCaps | null;
}

export interface BackendCardView {
  autoVariant: string | null;
  id: string;
  name: string;
  category: "router" | "llm" | "tts" | "stt" | "audio" | "image" | string;
  subtitle: string;
  repo: string;
  license: string;
  primaryBinary: string;
  routable: boolean;
  runtimeNote: string | null;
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
  parallelSlots: number | null;
  ctxSize: number | null;
  gpuLayers: number | null;
  gpuFitMode: GpuFitMode;
  kvCachePreset: KvCachePreset | null;
  mmprojPath: string | null;
  rustingstrata?: RustingStrataOptions | null;
  betelgeuse?: BetelgeuseOptions | null;
  audiocpp?: AudioCppOptions | null;
  detectedAudioFamily?: string | null;
  detectedAudioTask?: string | null;
  detectedAudioVariant?: string | null;
  detectedMmprojPath: string | null;
  detectedMmprojSizeBytes: number;
  availableMmprojFiles: MmprojCandidate[];
  detectedDraftPath?: string | null;
  detectedDraftKind?: string | null;
  availableDraftFiles?: DraftCandidate[];
  ggufMeta: GgufMemoryMeta | null;
  extraArgs: string;
  ttlSecs: number | null;
  customCmd: string | null;
  concurrency: ModelConcurrency;
  preloadOnStart: boolean;
  hasInstalledBackend: boolean;
  routable: boolean;
  backendNote: string | null;
}

export interface ModelOverride {
  id: string;
  favorite: boolean;
  backendId: string | null;
  variantId: string | null;
  parallelSlots: number | null;
  ctxSize: number | null;
  gpuLayers: number | null;
  gpuFitMode?: GpuFitMode | null;
  kvCachePreset?: KvCachePreset | null;
  mmprojPath?: string | null;
  rustingstrata?: RustingStrataOptions | null;
  betelgeuse?: BetelgeuseOptions | null;
  audiocpp?: AudioCppOptions | null;
  extraArgs: string;
  ttlSecs: number | null;
  customCmd: string | null;
  task: string | null;
  concurrency: ModelConcurrency | null;
  preloadOnStart: boolean;
}

export type HfArchitectureMode = "any" | "moe" | "dense";

export interface HfSearchFilters {
  architectureMode?: HfArchitectureMode;
  minParamsB?: number | null;
  maxParamsB?: number | null;
  minContext?: number | null;
  author?: string | null;
  hideGated?: boolean;
  updatedWithinDays?: number | null;
  requireThinking?: boolean;
  requireTools?: boolean;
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
  gated?: boolean;
  architecture?: string | null;
  isMoe?: boolean | null;
  totalParams?: number | null;
  contextLength?: number | null;
  supportsThinking?: boolean;
  supportsTools?: boolean;
}

export type HfFileRole = "model" | "mmproj" | "auxiliary" | "bundle";

export interface HfFileEntry {
  rfilename: string;
  size: number;
  quantization: string | null;
  recommended: boolean;
  fileRole?: HfFileRole | string;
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
  gated?: boolean;
  accessBlocked?: boolean;
  ggufMeta?: GgufMemoryMeta | null;
  files: HfFileEntry[];
}

export interface DetectedModelDir {
  label: string;
  path: string;
  exists: boolean;
  alreadyAdded: boolean;
}

export interface RunningModelInfo {
  id: string;
  state: string;
}

export interface RouterStatus {
  running: boolean;
  managedByTonic: boolean;
  endpointUrl: string;
  uiUrl: string;
  listenHost?: string;
  listenPort?: number;
  uptimeSecs?: number | null;
  binaryPath: string | null;
  version: string | null;
  runningModels: string[];
  runningModelStates?: RunningModelInfo[];
  configPath: string;
}

export interface ModelTestResult {
  modelId: string;
  latencyMs: number;
  promptMs?: number | null;
  generationMs?: number | null;
  statusCode: number;
  reply: string;
  promptTokens?: number | null;
  completionTokens?: number | null;
  tokensPerSec?: number | null;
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

export interface TrackedDownload extends DownloadProgressEvent {
  speedBps?: number;
  etaSecs?: number;
  updatedAtMs?: number;
}

export type AppUpdatePhase =
  | "idle"
  | "checking"
  | "available"
  | "downloading"
  | "verifying"
  | "ready"
  | "installing"
  | "up_to_date"
  | "error";

export interface AppUpdateInfo {
  currentVersion: string;
  version: string;
  publishedAt: string | null;
  notes: string;
  releaseUrl: string;
}

export interface AppUpdateState {
  phase: AppUpdatePhase;
  currentVersion: string;
  isDevBuild: boolean;
  lastCheckedAt: string | null;
  downloadedBytes: number;
  totalBytes: number;
  info: AppUpdateInfo | null;
  error: string | null;
  releasesUrl: string;
}

export interface TrackedAppUpdate extends AppUpdateState {
  speedBps?: number;
  etaSecs?: number;
  updatedAtMs?: number;
}

export interface GpuInfo {
  name: string;
  vendor: string;
  vramUsedMb: number | null;
  vramTotalMb: number | null;
  utilizationPct: number | null;
  memoryUtilizationPct?: number | null;
  temperatureC: number | null;
  powerDrawW?: number | null;
  powerLimitW?: number | null;
  driverVersion?: string | null;
  cudaVersion?: string | null;
  telemetryLive?: boolean;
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
  vramMb?: number | null;
  cpuUsagePct?: number;
  cmd: string;
  managedByTonic: boolean;
  role?: "router" | "worker" | string;
}

export interface TelemetrySample {
  ts: number;
  cpuPct: number;
  ramPct: number;
  gpuVramPcts: number[];
  gpuUtilPcts: (number | null)[];
}

export interface SystemSnapshot {
  cpuName?: string; physicalCores?: number; logicalCores?: number;
  osName: string;
  cpuUsagePct: number;
  ramUsedBytes: number;
  ramTotalBytes: number;
  ramBandwidthGbs?: number | null;
  gpus: GpuInfo[];
  storage: DiskStorageInfo;
  inferenceProcesses: RunningInferenceProcess[];
}

export interface ChatImageAttachment {
  id: string;
  name: string;
  mimeType: string;
  dataUrl: string;
}

export interface ChatMetrics {
  promptTokens?: number | null;
  completionTokens?: number | null;
  tokensPerSec?: number | null;
  ttftMs?: number | null;
  durationMs?: number | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  reasoning?: string | null;
  images: ChatImageAttachment[];
  createdAt: string;
  modelId?: string | null;
  metrics?: ChatMetrics | null;
  error?: string | null;
}

export interface ModelDefaultSampling {
  temperature: number | null;
  topP: number | null;
  minP: number | null;
  topK: number | null;
  repeatPenalty: number | null;
  presencePenalty: number | null;
}

export interface ModelCapabilities {
  modelId: string;
  source: "live" | "gguf" | "unknown" | string;
  architecture: string | null;
  contextLength: number | null;
  supportsThinking: boolean;
  supportsEnableThinking: boolean;
  supportsReasoningEffort: boolean;
  reasoningEffortLevels: string[];
  reasoningEffortRejected: string[];
  supportsSystemRole: boolean;
  supportsVision: boolean;
  defaultSampling: ModelDefaultSampling;
}

export interface ChatParams {
  systemPrompt: string;
  temperature: number | null;
  topP: number | null;
  minP: number | null;
  topK: number | null;
  repeatPenalty: number | null;
  presencePenalty: number | null;
  maxTokens: number | null;
  seed: number | null;
  enableThinking?: boolean | null;
  reasoningEffort?: string | null;
  reasoningBudgetTokens?: number | null;
}

export const DEFAULT_CHAT_PARAMS: ChatParams = {
  systemPrompt: "",
  temperature: null,
  topP: null,
  minP: null,
  topK: null,
  repeatPenalty: null,
  presencePenalty: null,
  maxTokens: null,
  seed: null,
  enableThinking: null,
  reasoningEffort: null,
  reasoningBudgetTokens: null,
};

export interface ChatConversation {
  id: string;
  title: string;
  modelId: string | null;
  params: ChatParams;
  messages: ChatMessage[];
  createdAt: string;
  updatedAt: string;
}

export interface ChatConversationSummary {
  id: string;
  title: string;
  modelId: string | null;
  messageCount: number;
  createdAt: string;
  updatedAt: string;
}

export interface ChatStreamRequest {
  streamId: string;
  modelId: string;
  messages: ChatMessage[];
  params: ChatParams;
}

export interface ChatStreamEvent {
  streamId: string;
  kind: "status" | "delta" | "reasoning" | "done" | "error" | "cancelled";
  content: string | null;
  metrics: ChatMetrics | null;
  error: string | null;
}

export type AppTab = "chat" | "models" | "backends" | "monitor" | "settings";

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

export function formatSpeed(bps?: number): string {
  if (!bps || bps <= 0) return "";
  return `${formatBytes(bps)}/s`;
}

export function formatEta(secs?: number): string {
  if (!secs || !Number.isFinite(secs) || secs <= 0) return "";
  if (secs < 60) return `${Math.ceil(secs)}s left`;
  const mins = Math.floor(secs / 60);
  const rem = Math.ceil(secs % 60);
  if (mins < 60) return `${mins}m ${rem}s left`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ${mins % 60}m left`;
}

export function formatCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}
