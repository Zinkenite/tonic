import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AppSettings,
  AppUpdateState,
  AudioModelLiveInfo,
  AudioSpeechTestRequest,
  AudioSpeechTestResult,
  AudioTranscriptionTestRequest,
  AudioTranscriptionTestResult,
  BackendsPayload,
  ChatConversation,
  ChatConversationSummary,
  ChatStreamEvent,
  ChatStreamRequest,
  CustomBackend,
  DetectedModelDir,
  DownloadProgressEvent,
  HfModelDetail,
  HfModelSummary,
  HfSearchFilters,
  LocalModel,
  LogLine,
  McpServerStatus,
  ModelCapabilities,
  ModelOverride,
  ModelTestResult,
  RouterStatus,
  RustingStrataCalibrateRequest,
  RustingStrataCalibrationInfo,
  RustingStrataCalibrationProgressEvent,
  SystemSnapshot,
} from "./types";

export const api = {
  getSettings: () => invoke<AppSettings>("get_settings"),
  saveSettings: (settings: AppSettings) =>
    invoke<AppSettings>("save_settings", { settings }),
  getMcpStatus: () => invoke<McpServerStatus>("get_mcp_status"),

  listBackends: (forceRefresh = false, localOnly = false) =>
    invoke<BackendsPayload>("list_backends", { forceRefresh, localOnly }),
  advisorTrial: (trial: {
    id: string;
    backend?: string;
    variant: string;
    ctx: number;
    cache:
      | "f16"
      | "q8_0"
      | "q5"
      | "q4_0"
      | "q2"
      | "turbo4"
      | "turbo4-3"
      | "turbo3"
      | "turbo4-2"
      | "turbo3-2"
      | "turbo2";
    benchmark: boolean;
    threads?: number;
    flash?: boolean;
    noMap?: boolean;
    cpuExperts?: number;
    gpuLayers?: number;
    depth?: number;
    promptTokens?: number;
    genTokens?: number;
    reps?: number;
    gpuBackend?: string;
    kvHost?: boolean;
    vramMarginMb?: number;
    mtpDrafts?: number;
    pleRows?: string;
    arena?: boolean;
  }) => invoke<string>("advisor_trial", { trial }),
  advisorCancelTrial: () => invoke<void>("advisor_cancel_trial"),
  rustingstrataGetCalibration: (modelId: string, gpuBackend?: string | null) =>
    invoke<RustingStrataCalibrationInfo>("rustingstrata_get_calibration", {
      modelId,
      gpuBackend: gpuBackend || null,
    }),
  rustingstrataCalibrate: (request: RustingStrataCalibrateRequest) =>
    invoke<RustingStrataCalibrationInfo>("rustingstrata_calibrate", { request }),
  rustingstrataDeleteCalibration: (modelId: string, gpuBackend?: string | null) =>
    invoke<RustingStrataCalibrationInfo>("rustingstrata_delete_calibration", {
      modelId,
      gpuBackend: gpuBackend || null,
    }),
  onRustingStrataCalibrateProgress: (
    handler: (ev: RustingStrataCalibrationProgressEvent) => void,
  ): Promise<UnlistenFn> =>
    listen<RustingStrataCalibrationProgressEvent>(
      "rustingstrata-calibrate-progress",
      (event) => handler(event.payload),
    ),
  probeBackend: (backendId: string, variantId: string) => invoke<string>("probe_backend", { backendId, variantId }),
  setupBasaltRuntime: () => invoke<string>("setup_basalt_runtime"),
  installBackendVariant: (backendId: string, variantId: string) =>
    invoke("install_backend_variant", { backendId, variantId }),
  uninstallBackendVariant: (backendId: string, variantId: string) =>
    invoke<void>("uninstall_backend_variant", { backendId, variantId }),
  addCustomBackend: (backend: CustomBackend) =>
    invoke<CustomBackend[]>("add_custom_backend", { backend }),
  removeCustomBackend: (backendId: string) =>
    invoke<CustomBackend[]>("remove_custom_backend", { backendId }),

  scanLocalModels: (forceRefresh = true) => invoke<LocalModel[]>("scan_local_models", { forceRefresh }),
  saveModelOverride: (modelOverride: ModelOverride) =>
    invoke<void>("save_model_override", { modelOverride }),
  deleteLocalModel: (modelId: string, filePath: string) =>
    invoke<void>("delete_local_model", { modelId, filePath }),
  detectExistingModelDirs: () =>
    invoke<DetectedModelDir[]>("detect_existing_model_dirs"),
  testHfToken: (token: string) => invoke<string>("test_hf_token", { token }),

  searchHuggingFace: (
    query: string,
    formatFilter: string,
    sort: string,
    limit = 24,
    taskFilter?: string,
    filters?: HfSearchFilters | null
  ) =>
    invoke<HfModelSummary[]>("search_huggingface", {
      query,
      formatFilter,
      sort,
      limit,
      taskFilter: taskFilter && taskFilter !== "all" ? taskFilter : null,
      filters: filters ?? null,
    }),
  getHfModelDetail: (repoId: string) =>
    invoke<HfModelDetail>("get_hf_model_detail", { repoId }),
  downloadHfFile: (repoId: string, filename: string, expectedSize: number) =>
    invoke<string>("download_hf_file", { repoId, filename, expectedSize }),
  downloadHfRepoBundle: (repoId: string) =>
    invoke<string>("download_hf_repo_bundle", { repoId }),
  cancelDownload: (downloadId: string) =>
    invoke<void>("cancel_download", { downloadId }),

  testAudioSpeech: (request: AudioSpeechTestRequest) =>
    invoke<AudioSpeechTestResult>("test_audio_speech", { request }),
  testAudioTranscription: (request: AudioTranscriptionTestRequest) =>
    invoke<AudioTranscriptionTestResult>("test_audio_transcription", {
      request,
    }),
  cancelAudioTest: (requestId: string) =>
    invoke<void>("cancel_audio_test", { requestId }),
  getAudioModelInfo: (modelId: string) =>
    invoke<AudioModelLiveInfo>("get_audio_model_info", { modelId }),
  saveAudioBytes: (path: string, audioBase64: string) =>
    invoke<void>("save_audio_bytes", { path, audioBase64 }),

  getRouterStatus: () => invoke<RouterStatus>("get_router_status"),
  startRouter: (restart = false) => invoke<RouterStatus>("start_router", { restart }),
  stopRouter: () => invoke<RouterStatus>("stop_router"),
  loadModel: (modelId: string) => invoke<string>("load_model", { modelId }),
  cancelModelLoad: (modelId: string) => invoke<void>("cancel_model_load", { modelId }),
  unloadModel: (modelId: string) => invoke<void>("unload_model", { modelId }),
  unloadAllModels: () => invoke<void>("unload_all_models"),
  getGeneratedConfigYaml: () => invoke<string>("get_generated_config_yaml"),
  getModelConfigYaml: (modelId: string) =>
    invoke<string>("get_model_config_yaml", { modelId }),
  testModelInference: (modelId: string, prompt: string) =>
    invoke<ModelTestResult>("test_model_inference", { modelId, prompt }),
  getRouterLogs: () => invoke<LogLine[]>("get_router_logs"),
  clearRouterLogs: () => invoke<void>("clear_router_logs"),

  getSystemSnapshot: () => invoke<SystemSnapshot>("get_system_snapshot"),
  killInferenceProcess: (pid: number) =>
    invoke<void>("kill_inference_process", { pid }),
  openInExplorer: (path: string) => invoke<void>("open_in_explorer", { path }),

  listConversations: () =>
    invoke<ChatConversationSummary[]>("list_conversations"),
  getConversation: (id: string) =>
    invoke<ChatConversation>("get_conversation", { id }),
  saveConversation: (conversation: ChatConversation) =>
    invoke<void>("save_conversation", { conversation }),
  deleteConversation: (id: string) =>
    invoke<void>("delete_conversation", { id }),
  chatStreamStart: (request: ChatStreamRequest) =>
    invoke<void>("chat_stream_start", { request }),
  chatStreamCancel: (streamId: string) =>
    invoke<void>("chat_stream_cancel", { streamId }),
  getModelCapabilities: (modelId: string) =>
    invoke<ModelCapabilities>("get_model_capabilities", { modelId }),

  getAppUpdateState: () => invoke<AppUpdateState>("get_app_update_state"),
  checkForAppUpdate: (silent = false) =>
    invoke<AppUpdateState>("check_for_app_update", { silent }),
  downloadAppUpdate: () => invoke<AppUpdateState>("download_app_update"),
  cancelAppUpdateDownload: () =>
    invoke<AppUpdateState>("cancel_app_update_download"),
  installAppUpdate: () => invoke<void>("install_app_update"),

  onDownloadProgress: (
    cb: (ev: DownloadProgressEvent) => void
  ): Promise<UnlistenFn> =>
    listen<DownloadProgressEvent>("download-progress", (e) => cb(e.payload)),
  onRouterLog: (cb: (line: LogLine) => void): Promise<UnlistenFn> =>
    listen<LogLine>("router-log", (e) => cb(e.payload)),
  onChatStream: (cb: (ev: ChatStreamEvent) => void): Promise<UnlistenFn> =>
    listen<ChatStreamEvent>("chat-stream", (e) => cb(e.payload)),
  onAppUpdateState: (
    cb: (state: AppUpdateState) => void
  ): Promise<UnlistenFn> =>
    listen<AppUpdateState>("app-update-state", (e) => cb(e.payload)),
  onStateChanged: (cb: (scope: string) => void): Promise<UnlistenFn> =>
    listen<string>("tonic-state-changed", (e) => cb(e.payload)),
};
