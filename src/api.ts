import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AppSettings,
  BackendsPayload,
  CustomBackend,
  DetectedModelDir,
  DownloadProgressEvent,
  HfModelDetail,
  HfModelSummary,
  LocalModel,
  LogLine,
  ModelOverride,
  RouterStatus,
  SystemSnapshot,
} from "./types";

export const api = {
  getSettings: () => invoke<AppSettings>("get_settings"),
  saveSettings: (settings: AppSettings) =>
    invoke<AppSettings>("save_settings", { settings }),

  listBackends: (forceRefresh = false) =>
    invoke<BackendsPayload>("list_backends", { forceRefresh }),
  installBackendVariant: (backendId: string, variantId: string) =>
    invoke("install_backend_variant", { backendId, variantId }),
  uninstallBackendVariant: (backendId: string, variantId: string) =>
    invoke<void>("uninstall_backend_variant", { backendId, variantId }),
  addCustomBackend: (backend: CustomBackend) =>
    invoke<CustomBackend[]>("add_custom_backend", { backend }),
  removeCustomBackend: (backendId: string) =>
    invoke<CustomBackend[]>("remove_custom_backend", { backendId }),

  scanLocalModels: () => invoke<LocalModel[]>("scan_local_models"),
  saveModelOverride: (modelOverride: ModelOverride) =>
    invoke<void>("save_model_override", { modelOverride }),
  deleteLocalModel: (modelId: string, filePath: string) =>
    invoke<void>("delete_local_model", { modelId, filePath }),
  detectExistingModelDirs: () =>
    invoke<DetectedModelDir[]>("detect_existing_model_dirs"),

  searchHuggingFace: (
    query: string,
    formatFilter: string,
    sort: string,
    limit = 24
  ) =>
    invoke<HfModelSummary[]>("search_huggingface", {
      query,
      formatFilter,
      sort,
      limit,
    }),
  getHfModelDetail: (repoId: string) =>
    invoke<HfModelDetail>("get_hf_model_detail", { repoId }),
  downloadHfFile: (repoId: string, filename: string, expectedSize: number) =>
    invoke<string>("download_hf_file", { repoId, filename, expectedSize }),
  cancelDownload: (downloadId: string) =>
    invoke<void>("cancel_download", { downloadId }),

  getRouterStatus: () => invoke<RouterStatus>("get_router_status"),
  startRouter: () => invoke<RouterStatus>("start_router"),
  stopRouter: () => invoke<RouterStatus>("stop_router"),
  loadModel: (modelId: string) => invoke<string>("load_model", { modelId }),
  unloadModel: (modelId: string) => invoke<void>("unload_model", { modelId }),
  unloadAllModels: () => invoke<void>("unload_all_models"),
  getGeneratedConfigYaml: () => invoke<string>("get_generated_config_yaml"),
  getRouterLogs: () => invoke<LogLine[]>("get_router_logs"),
  clearRouterLogs: () => invoke<void>("clear_router_logs"),

  getSystemSnapshot: () => invoke<SystemSnapshot>("get_system_snapshot"),
  openInExplorer: (path: string) => invoke<void>("open_in_explorer", { path }),

  onDownloadProgress: (
    cb: (ev: DownloadProgressEvent) => void
  ): Promise<UnlistenFn> =>
    listen<DownloadProgressEvent>("download-progress", (e) => cb(e.payload)),
  onRouterLog: (cb: (line: LogLine) => void): Promise<UnlistenFn> =>
    listen<LogLine>("router-log", (e) => cb(e.payload)),
};
