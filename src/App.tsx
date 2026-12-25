import React, { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { BackendsView } from "./components/BackendsView";
import { ModelsView } from "./components/ModelsView";
import { MonitorView } from "./components/MonitorView";
import { SettingsView } from "./components/SettingsView";
import { TopBar } from "./components/TopBar";
import type {
  AppSettings,
  AppTab,
  BackendsPayload,
  CustomBackend,
  DownloadProgressEvent,
  LocalModel,
  LogLine,
  ModelOverride,
  RouterStatus,
  SystemSnapshot,
} from "./types";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<AppTab>("backends");
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [backends, setBackends] = useState<BackendsPayload | null>(null);
  const [backendsLoading, setBackendsLoading] = useState(false);
  const [localModels, setLocalModels] = useState<LocalModel[]>([]);
  const [routerStatus, setRouterStatus] = useState<RouterStatus | null>(null);
  const [routerBusy, setRouterBusy] = useState(false);
  const [system, setSystem] = useState<SystemSnapshot | null>(null);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [downloads, setDownloads] = useState<
    Record<string, DownloadProgressEvent>
  >({});
  const [toast, setToast] = useState<{
    kind: "info" | "error";
    text: string;
  } | null>(null);
  const [searchFocusTick, setSearchFocusTick] = useState(0);

  const notify = useCallback((kind: "info" | "error", text: string) => {
    setToast({ kind, text });
    setTimeout(() => {
      setToast((prev) => (prev?.text === text ? null : prev));
    }, 4000);
  }, []);

  const refreshModels = useCallback(async () => {
    try {
      const list = await api.scanLocalModels();
      setLocalModels(list);
    } catch (err) {
      notify("error", String(err));
    }
  }, [notify]);

  const refreshBackends = useCallback(
    async (force = false) => {
      setBackendsLoading(true);
      try {
        const data = await api.listBackends(force);
        setBackends(data);
      } catch (err) {
        notify("error", `Failed to load backends: ${err}`);
      } finally {
        setBackendsLoading(false);
      }
    },
    [notify]
  );

  const refreshRouter = useCallback(async () => {
    try {
      const status = await api.getRouterStatus();
      setRouterStatus(status);
    } catch {
      // ignore transient errors
    }
  }, []);

  const refreshSystem = useCallback(async () => {
    try {
      const snap = await api.getSystemSnapshot();
      setSystem(snap);
    } catch {
      // ignore
    }
  }, []);

  // Initial load + event listeners
  useEffect(() => {
    api.getSettings().then(setSettings).catch(() => {});
    refreshBackends(false);
    refreshModels();
    refreshRouter();
    refreshSystem();
    api.getRouterLogs().then(setLogs).catch(() => {});

    const unlistenPromises = [
      api.onDownloadProgress((ev) => {
        setDownloads((prev) => ({ ...prev, [ev.id]: ev }));
        if (ev.status === "done") {
          if (ev.kind === "backend") {
            refreshBackends(false);
            refreshModels();
            refreshRouter();
          } else {
            refreshModels();
          }
          notify("info", `Finished: ${ev.label}`);
        } else if (ev.status === "error" && ev.error) {
          notify("error", ev.error);
        }
      }),
      api.onRouterLog((line) => {
        setLogs((prev) => [...prev.slice(-499), line]);
      }),
    ];

    return () => {
      unlistenPromises.forEach((p) => p.then((un) => un()));
    };
  }, [notify, refreshBackends, refreshModels, refreshRouter, refreshSystem]);

  // Periodic polling for live router & hardware status
  useEffect(() => {
    const interval = setInterval(() => {
      refreshRouter();
      refreshSystem();
    }, 3500);
    return () => clearInterval(interval);
  }, [refreshRouter, refreshSystem]);

  // Ctrl+K shortcut -> jump to Models search
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setActiveTab("models");
        setSearchFocusTick((t) => t + 1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleToggleRouter = async () => {
    setRouterBusy(true);
    try {
      if (routerStatus?.running) {
        const next = await api.stopRouter();
        setRouterStatus(next);
        notify("info", "Stopped llama-swap router");
      } else {
        const next = await api.startRouter();
        setRouterStatus(next);
        notify("info", `Started llama-swap at ${next.endpointUrl}`);
      }
    } catch (err) {
      notify("error", String(err));
    } finally {
      setRouterBusy(false);
    }
  };

  const handleInstallVariant = async (backendId: string, variantId: string) => {
    try {
      await api.installBackendVariant(backendId, variantId);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleUninstallVariant = async (
    backendId: string,
    variantId: string
  ) => {
    try {
      await api.uninstallBackendVariant(backendId, variantId);
      await refreshBackends(false);
      await refreshModels();
      notify("info", `Uninstalled ${backendId} (${variantId})`);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleAddCustomBackend = async (backend: CustomBackend) => {
    try {
      await api.addCustomBackend(backend);
      await refreshBackends(false);
      await refreshModels();
      notify("info", `Added custom backend "${backend.name}"`);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleRemoveCustomBackend = async (backendId: string) => {
    try {
      await api.removeCustomBackend(backendId);
      await refreshBackends(false);
      await refreshModels();
      notify("info", "Removed custom backend");
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleSaveOverride = async (ov: ModelOverride) => {
    try {
      await api.saveModelOverride(ov);
      await refreshModels();
      notify("info", `Saved settings for ${ov.id}`);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleDeleteModel = async (modelId: string, filePath: string) => {
    try {
      await api.deleteLocalModel(modelId, filePath);
      await refreshModels();
      notify("info", `Deleted ${modelId}`);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleLoadModel = async (modelId: string) => {
    try {
      if (!routerStatus?.running) {
        const started = await api.startRouter();
        setRouterStatus(started);
      }
      await api.loadModel(modelId);
      await refreshRouter();
      notify("info", `Loaded ${modelId}`);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleUnloadModel = async (modelId: string) => {
    try {
      await api.unloadModel(modelId);
      await refreshRouter();
      notify("info", `Unloaded ${modelId}`);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleUnloadAll = async () => {
    try {
      await api.unloadAllModels();
      await refreshRouter();
      notify("info", "Unloaded all active models");
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleDownloadHfFile = async (
    repoId: string,
    filename: string,
    expectedSize: number
  ) => {
    try {
      await api.downloadHfFile(repoId, filename, expectedSize);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleCancelDownload = async (id: string) => {
    await api.cancelDownload(id);
  };

  const handleSaveSettings = async (next: AppSettings) => {
    try {
      const saved = await api.saveSettings(next);
      setSettings(saved);
      await refreshModels();
      await refreshRouter();
      notify("info", "Settings saved");
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleToggleTechnicalDetails = async (val: boolean) => {
    if (!settings) return;
    const next = { ...settings, showTechnicalDetails: val };
    setSettings(next);
    await api.saveSettings(next).catch(() => {});
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#0b0e14] text-[#e6ecf5] overflow-hidden border border-[#1a2230]">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        routerStatus={routerStatus}
        routerBusy={routerBusy}
        onToggleRouter={handleToggleRouter}
        downloads={downloads}
        onCancelDownload={handleCancelDownload}
        onFocusSearch={() => {
          setActiveTab("models");
          setSearchFocusTick((t) => t + 1);
        }}
      />

      <div className="flex-1 min-h-0">
        {activeTab === "models" && (
          <ModelsView
            localModels={localModels}
            backends={backends}
            routerStatus={routerStatus}
            system={system}
            downloads={downloads}
            searchFocusTick={searchFocusTick}
            onRefreshModels={refreshModels}
            onSaveOverride={handleSaveOverride}
            onDeleteModel={handleDeleteModel}
            onLoadModel={handleLoadModel}
            onUnloadModel={handleUnloadModel}
            onDownloadHfFile={handleDownloadHfFile}
            onCancelDownload={handleCancelDownload}
            onOpenFolder={(p) => api.openInExplorer(p)}
            onGoToBackends={() => setActiveTab("backends")}
          />
        )}

        {activeTab === "backends" && (
          <BackendsView
            backends={backends}
            loading={backendsLoading}
            system={system}
            downloads={downloads}
            showTechnicalDetails={settings?.showTechnicalDetails ?? false}
            onToggleTechnicalDetails={handleToggleTechnicalDetails}
            onRefresh={() => refreshBackends(true)}
            onInstallVariant={handleInstallVariant}
            onUninstallVariant={handleUninstallVariant}
            onAddCustomBackend={handleAddCustomBackend}
            onRemoveCustomBackend={handleRemoveCustomBackend}
            onOpenFolder={(p) => api.openInExplorer(p)}
          />
        )}

        {activeTab === "monitor" && (
          <MonitorView
            routerStatus={routerStatus}
            routerBusy={routerBusy}
            system={system}
            logs={logs}
            onToggleRouter={handleToggleRouter}
            onUnloadModel={handleUnloadModel}
            onUnloadAll={handleUnloadAll}
            onClearLogs={async () => {
              await api.clearRouterLogs();
              setLogs([]);
            }}
          />
        )}

        {activeTab === "settings" && settings && (
          <SettingsView
            settings={settings}
            routerStatus={routerStatus}
            onSaveSettings={handleSaveSettings}
            onOpenFolder={(p) => api.openInExplorer(p)}
          />
        )}
      </div>

      {/* Floating Toast */}
      {toast && (
        <div
          className={`fixed bottom-4 right-4 z-50 px-4 py-2.5 rounded-xl border text-xs font-medium shadow-2xl max-w-md ${
            toast.kind === "error"
              ? "bg-[#23141a] border-rose-500/40 text-rose-200"
              : "bg-[#141a24] border-[#f5a623]/40 text-[#fde68a]"
          }`}
        >
          {toast.text}
        </div>
      )}
    </div>
  );
};

export default App;
