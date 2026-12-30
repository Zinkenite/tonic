import React, { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { BackendsView } from "./components/BackendsView";
import { ChatView } from "./components/chat/ChatView";
import { ModelsView } from "./components/ModelsView";
import { MonitorView } from "./components/MonitorView";
import { SettingsView } from "./components/SettingsView";
import { TopBar } from "./components/TopBar";
import { UpdateDialog } from "./components/UpdateDialog";
import type {
  AppSettings,
  AppTab,
  AppUpdateState,
  BackendsPayload,
  CustomBackend,
  LocalModel,
  LogLine,
  McpServerStatus,
  ModelOverride,
  RouterStatus,
  SystemSnapshot,
  TelemetrySample,
  TrackedAppUpdate,
  TrackedDownload,
} from "./types";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<AppTab>("models");
  const [requestedChatModelId, setRequestedChatModelId] = useState<
    string | null
  >(null);
  const [isMaximized, setIsMaximized] = useState(false);
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [backends, setBackends] = useState<BackendsPayload | null>(null);
  const [backendsLoading, setBackendsLoading] = useState(false);
  const [localModels, setLocalModels] = useState<LocalModel[]>([]);
  const [routerStatus, setRouterStatus] = useState<RouterStatus | null>(null);
  const [mcpStatus, setMcpStatus] = useState<McpServerStatus | null>(null);
  const [routerBusy, setRouterBusy] = useState(false);
  const [system, setSystem] = useState<SystemSnapshot | null>(null);
  const [telemetryHistory, setTelemetryHistory] = useState<TelemetrySample[]>(
    []
  );
  const [telemetryStale, setTelemetryStale] = useState(false);
  const [lastTelemetryAt, setLastTelemetryAt] = useState<number | null>(null);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [downloads, setDownloads] = useState<Record<string, TrackedDownload>>(
    {}
  );
  const [appUpdate, setAppUpdate] = useState<TrackedAppUpdate | null>(null);
  const [updateDialogOpen, setUpdateDialogOpen] = useState(false);
  const [toast, setToast] = useState<{
    kind: "info" | "error";
    text: string;
  } | null>(null);
  const [searchFocusTick, setSearchFocusTick] = useState(0);
  const [hasUnsavedModelDraft, setHasUnsavedModelDraft] = useState(false);
  const startupUpdateCheckedRef = useRef(false);

  const mergeAppUpdateState = useCallback(
    (
      prev: TrackedAppUpdate | null,
      next: AppUpdateState
    ): TrackedAppUpdate => {
      const now = Date.now();
      let speedBps = prev?.speedBps;
      let etaSecs = prev?.etaSecs;

      if (next.phase === "downloading" && prev?.phase === "downloading" && prev.updatedAtMs) {
        const dtSecs = (now - prev.updatedAtMs) / 1000;
        const dBytes = next.downloadedBytes - prev.downloadedBytes;
        if (dtSecs >= 0.25 && dBytes >= 0) {
          const instSpeed = dBytes / dtSecs;
          speedBps =
            speedBps && speedBps > 0
              ? speedBps * 0.65 + instSpeed * 0.35
              : instSpeed;
          if (next.totalBytes > next.downloadedBytes && speedBps > 0) {
            etaSecs = (next.totalBytes - next.downloadedBytes) / speedBps;
          }
        }
      } else if (next.phase !== "downloading") {
        speedBps = undefined;
        etaSecs = undefined;
      }

      return {
        ...next,
        speedBps,
        etaSecs,
        updatedAtMs:
          next.phase === "downloading"
            ? !prev?.updatedAtMs || now - prev.updatedAtMs >= 250
              ? now
              : prev.updatedAtMs
            : undefined,
      };
    },
    []
  );

  const notify = useCallback((kind: "info" | "error", text: string) => {
    setToast({ kind, text });
    setTimeout(
      () => {
        setToast((prev) => (prev?.text === text ? null : prev));
      },
      kind === "error" ? 8500 : 4500
    );
  }, []);

  const refreshModels = useCallback(async (force = false) => {
    try {
      const list = await api.scanLocalModels(force);
      setLocalModels(list);
    } catch (err) {
      notify("error", String(err));
    }
  }, [notify]);

  const refreshBackends = useCallback(
    async (force = false) => {
      setBackendsLoading(true);
      try {
        if (!force) {
          setBackends(await api.listBackends(false, true));
          setBackendsLoading(false);
        }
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

  const polling = useRef({ router: false, system: false });
  const refreshRouter = useCallback(async () => {
    try {
      if (polling.current.router) return;
      polling.current.router = true;
      const status = await api.getRouterStatus().finally(() => { polling.current.router = false; });
      setRouterStatus(status);
    } catch {
      // ignore transient errors
    }
  }, []);

  const refreshSystem = useCallback(async () => {
    try {
      if (polling.current.system) return;
      polling.current.system = true;
      const snap = await api.getSystemSnapshot().finally(() => { polling.current.system = false; });
      setSystem(snap);
      setTelemetryStale(false);
      const now = Date.now();
      setLastTelemetryAt(now);
      const ramPct =
        snap.ramTotalBytes > 0
          ? Math.round((snap.ramUsedBytes / snap.ramTotalBytes) * 100)
          : 0;
      const sample: TelemetrySample = {
        ts: now,
        cpuPct: Math.min(100, Math.round(snap.cpuUsagePct)),
        ramPct,
        gpuVramPcts: snap.gpus.map((g) =>
          g.vramUsedMb != null && g.vramTotalMb
            ? Math.min(100, Math.round((g.vramUsedMb / g.vramTotalMb) * 100))
            : 0
        ),
        gpuUtilPcts: snap.gpus.map((g) => g.utilizationPct ?? null),
      };
      setTelemetryHistory((prev) => [...prev.slice(-39), sample]);
    } catch {
      setTelemetryStale(true);
    }
  }, []);

  // Initial load + event listeners
  useEffect(() => {
    api.getSettings().then(setSettings).catch(() => {});
    api.getMcpStatus().then(setMcpStatus).catch(() => {});
    api
      .getAppUpdateState()
      .then((st) => setAppUpdate((prev) => mergeAppUpdateState(prev, st)))
      .catch(() => {});
    refreshBackends(false);
    refreshModels();
    refreshRouter();
    refreshSystem();
    api.getRouterLogs().then((lines) => {
      setLogs(lines);
      const warning = lines.find((line) => line.level === "error" || line.message.startsWith("Could not load "));
      if (warning) notify("error", warning.message);
    }).catch(() => {});

    const unlistenPromises = [
      api.onDownloadProgress((ev) => {
        const now = Date.now();
        setDownloads((prev) => {
          const prior = prev[ev.id];
          let speedBps = prior?.speedBps;
          let etaSecs = prior?.etaSecs;

          if (ev.status === "downloading" && prior?.updatedAtMs) {
            const dtSecs = (now - prior.updatedAtMs) / 1000;
            const dBytes = ev.downloadedBytes - prior.downloadedBytes;
            if (dtSecs >= 0.25 && dBytes >= 0) {
              const instSpeed = dBytes / dtSecs;
              speedBps =
                speedBps && speedBps > 0
                  ? speedBps * 0.65 + instSpeed * 0.35
                  : instSpeed;
              if (ev.totalBytes > ev.downloadedBytes && speedBps > 0) {
                etaSecs = (ev.totalBytes - ev.downloadedBytes) / speedBps;
              }
            }
          } else if (ev.status !== "downloading") {
            speedBps = undefined;
            etaSecs = undefined;
          }

          return {
            ...prev,
            [ev.id]: {
              ...ev,
              speedBps,
              etaSecs,
              updatedAtMs:
                !prior?.updatedAtMs || now - prior.updatedAtMs >= 250
                  ? now
                  : prior.updatedAtMs,
            },
          };
        });

        if (ev.status === "done") {
          if (ev.kind === "backend") {
            refreshBackends(false);
            refreshModels();
            refreshRouter();
          } else {
            refreshModels();
          }
          notify("info", `Finished: ${ev.label}`);
        }
      }),
      api.onRouterLog((line) => {
        setLogs((prev) => [...prev.slice(-499), line]);
        if (line.message.startsWith("Startup failed")) notify("error", line.message);
      }),
      api.onAppUpdateState((next) => {
        setAppUpdate((prev) => mergeAppUpdateState(prev, next));
      }),
      api.onStateChanged((scope) => {
        if (scope === "settings") {
          api.getSettings().then(setSettings).catch(() => {});
          api.getMcpStatus().then(setMcpStatus).catch(() => {});
          refreshModels(true);
          refreshRouter();
        } else if (scope === "models") {
          refreshModels(false);
          refreshRouter();
        } else if (scope === "router") {
          refreshRouter();
        }
      }),
    ];

    return () => {
      unlistenPromises.forEach((p) => p.then((un) => un()));
    };
  }, [mergeAppUpdateState, notify, refreshBackends, refreshModels, refreshRouter, refreshSystem]);

  // Respectful background update check: delayed after launch + every 6h while open
  useEffect(() => {
    if (!settings?.autoCheckUpdates || !appUpdate || appUpdate.isDevBuild) {
      return;
    }

    let timer: ReturnType<typeof setTimeout> | null = null;
    if (!startupUpdateCheckedRef.current) {
      startupUpdateCheckedRef.current = true;
      timer = setTimeout(() => {
        if (!document.hidden) {
          api.checkForAppUpdate(true).catch(() => {});
        }
      }, 4000);
    }

    const periodic = setInterval(() => {
      if (!document.hidden) {
        api.checkForAppUpdate(true).catch(() => {});
      }
    }, 6 * 60 * 60 * 1000);

    return () => {
      if (timer) clearTimeout(timer);
      clearInterval(periodic);
    };
  }, [settings?.autoCheckUpdates, appUpdate?.isDevBuild]);

  // Tab-aware polling: fast telemetry on Monitor, lightweight router check elsewhere
  useEffect(() => {
    const routerInterval = setInterval(() => {
      if (!document.hidden) refreshRouter();
    }, activeTab === "monitor" ? 2500 : 5000);

    let systemInterval: ReturnType<typeof setInterval> | null = null;
    if (activeTab === "monitor") {
      refreshSystem();
      systemInterval = setInterval(() => {
        if (!document.hidden) refreshSystem();
      }, 2500);
    } else {
      systemInterval = setInterval(() => {
        if (!document.hidden) refreshSystem();
      }, 20000);
    }

    const resume = () => {
      if (!document.hidden) {
        refreshRouter();
        refreshSystem();
      }
    };
    document.addEventListener("visibilitychange", resume);
    return () => {
      document.removeEventListener("visibilitychange", resume);
      clearInterval(routerInterval);
      if (systemInterval) clearInterval(systemInterval);
    };
  }, [activeTab, refreshRouter, refreshSystem]);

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
      await refreshRouter();
    } finally {
      setRouterBusy(false);
    }
  };

  const handleRestartRouter = async () => {
    setRouterBusy(true);
    try {
      const next = await api.startRouter(true);
      setRouterStatus(next);
      notify("info", `Restarted llama-swap at ${next.endpointUrl}`);
    } catch (err) {
      notify("error", String(err));
      await refreshRouter();
    } finally {
      setRouterBusy(false);
    }
  };

  const handleInstallVariant = async (backendId: string, variantId: string) => {
    try {
      await api.installBackendVariant(backendId, variantId);
    } catch (err) {
      if (String(err) !== "Download cancelled") notify("error", String(err));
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
      notify("info", `Saved custom server "${backend.name}"`);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleRemoveCustomBackend = async (backendId: string) => {
    try {
      await api.removeCustomBackend(backendId);
      await refreshBackends(false);
      await refreshModels();
      notify("info", "Removed custom server");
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
      const result = await api.loadModel(modelId);
      await refreshRouter();
      notify("info", result);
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
    if ((routerStatus?.runningModels.length ?? 0) === 0) return;
    try {
      await api.unloadAllModels();
      await refreshRouter();
      notify("info", "Unloaded all active models");
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleKillProcess = async (pid: number) => {
    try {
      await api.killInferenceProcess(pid);
      await refreshSystem();
      await refreshRouter();
      notify("info", `Terminated process PID ${pid}`);
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleDownloadHfFile = async (
    repoId: string,
    filename: string,
    expectedSize: number, propagate=false
  ) => {
    try {
      await api.downloadHfFile(repoId, filename, expectedSize);
    } catch (err) {
      if (String(err) !== "Download cancelled") notify("error", String(err));
      if(propagate) throw err;
    }
  };

  const handleDownloadHfRepoBundle = async (repoId: string) => {
    try {
      await api.downloadHfRepoBundle(repoId);
    } catch (err) {
      if (String(err) !== "Download cancelled") notify("error", String(err));
    }
  };

  const handleCancelDownload = async (id: string) => {
    await api.cancelDownload(id);
  };

  const handleClearFinishedDownloads = () => {
    setDownloads((prev) => {
      const next: Record<string, TrackedDownload> = {};
      for (const [k, v] of Object.entries(prev)) {
        if (v.status === "downloading" || v.status === "extracting") {
          next[k] = v;
        }
      }
      return next;
    });
  };

  const handleSaveSettings = async (
    next: AppSettings,
    restartRouter = false
  ) => {
    try {
      const saved = await api.saveSettings(next);
      setSettings(saved);
      api.getMcpStatus().then(setMcpStatus).catch(() => {});
      await refreshModels();
      if (restartRouter && routerStatus?.running && routerStatus.managedByTonic) {
        setRouterBusy(true);
        try {
          const restarted = await api.startRouter(true);
          setRouterStatus(restarted);
          notify("info", `Settings saved and router restarted at ${restarted.endpointUrl}`);
        } finally {
          setRouterBusy(false);
        }
      } else {
        await refreshRouter();
        notify("info", "Settings saved");
      }
    } catch (err) {
      notify("error", String(err));
    }
  };

  const handleToggleTechnicalDetails = async (val: boolean) => {
    if (!settings) return;
    const next = { ...settings, showTechnicalDetails: val };
    setSettings(next);
    await api.saveSettings(next).catch((err) => { setSettings(settings); notify("error", String(err)); });
  };

  const handleCheckForUpdates = useCallback(async () => {
    try {
      const next = await api.checkForAppUpdate(false);
      setAppUpdate((prev) => mergeAppUpdateState(prev, next));
      if (next.phase === "available" || next.phase === "ready") {
        setUpdateDialogOpen(true);
      } else if (next.phase === "up_to_date") {
        notify("info", `Tonic is up to date (v${next.currentVersion})`);
      }
    } catch (err) {
      notify("error", String(err));
    }
  }, [mergeAppUpdateState, notify]);

  const handleDownloadAppUpdate = useCallback(async () => {
    try {
      await api.downloadAppUpdate();
    } catch (err) {
      notify("error", String(err));
    }
  }, [notify]);

  const handleCancelAppUpdateDownload = useCallback(async () => {
    try {
      await api.cancelAppUpdateDownload();
    } catch {
      // ignore
    }
  }, []);

  const handleInstallAppUpdate = useCallback(async () => {
    try {
      await api.installAppUpdate();
    } catch (err) {
      notify("error", String(err));
    }
  }, [notify]);

  const handleSkipUpdateVersion = useCallback(
    async (version: string) => {
      if (!settings) return;
      const next = { ...settings, skippedUpdateVersion: version };
      setSettings(next);
      try {
        await api.saveSettings(next);
        notify("info", `Skipped Tonic v${version}`);
      } catch (err) {
        setSettings(settings);
        notify("error", String(err));
      }
    },
    [notify, settings]
  );

  const handleClearSkippedUpdate = useCallback(async () => {
    if (!settings) return;
    const next = { ...settings, skippedUpdateVersion: null };
    setSettings(next);
    try {
      await api.saveSettings(next);
      notify("info", "Cleared skipped update version");
    } catch (err) {
      setSettings(settings);
      notify("error", String(err));
    }
  }, [notify, settings]);

  const activeDownloadCount = Object.values(downloads).filter(
    (d) => d.status === "downloading" || d.status === "extracting"
  ).length;

  const handleChatWithModel = useCallback((modelId: string) => {
    setRequestedChatModelId(modelId);
    setActiveTab("chat");
  }, []);

  const handleStartRouter = useCallback(async () => {
    if (routerStatus?.running) return;
    setRouterBusy(true);
    try {
      const next = await api.startRouter();
      setRouterStatus(next);
      notify("info", `Started llama-swap at ${next.endpointUrl}`);
    } catch (err) {
      notify("error", String(err));
      await refreshRouter();
    } finally {
      setRouterBusy(false);
    }
  }, [notify, refreshRouter, routerStatus?.running]);

  return (
    <div
      className={`h-screen w-screen flex flex-col bg-[#0b0e14] text-[#e6ecf5] overflow-hidden ${
        isMaximized ? "" : "border border-[#1a2230]"
      }`}
    >
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        routerStatus={routerStatus}
        routerBusy={routerBusy}
        onToggleRouter={handleToggleRouter}
        downloads={downloads}
        onCancelDownload={handleCancelDownload}
        onClearFinishedDownloads={handleClearFinishedDownloads}
        appUpdate={appUpdate}
        skippedUpdateVersion={settings?.skippedUpdateVersion ?? null}
        hasUnsavedModelDraft={hasUnsavedModelDraft}
        onOpenUpdateDialog={() => setUpdateDialogOpen(true)}
        onMaximizedChange={setIsMaximized}
      />

      <div className="flex-1 min-h-0">
        <div className={activeTab === "chat" ? "h-full" : "hidden"}>
          <ChatView
            isActive={activeTab === "chat"}
            localModels={localModels}
            routerStatus={routerStatus}
            requestedModelId={requestedChatModelId}
            onConsumeRequestedModel={() => setRequestedChatModelId(null)}
            onRefreshRouter={refreshRouter}
            onStartRouter={handleStartRouter}
            onUnloadModel={handleUnloadModel}
            onGoToModels={() => setActiveTab("models")}
            onGoToBackends={() => setActiveTab("backends")}
            onNotify={notify}
          />
        </div>

        <div className={activeTab === "models" ? "h-full" : "hidden"}>
          <ModelsView
            isActive={activeTab === "models"}
            localModels={localModels}
            backends={backends}
            routerStatus={routerStatus}
            system={system}
            downloads={downloads}
            concurrencyMode={settings?.concurrencyMode ?? "single"}
            searchFocusTick={searchFocusTick}
            onRefreshModels={() => refreshModels(true)}
            onSaveOverride={handleSaveOverride}
            onDeleteModel={handleDeleteModel}
            onLoadModel={handleLoadModel}
            onUnloadModel={handleUnloadModel}
            onDownloadHfFile={handleDownloadHfFile}
            onDownloadHfRepoBundle={handleDownloadHfRepoBundle}
            onCancelDownload={handleCancelDownload}
            onOpenFolder={(p) => api.openInExplorer(p)}
            onGoToBackends={() => setActiveTab("backends")}
            onGoToSettings={() => setActiveTab("settings")}
            onChatWithModel={handleChatWithModel}
            onDirtyChange={setHasUnsavedModelDraft}
          />
        </div>

        <div className={activeTab === "backends" ? "h-full" : "hidden"}>
          <BackendsView
            preferredVariants={settings?.preferredVariants ?? {}}
            onDefault={async (backend, variant) => {
              if (!settings) return;
              const preferredVariants = { ...settings.preferredVariants };
              if (variant) preferredVariants[backend] = variant;
              else delete preferredVariants[backend];
              await handleSaveSettings({ ...settings, preferredVariants });
              await refreshBackends(false);
            }}
            onProbe={async (backend, variant) => {
              try { notify("info", await api.probeBackend(backend, variant)); }
              catch (err) { notify("error", String(err)); }
            }}
            onSetupBasaltRuntime={async () => {
              try {
                const msg = await api.setupBasaltRuntime();
                notify("info", msg);
                await refreshBackends(false);
              } catch (err) {
                notify("error", String(err));
              }
            }}
            backends={backends}
            loading={backendsLoading}
            system={system}
            downloads={downloads}
            showTechnicalDetails={settings?.showTechnicalDetails ?? false}
            onToggleTechnicalDetails={handleToggleTechnicalDetails}
            onRefresh={() => refreshBackends(true)}
            onInstallVariant={handleInstallVariant}
            onUninstallVariant={handleUninstallVariant}
            onCancelDownload={handleCancelDownload}
            onAddCustomBackend={handleAddCustomBackend}
            onRemoveCustomBackend={handleRemoveCustomBackend}
            onOpenFolder={(p) => api.openInExplorer(p)}
          />
        </div>

        <div className={activeTab === "monitor" ? "h-full" : "hidden"}>
          <MonitorView
            isActive={activeTab === "monitor"}
            routerStatus={routerStatus}
            routerBusy={routerBusy}
            system={system}
            telemetryHistory={telemetryHistory}
            telemetryStale={telemetryStale}
            lastTelemetryAt={lastTelemetryAt}
            localModels={localModels}
            logs={logs}
            concurrencyMode={settings?.concurrencyMode ?? "single"}
            defaultTtlSecs={settings?.defaultTtlSecs ?? 300}
            onToggleRouter={handleToggleRouter}
            onRestartRouter={handleRestartRouter}
            onLoadModel={handleLoadModel}
            onUnloadModel={handleUnloadModel}
            onUnloadAll={handleUnloadAll}
            onKillProcess={handleKillProcess}
            onClearLogs={async () => {
              await api.clearRouterLogs();
              setLogs([]);
            }}
            onRefreshMonitor={async () => {
              await Promise.all([refreshRouter(), refreshSystem()]);
            }}
            onOpenFolder={(p) => api.openInExplorer(p)}
            onGoToSettings={() => setActiveTab("settings")}
            onGoToModels={() => setActiveTab("models")}
            onGoToBackends={() => setActiveTab("backends")}
            onChatWithModel={handleChatWithModel}
          />
        </div>

        {settings && (
          <div className={activeTab === "settings" ? "h-full" : "hidden"}>
            <SettingsView
              settings={settings}
              routerStatus={routerStatus}
              mcpStatus={mcpStatus}
              appUpdate={appUpdate}
              onSaveSettings={handleSaveSettings}
              onCheckForUpdates={handleCheckForUpdates}
              onOpenUpdateDialog={() => setUpdateDialogOpen(true)}
              onClearSkippedUpdate={handleClearSkippedUpdate}
              onOpenFolder={(p) => api.openInExplorer(p)}
              onGoToMonitor={() => setActiveTab("monitor")}
            />
          </div>
        )}
      </div>

      <UpdateDialog
        open={updateDialogOpen}
        update={appUpdate}
        skippedVersion={settings?.skippedUpdateVersion ?? null}
        routerStatus={routerStatus}
        activeDownloadCount={activeDownloadCount}
        onClose={() => setUpdateDialogOpen(false)}
        onDownload={handleDownloadAppUpdate}
        onCancelDownload={handleCancelAppUpdateDownload}
        onInstall={handleInstallAppUpdate}
        onRetry={() => {
          if (appUpdate?.info) {
            handleDownloadAppUpdate();
          } else {
            handleCheckForUpdates();
          }
        }}
        onSkipVersion={handleSkipUpdateVersion}
      />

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
