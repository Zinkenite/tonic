import React, { useEffect, useRef, useState } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  Activity,
  ArrowUpCircle,
  Box,
  Check,
  Copy,
  Download,
  ExternalLink,
  Layers,
  MessageSquare,
  Minus,
  Play,
  RefreshCw,
  RotateCw,
  Settings,
  Square,
  Trash2,
  X,
} from "lucide-react";
import appIcon from "../assets/app-icon.png";
import {
  formatBytes,
  formatEta,
  formatSpeed,
  type AppTab,
  type RouterStatus,
  type TrackedAppUpdate,
  type TrackedDownload,
} from "../types";

interface TopBarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  routerStatus: RouterStatus | null;
  routerBusy: boolean;
  onToggleRouter: () => void;
  downloads: Record<string, TrackedDownload>;
  onCancelDownload: (id: string) => void;
  onClearFinishedDownloads: () => void;
  appUpdate?: TrackedAppUpdate | null;
  skippedUpdateVersion?: string | null;
  hasUnsavedModelDraft?: boolean;
  onOpenUpdateDialog?: () => void;
  onMaximizedChange?: (maximized: boolean) => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  routerStatus,
  routerBusy,
  onToggleRouter,
  downloads,
  onCancelDownload,
  onClearFinishedDownloads,
  appUpdate,
  skippedUpdateVersion,
  hasUnsavedModelDraft,
  onOpenUpdateDialog,
  onMaximizedChange,
}) => {
  const [showDownloads, setShowDownloads] = useState(false);
  const [copied, setCopied] = useState(false);
  const [isMaximized, setIsMaximized] = useState(false);
  const downloadsRef = useRef<HTMLDivElement>(null);

  const downloadList = Object.values(downloads);
  const activeCount = downloadList.filter(
    (d) => d.status === "downloading" || d.status === "extracting"
  ).length;
  const finishedCount = downloadList.filter(
    (d) => d.status !== "downloading" && d.status !== "extracting"
  ).length;

  useEffect(() => {
    const win = getCurrentWindow();
    const sync = () => {
      win
        .isMaximized()
        .then((val) => {
          setIsMaximized(val);
          onMaximizedChange?.(val);
        })
        .catch(() => {});
    };
    sync();
    const unlistenPromise = win.onResized(sync);
    return () => {
      unlistenPromise.then((u) => u()).catch(() => {});
    };
  }, [onMaximizedChange]);

  useEffect(() => {
    if (!showDownloads) return;
    const onMouseDown = (e: MouseEvent) => {
      if (
        downloadsRef.current &&
        !downloadsRef.current.contains(e.target as Node)
      ) {
        setShowDownloads(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setShowDownloads(false);
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [showDownloads]);

  const navItems: { id: AppTab; label: string; icon: React.ReactNode }[] = [
    {
      id: "chat",
      label: "Chat",
      icon: <MessageSquare className="w-3.5 h-3.5" />,
    },
    { id: "models", label: "Models", icon: <Box className="w-3.5 h-3.5" /> },
    {
      id: "backends",
      label: "Backends",
      icon: <Layers className="w-3.5 h-3.5" />,
    },
    {
      id: "monitor",
      label: "Monitor",
      icon: <Activity className="w-3.5 h-3.5" />,
    },
    {
      id: "settings",
      label: "Settings",
      icon: <Settings className="w-3.5 h-3.5" />,
    },
  ];

  const handleCopyEndpoint = () => {
    if (!routerStatus) return;
    navigator.clipboard.writeText(routerStatus.endpointUrl);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const handleMinimize = () => {
    getCurrentWindow().minimize().catch(() => {});
  };

  const handleToggleMaximize = () => {
    getCurrentWindow().toggleMaximize().catch(() => {});
  };

  const handleClose = () => {
    getCurrentWindow().close().catch(() => {});
  };

  const shortEndpoint = (() => {
    if (!routerStatus) return ":8080/v1";
    try {
      const u = new URL(routerStatus.endpointUrl);
      return `:${u.port || "80"}${u.pathname}`;
    } catch {
      return routerStatus.endpointUrl;
    }
  })();

  const isExternalRunning = Boolean(
    routerStatus?.running && !routerStatus.managedByTonic
  );

  const showUpdatePill = Boolean(
    appUpdate &&
      onOpenUpdateDialog &&
      ((appUpdate.phase === "available" &&
        appUpdate.info &&
        appUpdate.info.version !== skippedUpdateVersion) ||
        appUpdate.phase === "downloading" ||
        appUpdate.phase === "verifying" ||
        appUpdate.phase === "ready" ||
        appUpdate.phase === "installing")
  );

  const updatePct =
    appUpdate && appUpdate.totalBytes > 0
      ? Math.min(
          100,
          Math.round((appUpdate.downloadedBytes / appUpdate.totalBytes) * 100)
        )
      : null;

  const updateVersionTag = appUpdate?.info
    ? appUpdate.info.version.startsWith("v")
      ? appUpdate.info.version
      : `v${appUpdate.info.version}`
    : "";

  return (
    <header
      data-tauri-drag-region
      onDoubleClick={(e) => {
        if (
          (e.target as HTMLElement).closest("button, input, a") === null
        ) {
          handleToggleMaximize();
        }
      }}
      className="h-[52px] shrink-0 bg-[#0f131b] border-b border-[#1c2332] pl-4 pr-2 flex items-center justify-between gap-3 select-none relative z-30"
    >
      {/* Left Brand + Subtle Update Pill */}
      <div
        data-tauri-drag-region
        className="flex items-center gap-2.5 min-w-[130px]"
      >
        <img
          data-tauri-drag-region
          src={appIcon}
          alt="Tonic"
          draggable={false}
          className="w-7 h-7 object-contain pointer-events-none drop-shadow-[0_0_10px_rgba(245,166,35,0.16)]"
        />
        <span
          data-tauri-drag-region
          className="text-sm font-semibold tracking-tight text-[#f3f6fb]"
        >
          Tonic
        </span>

        {showUpdatePill && appUpdate && onOpenUpdateDialog && (
          <button
            type="button"
            onClick={onOpenUpdateDialog}
            title={
              appUpdate.phase === "ready"
                ? `Tonic ${updateVersionTag} is ready to install`
                : appUpdate.phase === "downloading"
                  ? `Downloading Tonic ${updateVersionTag}`
                  : appUpdate.phase === "verifying"
                    ? "Verifying update signature"
                    : appUpdate.phase === "installing"
                      ? "Installing Tonic update"
                      : `Update available: Tonic ${updateVersionTag}`
            }
            className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-lg border text-[11px] font-medium transition-colors cursor-pointer shrink-0 ${
              appUpdate.phase === "ready"
                ? "bg-emerald-500/15 hover:bg-emerald-500/22 border-emerald-500/35 text-emerald-300"
                : "bg-[#261e12] hover:bg-[#312617] border-[#f5a623]/35 text-[#f5b038]"
            }`}
          >
            {appUpdate.phase === "ready" ? (
              <>
                <RotateCw className="w-3 h-3 shrink-0" />
                <span>Restart to update</span>
              </>
            ) : appUpdate.phase === "downloading" ? (
              <>
                <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
                <span className="font-mono">
                  {updatePct !== null ? `${updatePct}%` : "Updating..."}
                </span>
              </>
            ) : appUpdate.phase === "verifying" ? (
              <>
                <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
                <span>Verifying...</span>
              </>
            ) : appUpdate.phase === "installing" ? (
              <>
                <RefreshCw className="w-3 h-3 animate-spin shrink-0" />
                <span>Installing...</span>
              </>
            ) : (
              <>
                <ArrowUpCircle className="w-3 h-3 shrink-0" />
                <span className="font-mono">{updateVersionTag}</span>
              </>
            )}
          </button>
        )}
      </div>

      {/* Center Nav Pill */}
      <nav className="flex items-center gap-1 bg-[#141a24] border border-[#20293a] rounded-xl p-1">
        {navItems.map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelectTab(item.id)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all cursor-pointer ${
                active
                  ? "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30 shadow-xs"
                  : "text-[#8e98ad] hover:text-[#e6ecf5] hover:bg-[#1a2230] border border-transparent"
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
              {item.id === "models" && hasUnsavedModelDraft && (
                <span
                  className="w-1.5 h-1.5 rounded-full bg-[#f5a623]"
                  title="Unsaved model configuration changes"
                />
              )}
            </button>
          );
        })}
      </nav>

      {/* Right Unified Router Cluster + Downloads + Window Controls */}
      <div className="flex items-center gap-2">
        {routerStatus && (
          <div className="flex items-center rounded-lg bg-[#141a24] border border-[#222c3e] overflow-hidden">
            {/* Clickable Status & Endpoint Copy Segment */}
            <button
              onClick={handleCopyEndpoint}
              title={`Click to copy API endpoint: ${routerStatus.endpointUrl}`}
              className="flex items-center gap-2 px-2.5 py-1.5 text-xs text-[#9aa4b8] hover:text-[#e6ecf5] hover:bg-[#1a2230] transition-colors cursor-pointer"
            >
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  routerStatus.running
                    ? "bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.7)]"
                    : "bg-slate-500"
                }`}
              />
              <span className="font-mono text-[11px]">
                {copied ? "Copied!" : shortEndpoint}
              </span>
              {routerStatus.running && routerStatus.runningModels.length > 0 && (
                <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/25 text-[10px] font-mono">
                  {routerStatus.runningModels.length}
                </span>
              )}
              {isExternalRunning && (
                <span
                  className="px-1.5 py-0.2 rounded bg-sky-500/15 text-sky-300 border border-sky-500/25 text-[10px]"
                  title="Running externally (not started by Tonic)"
                >
                  Ext
                </span>
              )}
              {copied ? (
                <Check className="w-3 h-3 text-emerald-400 shrink-0" />
              ) : (
                <Copy className="w-3 h-3 text-[#657086] shrink-0" />
              )}
            </button>

            {/* Primary Start/Stop Action */}
            {isExternalRunning ? (
              <button
                onClick={() => onSelectTab("monitor")}
                title="Router is running externally — open Monitor to inspect or terminate process"
                className="flex items-center gap-1 px-2.5 py-1.5 border-l border-[#222c3e] bg-[#18202e] hover:bg-[#222c3f] text-xs font-medium text-[#cfd8e8] transition-colors cursor-pointer"
              >
                <ExternalLink className="w-3 h-3 text-sky-400" />
                <span>Monitor</span>
              </button>
            ) : (
              <button
                onClick={onToggleRouter}
                disabled={routerBusy}
                className={`flex items-center gap-1.5 px-3 py-1.5 border-l border-[#222c3e] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50 ${
                  routerStatus.running
                    ? "bg-[#1a2230] hover:bg-rose-500/20 hover:text-rose-200 text-[#d5deed]"
                    : "bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14]"
                }`}
                title={
                  routerStatus.running
                    ? "Stop llama-swap router"
                    : "Start llama-swap router"
                }
              >
                {routerStatus.running ? (
                  <>
                    <Square className="w-2.5 h-2.5 fill-current" />
                    <span>{routerBusy ? "Stopping..." : "Stop"}</span>
                  </>
                ) : (
                  <>
                    <Play className="w-2.5 h-2.5 fill-current" />
                    <span>{routerBusy ? "Starting..." : "Start"}</span>
                  </>
                )}
              </button>
            )}
          </div>
        )}

        {/* Downloads Popover Trigger */}
        <div ref={downloadsRef} className="relative">
          <button
            onClick={() => setShowDownloads((v) => !v)}
            className={`relative p-1.5 rounded-lg border transition-colors cursor-pointer ${
              activeCount > 0 || showDownloads
                ? "bg-[#261e12] border-[#f5a623]/40 text-[#f5b038]"
                : "bg-[#141a24] border-[#222c3e] text-[#8e98ad] hover:text-[#e6ecf5] hover:bg-[#1a2230]"
            }`}
            title="Downloads"
          >
            <Download className="w-3.5 h-3.5" />
            {activeCount > 0 && (
              <span className="absolute -top-1.5 -right-1.5 w-4 h-4 rounded-full bg-[#f5a623] text-[#0b0e14] text-[10px] font-bold flex items-center justify-center">
                {activeCount}
              </span>
            )}
          </button>

          {showDownloads && (
            <div className="absolute right-0 mt-2 w-88 bg-[#121721] border border-[#242e40] rounded-xl shadow-2xl p-3 z-50">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-[#f3f6fb]">
                  Downloads
                </span>
                <div className="flex items-center gap-2">
                  {finishedCount > 0 && (
                    <button
                      onClick={onClearFinishedDownloads}
                      className="inline-flex items-center gap-1 text-[11px] text-[#808ba0] hover:text-[#e6ecf5] cursor-pointer"
                      title="Clear finished downloads"
                    >
                      <Trash2 className="w-3 h-3" />
                      <span>Clear</span>
                    </button>
                  )}
                  <button
                    onClick={() => setShowDownloads(false)}
                    className="text-[#808ba0] hover:text-[#f3f6fb] cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {downloadList.length === 0 ? (
                <p className="text-xs text-[#6c778c] py-4 text-center">
                  No recent downloads.
                </p>
              ) : (
                <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
                  {downloadList.map((dl) => {
                    const pct =
                      dl.totalBytes > 0
                        ? Math.min(
                            100,
                            Math.round((dl.downloadedBytes / dl.totalBytes) * 100)
                          )
                        : 0;
                    const speed = formatSpeed(dl.speedBps);
                    const eta = formatEta(dl.etaSecs);
                    return (
                      <div
                        key={dl.id}
                        className="p-2.5 rounded-lg bg-[#171d29] border border-[#232c3d]"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-xs text-[#e6ecf5] font-medium truncate">
                            {dl.label}
                          </span>
                          {(dl.status === "downloading" ||
                            dl.status === "extracting") && (
                            <button
                              onClick={() => onCancelDownload(dl.id)}
                              className="text-[#808ba0] hover:text-rose-400 cursor-pointer shrink-0"
                              title="Cancel download"
                            >
                              <X className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                        <div className="mt-1.5 h-1.5 w-full bg-[#242d3e] rounded-full overflow-hidden">
                          <div
                            className={`h-full transition-all ${
                              dl.status === "error"
                                ? "bg-rose-500"
                                : dl.status === "done"
                                  ? "bg-emerald-400"
                                  : "bg-[#f5a623]"
                            }`}
                            style={{
                              width: `${dl.status === "done" ? 100 : pct}%`,
                            }}
                          />
                        </div>
                        <div className="mt-1 flex items-center justify-between gap-2 text-[11px] text-[#808ba0]">
                          <span className="capitalize truncate">
                            {dl.status === "extracting"
                              ? `Extracting… ${pct}%`
                              : dl.status === "downloading" && speed
                                ? `${speed}${eta ? ` · ${eta}` : ""}`
                                : dl.status}
                          </span>
                          <span className="font-mono shrink-0">
                            {dl.totalBytes > 0
                              ? `${formatBytes(dl.downloadedBytes)} / ${formatBytes(dl.totalBytes)}`
                              : formatBytes(dl.downloadedBytes)}
                          </span>
                        </div>
                        {dl.error && (
                          <p className="mt-1 text-[11px] text-rose-400 break-words">
                            {dl.error}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Integrated Window Controls */}
        <div className="flex items-center pl-1.5 ml-1 border-l border-[#1f2736] gap-0.5">
          <button
            onClick={handleMinimize}
            className="w-8 h-8 rounded-lg flex items-center justify-center text-[#808ba0] hover:text-[#f3f6fb] hover:bg-[#1a2230] transition-colors cursor-pointer"
            title="Minimize"
          >
            <Minus className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={handleToggleMaximize}
            className="w-8 h-8 rounded-lg flex items-center justify-center text-[#808ba0] hover:text-[#f3f6fb] hover:bg-[#1a2230] transition-colors cursor-pointer"
            title={isMaximized ? "Restore" : "Maximize"}
          >
            <span className="w-3 h-3 rounded-[2px] border-[1.5px] border-current inline-block" />
          </button>
          <button
            onClick={handleClose}
            className="w-8 h-8 rounded-lg flex items-center justify-center text-[#808ba0] hover:text-white hover:bg-rose-500/80 transition-colors cursor-pointer"
            title="Close"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </header>
  );
};
