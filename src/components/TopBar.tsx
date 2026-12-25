import React, { useEffect, useState } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  Activity,
  Box,
  Check,
  Copy,
  Download,
  Layers,
  Minus,
  Play,
  Settings,
  Square,
  Terminal,
  X,
} from "lucide-react";
import {
  formatBytes,
  type AppTab,
  type DownloadProgressEvent,
  type RouterStatus,
} from "../types";

interface TopBarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  routerStatus: RouterStatus | null;
  routerBusy: boolean;
  onToggleRouter: () => void;
  downloads: Record<string, DownloadProgressEvent>;
  onCancelDownload: (id: string) => void;
  onFocusSearch: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  routerStatus,
  routerBusy,
  onToggleRouter,
  downloads,
  onCancelDownload,
}) => {
  const [showDownloads, setShowDownloads] = useState(false);
  const [copied, setCopied] = useState(false);
  const [isMaximized, setIsMaximized] = useState(false);

  const downloadList = Object.values(downloads);
  const activeCount = downloadList.filter(
    (d) => d.status === "downloading" || d.status === "extracting"
  ).length;

  useEffect(() => {
    const win = getCurrentWindow();
    win.isMaximized().then(setIsMaximized).catch(() => {});
    const unlistenPromise = win.onResized(() => {
      win.isMaximized().then(setIsMaximized).catch(() => {});
    });
    return () => {
      unlistenPromise.then((u) => u()).catch(() => {});
    };
  }, []);

  const navItems: { id: AppTab; label: string; icon: React.ReactNode }[] = [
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

  return (
    <header
      data-tauri-drag-region
      onDoubleClick={(e) => {
        if (e.target === e.currentTarget) {
          handleToggleMaximize();
        }
      }}
      className="h-[52px] shrink-0 bg-[#0f131b] border-b border-[#1c2332] pl-4 pr-2 flex items-center justify-between gap-3 select-none relative z-30"
    >
      {/* Left Brand */}
      <div
        data-tauri-drag-region
        className="flex items-center gap-2.5 min-w-[150px]"
      >
        <div
          data-tauri-drag-region
          className="w-7 h-7 rounded-full bg-[#151a24] border border-[#f5a623]/70 flex items-center justify-center shadow-[0_0_12px_rgba(245,166,35,0.14)]"
        >
          <span className="text-xs font-extrabold text-[#f5b038] tracking-tight pointer-events-none">
            T
          </span>
        </div>
        <span
          data-tauri-drag-region
          className="text-sm font-semibold tracking-tight text-[#f3f6fb]"
        >
          Tonic
        </span>
        <span
          title={
            routerStatus?.running
              ? `llama-swap running (${routerStatus.endpointUrl})`
              : "llama-swap stopped"
          }
          className={`w-2 h-2 rounded-full transition-colors ${
            routerStatus?.running
              ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.75)]"
              : "bg-slate-600"
          }`}
        />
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
            </button>
          );
        })}
      </nav>

      {/* Right Controls + Window Buttons */}
      <div className="flex items-center gap-2">
        {/* Router Status Pill (click copies /v1 URL) */}
        {routerStatus && (
          <button
            onClick={handleCopyEndpoint}
            title={`Click to copy API URL: ${routerStatus.endpointUrl}`}
            className="hidden lg:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#141a24] hover:bg-[#1a2230] border border-[#222c3e] text-xs text-[#9aa4b8] hover:text-[#e6ecf5] transition-colors cursor-pointer"
          >
            <span
              className={`w-2 h-2 rounded-full ${
                routerStatus.running ? "bg-emerald-400" : "bg-slate-500"
              }`}
            />
            <span>
              {copied
                ? "Copied /v1 URL"
                : routerStatus.running
                  ? `Router: Running${routerStatus.runningModels.length > 0 ? ` (${routerStatus.runningModels.length})` : ""}`
                  : "Router: Stopped"}
            </span>
            {copied ? (
              <Check className="w-3 h-3 text-emerald-400" />
            ) : (
              <Copy className="w-3 h-3 text-[#657086]" />
            )}
          </button>
        )}

        {/* Primary Router CTA */}
        {routerStatus && (
          <button
            onClick={onToggleRouter}
            disabled={routerBusy}
            className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50 ${
              routerStatus.running
                ? "bg-[#1a2230] hover:bg-rose-500/15 hover:text-rose-300 hover:border-rose-500/35 border border-[#293448] text-[#d5deed]"
                : "bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] shadow-[0_1px_12px_rgba(245,166,35,0.22)]"
            }`}
            title={
              routerStatus.running
                ? "Stop llama-swap router"
                : "Start llama-swap router"
            }
          >
            {routerStatus.running ? (
              <>
                <Square className="w-3 h-3 fill-current" />
                <span>Stop Router</span>
              </>
            ) : (
              <>
                <Play className="w-3 h-3 fill-current" />
                <span>Start Router</span>
              </>
            )}
          </button>
        )}

        {/* Logs Shortcut */}
        <button
          onClick={() => onSelectTab("monitor")}
          className={`p-1.5 rounded-lg border transition-colors cursor-pointer ${
            activeTab === "monitor"
              ? "bg-[#261e12] border-[#f5a623]/30 text-[#f5b038]"
              : "bg-[#141a24] border-[#222c3e] text-[#8e98ad] hover:text-[#e6ecf5] hover:bg-[#1a2230]"
          }`}
          title="Router & Backend Logs"
        >
          <Terminal className="w-3.5 h-3.5" />
        </button>

        {/* Downloads Popover Trigger */}
        <div className="relative">
          <button
            onClick={() => setShowDownloads((v) => !v)}
            className={`relative p-1.5 rounded-lg border transition-colors cursor-pointer ${
              activeCount > 0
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
            <div className="absolute right-0 mt-2 w-80 bg-[#121721] border border-[#242e40] rounded-xl shadow-2xl p-3 z-50">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-[#f3f6fb]">
                  Downloads
                </span>
                <button
                  onClick={() => setShowDownloads(false)}
                  className="text-[#808ba0] hover:text-[#f3f6fb] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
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
                        <div className="mt-1 flex items-center justify-between text-[11px] text-[#808ba0]">
                          <span className="capitalize">
                            {dl.status === "extracting"
                              ? "Extracting archive..."
                              : dl.status}
                          </span>
                          <span>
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
