import React, { useState } from "react";
import {
  Activity,
  Box,
  Check,
  Copy,
  Cpu,
  Download,
  Play,
  Search,
  Settings,
  Square,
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
  onFocusSearch,
}) => {
  const [showDownloads, setShowDownloads] = useState(false);
  const [copied, setCopied] = useState(false);

  const downloadList = Object.values(downloads);
  const activeCount = downloadList.filter(
    (d) => d.status === "downloading" || d.status === "extracting"
  ).length;

  const navItems: { id: AppTab; label: string; icon: React.ReactNode }[] = [
    { id: "models", label: "Models", icon: <Box className="w-3.5 h-3.5" /> },
    { id: "backends", label: "Backends", icon: <Cpu className="w-3.5 h-3.5" /> },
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

  return (
    <header className="h-12 shrink-0 bg-[#111110] border-b border-[#232320] px-4 flex items-center justify-between select-none relative z-30">
      {/* Left Brand */}
      <div className="flex items-center gap-2.5 min-w-[180px]">
        <div className="w-6 h-6 rounded-full bg-[#1b1a16] border border-[#d8b44c]/70 flex items-center justify-center shadow-sm">
          <span className="text-xs font-extrabold text-[#f0cd66] tracking-tight">
            T
          </span>
        </div>
        <span className="text-sm font-semibold tracking-tight text-[#f4f3ec]">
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
              ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]"
              : "bg-zinc-600"
          }`}
        />
        {routerStatus?.running && routerStatus.runningModels.length > 0 && (
          <span className="text-[11px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/25">
            {routerStatus.runningModels.length} loaded
          </span>
        )}
      </div>

      {/* Center Nav Pill */}
      <nav className="flex items-center gap-1 bg-[#171715] border border-[#262622] rounded-full p-1">
        {navItems.map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelectTab(item.id)}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium transition-all cursor-pointer ${
                active
                  ? "bg-[#282722] text-[#f5f3e8] shadow-sm border border-[#3a3830]"
                  : "text-[#9c9a90] hover:text-[#e4e2d8] border border-transparent"
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Right Controls */}
      <div className="flex items-center gap-2 min-w-[260px] justify-end">
        <button
          onClick={onFocusSearch}
          className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-[#171715] border border-[#262622] text-xs text-[#8f8d84] hover:text-[#dfddd3] hover:border-[#35342e] transition-colors cursor-pointer"
          title="Jump to search (Ctrl+K)"
        >
          <Search className="w-3.5 h-3.5" />
          <span>Search</span>
          <kbd className="text-[10px] px-1 py-0.2 rounded bg-[#22221e] text-[#8f8d84] font-mono">
            Ctrl+K
          </kbd>
        </button>

        {routerStatus && (
          <div className="flex items-center bg-[#171715] border border-[#262622] rounded-md overflow-hidden">
            <button
              onClick={onToggleRouter}
              disabled={routerBusy}
              className={`flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer disabled:opacity-50 ${
                routerStatus.running
                  ? "text-emerald-300 hover:bg-emerald-500/10"
                  : "text-[#e5c158] hover:bg-[#e5c158]/10"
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
                  <span>Stop</span>
                </>
              ) : (
                <>
                  <Play className="w-3 h-3 fill-current" />
                  <span>Start Router</span>
                </>
              )}
            </button>
            <button
              onClick={handleCopyEndpoint}
              className="px-2 py-1 border-l border-[#262622] text-[#9c9a90] hover:text-[#ecebe4] hover:bg-[#22221e] transition-colors cursor-pointer"
              title={`Copy API URL: ${routerStatus.endpointUrl}`}
            >
              {copied ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
            </button>
          </div>
        )}

        {/* Downloads Popover Trigger */}
        <div className="relative">
          <button
            onClick={() => setShowDownloads((v) => !v)}
            className={`relative p-1.5 rounded-md border transition-colors cursor-pointer ${
              activeCount > 0
                ? "bg-[#e5c158]/15 border-[#e5c158]/40 text-[#f0cd66]"
                : "bg-[#171715] border-[#262622] text-[#9c9a90] hover:text-[#ecebe4]"
            }`}
            title="Downloads"
          >
            <Download className="w-3.5 h-3.5" />
            {activeCount > 0 && (
              <span className="absolute -top-1 -right-1 w-4 h-4 rounded-full bg-[#e5c158] text-[#111110] text-[10px] font-bold flex items-center justify-center">
                {activeCount}
              </span>
            )}
          </button>

          {showDownloads && (
            <div className="absolute right-0 mt-2 w-80 bg-[#161614] border border-[#2b2a26] rounded-xl shadow-2xl p-3 z-50">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-[#ecebe4]">
                  Downloads
                </span>
                <button
                  onClick={() => setShowDownloads(false)}
                  className="text-[#8f8d84] hover:text-[#ecebe4] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              {downloadList.length === 0 ? (
                <p className="text-xs text-[#7c7a72] py-4 text-center">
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
                        className="p-2 rounded-lg bg-[#1d1d1a] border border-[#2a2925]"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-xs text-[#ecebe4] font-medium truncate">
                            {dl.label}
                          </span>
                          {(dl.status === "downloading" ||
                            dl.status === "extracting") && (
                            <button
                              onClick={() => onCancelDownload(dl.id)}
                              className="text-[#8f8d84] hover:text-rose-400 cursor-pointer shrink-0"
                              title="Cancel download"
                            >
                              <X className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                        <div className="mt-1.5 h-1.5 w-full bg-[#2a2925] rounded-full overflow-hidden">
                          <div
                            className={`h-full transition-all ${
                              dl.status === "error"
                                ? "bg-rose-500"
                                : dl.status === "done"
                                  ? "bg-emerald-400"
                                  : "bg-[#e5c158]"
                            }`}
                            style={{
                              width: `${dl.status === "done" ? 100 : pct}%`,
                            }}
                          />
                        </div>
                        <div className="mt-1 flex items-center justify-between text-[11px] text-[#8f8d84]">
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
      </div>
    </header>
  );
};
