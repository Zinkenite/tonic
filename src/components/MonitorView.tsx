import React, { useEffect, useRef, useState } from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  Activity,
  Check,
  Copy,
  Cpu,
  ExternalLink,
  HardDrive,
  MemoryStick,
  Play,
  Square,
  Terminal,
  Trash2,
} from "lucide-react";
import {
  formatBytes,
  type LogLine,
  type RouterStatus,
  type SystemSnapshot,
} from "../types";

interface MonitorViewProps {
  routerStatus: RouterStatus | null;
  routerBusy: boolean;
  system: SystemSnapshot | null;
  logs: LogLine[];
  onToggleRouter: () => void;
  onUnloadModel: (modelId: string) => void;
  onUnloadAll: () => void;
  onClearLogs: () => void;
}

export const MonitorView: React.FC<MonitorViewProps> = ({
  routerStatus,
  routerBusy,
  system,
  logs,
  onToggleRouter,
  onUnloadModel,
  onUnloadAll,
  onClearLogs,
}) => {
  const [logFilter, setLogFilter] = useState("");
  const [copied, setCopied] = useState(false);
  const logEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs.length]);

  const filteredLogs = logFilter.trim()
    ? logs.filter((l) =>
        l.message.toLowerCase().includes(logFilter.toLowerCase())
      )
    : logs;

  const ramPct =
    system && system.ramTotalBytes > 0
      ? Math.round((system.ramUsedBytes / system.ramTotalBytes) * 100)
      : 0;

  const handleCopy = () => {
    if (!routerStatus) return;
    navigator.clipboard.writeText(routerStatus.endpointUrl);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="h-full overflow-y-auto p-7 bg-[#0b0e14]">
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Router Control Banner */}
        <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-5 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2.5">
              <h1 className="text-xl font-bold text-[#f3f6fb] tracking-tight">
                llama-swap Router
              </h1>
              <span
                className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium ${
                  routerStatus?.running
                    ? "bg-emerald-500/12 text-emerald-400 border border-emerald-500/25"
                    : "bg-[#1a2130] text-[#808ba0] border border-[#252f42]"
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    routerStatus?.running ? "bg-emerald-400" : "bg-slate-500"
                  }`}
                />
                {routerStatus?.running ? "Running" : "Stopped"}
              </span>
              {routerStatus?.version && (
                <span className="px-2 py-0.5 rounded-md bg-[#1a2130] border border-[#252f42] text-[11px] font-mono text-[#9aa4b8]">
                  {routerStatus.version}
                </span>
              )}
            </div>
            <div className="flex items-center gap-2 text-xs text-[#8792a7]">
              <span>OpenAI / Anthropic API:</span>
              <code className="px-2 py-0.5 rounded-md bg-[#0d1118] border border-[#1d2534] text-[#f5b038]">
                {routerStatus?.endpointUrl ?? "http://127.0.0.1:8080/v1"}
              </code>
              <button
                onClick={handleCopy}
                className="text-[#8792a7] hover:text-[#f3f6fb] cursor-pointer"
                title="Copy API URL"
              >
                {copied ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
              </button>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={onToggleRouter}
              disabled={routerBusy}
              className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50 ${
                routerStatus?.running
                  ? "bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-rose-200"
                  : "bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14]"
              }`}
            >
              {routerStatus?.running ? (
                <>
                  <Square className="w-3.5 h-3.5 fill-current" />
                  <span>Stop Router</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>Start Router</span>
                </>
              )}
            </button>

            {routerStatus?.running && (
              <>
                <button
                  onClick={onUnloadAll}
                  className="px-3.5 py-2 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#d5deed] cursor-pointer"
                >
                  Unload All
                </button>
                <button
                  onClick={() => openUrl(routerStatus.uiUrl)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#d5deed] cursor-pointer"
                >
                  <span>llama-swap UI</span>
                  <ExternalLink className="w-3.5 h-3.5" />
                </button>
              </>
            )}
          </div>
        </div>

        {/* Hardware Telemetry Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
          <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-4">
            <div className="flex items-center justify-between text-xs text-[#8792a7]">
              <span>CPU Usage</span>
              <Cpu className="w-4 h-4 text-[#f5b038]" />
            </div>
            <div className="text-2xl font-semibold text-[#f3f6fb] mt-2 font-mono">
              {system ? `${system.cpuUsagePct.toFixed(0)}%` : "—"}
            </div>
            <div className="mt-3 h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
              <div
                className="h-full bg-[#f5a623]"
                style={{
                  width: `${Math.min(100, Math.round(system?.cpuUsagePct ?? 0))}%`,
                }}
              />
            </div>
          </div>

          <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-4">
            <div className="flex items-center justify-between text-xs text-[#8792a7]">
              <span>System RAM</span>
              <MemoryStick className="w-4 h-4 text-sky-400" />
            </div>
            <div className="text-lg font-semibold text-[#f3f6fb] mt-2 font-mono">
              {system
                ? `${formatBytes(system.ramUsedBytes)} / ${formatBytes(system.ramTotalBytes)}`
                : "—"}
            </div>
            <div className="mt-3 h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
              <div
                className="h-full bg-sky-400"
                style={{ width: `${ramPct}%` }}
              />
            </div>
          </div>

          <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-4">
            <div className="flex items-center justify-between text-xs text-[#8792a7]">
              <span className="truncate">
                {system?.gpus[0]?.name ?? "GPU"}
              </span>
              <Activity className="w-4 h-4 text-emerald-400 shrink-0" />
            </div>
            <div className="text-lg font-semibold text-[#f3f6fb] mt-2 font-mono">
              {system?.gpus[0]?.vramUsedMb !== null &&
              system?.gpus[0]?.vramUsedMb !== undefined &&
              system?.gpus[0]?.vramTotalMb
                ? `${(system.gpus[0].vramUsedMb / 1024).toFixed(1)} / ${(system.gpus[0].vramTotalMb / 1024).toFixed(1)} GB`
                : system?.gpus[0]?.vramTotalMb
                  ? `${(system.gpus[0].vramTotalMb / 1024).toFixed(1)} GB VRAM`
                  : "—"}
            </div>
            <div className="flex items-center justify-between text-[11px] text-[#788399] mt-2 font-mono">
              <span>
                Util:{" "}
                {system?.gpus[0]?.utilizationPct !== null &&
                system?.gpus[0]?.utilizationPct !== undefined
                  ? `${system.gpus[0].utilizationPct}%`
                  : "—"}
              </span>
              <span>
                Temp:{" "}
                {system?.gpus[0]?.temperatureC !== null &&
                system?.gpus[0]?.temperatureC !== undefined
                  ? `${system.gpus[0].temperatureC}°C`
                  : "—"}
              </span>
            </div>
          </div>

          <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-4">
            <div className="flex items-center justify-between text-xs text-[#8792a7]">
              <span>Models Drive ({system?.storage.mountPoint ?? "C:\\"})</span>
              <HardDrive className="w-4 h-4 text-violet-400" />
            </div>
            <div className="text-lg font-semibold text-[#f3f6fb] mt-2 font-mono">
              {system
                ? `${formatBytes(system.storage.usedBytes)} / ${formatBytes(system.storage.totalBytes)}`
                : "—"}
            </div>
            <div className="mt-3 h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
              <div
                className="h-full bg-violet-400"
                style={{
                  width: `${
                    system && system.storage.totalBytes > 0
                      ? Math.round(
                          (system.storage.usedBytes /
                            system.storage.totalBytes) *
                            100
                        )
                      : 0
                  }%`,
                }}
              />
            </div>
          </div>
        </div>

        {/* Active Models + System Inference Processes */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-4">
            <h2 className="text-xs font-bold uppercase tracking-wider text-[#c7d0e2] mb-3">
              Loaded in llama-swap ({routerStatus?.runningModels.length ?? 0})
            </h2>
            {(routerStatus?.runningModels.length ?? 0) === 0 ? (
              <p className="text-xs text-[#6c778c] py-4">
                No models are currently loaded in VRAM via llama-swap.
              </p>
            ) : (
              <div className="space-y-2">
                {routerStatus!.runningModels.map((modelId) => (
                  <div
                    key={modelId}
                    className="flex items-center justify-between px-3 py-2 rounded-lg bg-[#171d29] border border-[#232c3d]"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="w-2 h-2 rounded-full bg-emerald-400 shrink-0" />
                      <span className="text-xs font-mono text-[#f3f6fb] truncate">
                        {modelId}
                      </span>
                    </div>
                    <button
                      onClick={() => onUnloadModel(modelId)}
                      className="px-2.5 py-1 rounded-md bg-rose-500/15 hover:bg-rose-500/25 text-[11px] text-rose-300 cursor-pointer shrink-0"
                    >
                      Unload
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-4">
            <h2 className="text-xs font-bold uppercase tracking-wider text-[#c7d0e2] mb-3">
              Detected Local AI Processes (
              {system?.inferenceProcesses.length ?? 0})
            </h2>
            {(system?.inferenceProcesses.length ?? 0) === 0 ? (
              <p className="text-xs text-[#6c778c] py-4">
                No local inference servers detected on this machine.
              </p>
            ) : (
              <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
                {system!.inferenceProcesses.map((p) => (
                  <div
                    key={p.pid}
                    className="flex items-center justify-between px-3 py-2 rounded-lg bg-[#171d29] border border-[#232c3d] text-xs"
                  >
                    <div className="min-w-0">
                      <div className="font-mono text-[#e6ecf5] truncate">
                        {p.name}{" "}
                        <span className="text-[#6c778c]">(PID {p.pid})</span>
                      </div>
                      {p.cmd && (
                        <div className="text-[10px] font-mono text-[#6c778c] truncate max-w-md">
                          {p.cmd}
                        </div>
                      )}
                    </div>
                    <span className="font-mono text-[#a6b0c4] shrink-0 ml-2">
                      {p.memoryMb} MB
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Live Logs */}
        <div className="rounded-xl bg-[#0f131b] border border-[#1e2636] flex flex-col">
          <div className="px-4 py-3 border-b border-[#1c2332] flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#e6ecf5]">
              <Terminal className="w-3.5 h-3.5 text-[#f5b038]" />
              <span>Router & Backend Logs</span>
            </div>
            <div className="flex items-center gap-2">
              <input
                value={logFilter}
                onChange={(e) => setLogFilter(e.target.value)}
                placeholder="Filter logs..."
                className="px-2.5 py-1 rounded-lg bg-[#141a24] border border-[#222c3e] text-xs text-[#e6ecf5] focus:outline-none focus:border-[#f5a623]/60"
              />
              <button
                onClick={onClearLogs}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#161c28] hover:bg-[#1f2839] border border-[#242e40] text-xs text-[#9aa4b8] cursor-pointer"
              >
                <Trash2 className="w-3 h-3" />
                <span>Clear</span>
              </button>
            </div>
          </div>
          <div className="p-3 h-64 overflow-y-auto font-mono text-[11px] space-y-1">
            {filteredLogs.length === 0 ? (
              <div className="text-[#657086] py-6 text-center">
                Start llama-swap to stream live router and inference server
                logs.
              </div>
            ) : (
              filteredLogs.map((l, idx) => (
                <div key={idx} className="flex gap-2 leading-relaxed">
                  <span className="text-[#5d687e] shrink-0">{l.timestamp}</span>
                  <span
                    className={
                      l.level === "warn"
                        ? "text-amber-300/90 break-all"
                        : "text-[#c8d2e3] break-all"
                    }
                  >
                    {l.message}
                  </span>
                </div>
              ))
            )}
            <div ref={logEndRef} />
          </div>
        </div>
      </div>
    </div>
  );
};
