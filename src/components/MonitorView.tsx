import React, { useEffect, useMemo, useRef, useState } from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import hljs from "highlight.js/lib/core";
import yamlLang from "highlight.js/lib/languages/yaml";
import {
  Activity,
  AlertTriangle,
  ArrowDown,
  Box,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  Cpu,
  ExternalLink,
  FileCode2,
  FolderOpen,
  HardDrive,
  MemoryStick,
  MessageSquare,
  Pause,
  Play,
  RefreshCw,
  RotateCw,
  Send,
  ShieldAlert,
  Skull,
  Terminal,
  Trash2,
  WrapText,
  X,
} from "lucide-react";
import { api } from "../api";
import { ConfirmDialog } from "./ConfirmDialog";
import { Select } from "./Select";
import {
  formatBytes,
  type ConcurrencyMode,
  type LocalModel,
  type LogLine,
  type ModelTestResult,
  type RouterStatus,
  type RunningInferenceProcess,
  type SystemSnapshot,
  type TelemetrySample,
} from "../types";

hljs.registerLanguage("yaml", yamlLang);

interface MonitorViewProps {
  isActive?: boolean;
  routerStatus: RouterStatus | null;
  routerBusy: boolean;
  system: SystemSnapshot | null;
  telemetryHistory: TelemetrySample[];
  telemetryStale: boolean;
  lastTelemetryAt: number | null;
  localModels: LocalModel[];
  logs: LogLine[];
  concurrencyMode: ConcurrencyMode;
  defaultTtlSecs: number;
  onToggleRouter: () => void;
  onRestartRouter: () => Promise<void>;
  onLoadModel: (modelId: string) => Promise<void>;
  onUnloadModel: (modelId: string) => Promise<void>;
  onUnloadAll: () => Promise<void>;
  onKillProcess: (pid: number) => Promise<void>;
  onClearLogs: () => void;
  onRefreshMonitor: () => Promise<void>;
  onOpenFolder: (path: string) => void;
  onGoToSettings: () => void;
  onGoToModels: () => void;
  onGoToBackends: () => void;
  onChatWithModel: (modelId: string) => void;
}

const CONCURRENCY_LABELS: Record<ConcurrencyMode, string> = {
  single: "Single Swap",
  byTask: "1 per Task",
  concurrent: "Multi-Model",
};

type ConsoleTab = "logs" | "yaml" | "connect";
type LogLevelFilter = "all" | "info" | "warn" | "error";
type SnippetTab = "powershell" | "curl" | "python" | "apps";
type SnippetEndpoint = "chat" | "tts" | "stt";

const MAX_LOG_BUFFER = 500;

function barTone(pct: number): string {
  if (pct >= 90) return "bg-rose-500";
  if (pct >= 75) return "bg-amber-400";
  return "bg-emerald-400";
}

function strokeTone(pct: number): string {
  if (pct >= 90) return "#f43f5e";
  if (pct >= 75) return "#fbbf24";
  return "#34d399";
}

function pctTextTone(pct: number): string {
  if (pct >= 90) return "text-rose-400";
  if (pct >= 75) return "text-amber-400";
  return "text-[#9aa4b8]";
}

function tempTone(tempC: number): string {
  if (tempC >= 85) return "text-rose-400";
  if (tempC >= 75) return "text-amber-400";
  return "text-[#9aa4b8]";
}

function formatMb(mb: number): string {
  if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`;
  return `${Math.round(mb)} MB`;
}

function formatUptime(secs?: number | null): string {
  if (secs === null || secs === undefined || secs < 0) return "";
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  if (hrs < 24) return `${hrs}h ${remMins}m`;
  const days = Math.floor(hrs / 24);
  return `${days}d ${hrs % 24}h`;
}

function formatTtl(secs: number): string {
  if (secs <= 0) return "No TTL";
  if (secs >= 3600 && secs % 3600 === 0) return `TTL ${secs / 3600}h`;
  if (secs >= 60) return `TTL ${Math.round(secs / 60)}m`;
  return `TTL ${secs}s`;
}

function tokenizeCmd(cmd: string): string[] {
  const tokens: string[] = [];
  let cur = "";
  let inQuote = false;
  for (let i = 0; i < cmd.length; i++) {
    const ch = cmd[i];
    if (ch === '"') {
      inQuote = !inQuote;
    } else if (/\s/.test(ch) && !inQuote) {
      if (cur) {
        tokens.push(cur);
        cur = "";
      }
    } else {
      cur += ch;
    }
  }
  if (cur) tokens.push(cur);
  return tokens;
}

function baseName(path: string): string {
  const cleaned = path.replace(/[\\/]+$/, "");
  const parts = cleaned.split(/[\\/]/);
  return parts[parts.length - 1] || cleaned;
}

function summarizeProcessCmd(cmd: string): string[] {
  if (!cmd.trim()) return [];
  const tokens = tokenizeCmd(cmd);
  const tags: string[] = [];

  for (let i = 1; i < tokens.length; i++) {
    const tok = tokens[i];
    const next = tokens[i + 1];

    if (tok === "--listen" && next) {
      tags.push(next);
      i++;
    } else if (tok.startsWith("--listen=")) {
      tags.push(tok.slice("--listen=".length));
    } else if ((tok === "--port" || tok === "--listen-port") && next) {
      tags.push(`:${next}`);
      i++;
    } else if (tok.startsWith("--port=")) {
      tags.push(`:${tok.slice("--port=".length)}`);
    } else if ((tok === "-m" || tok === "--model") && next) {
      tags.push(baseName(next));
      i++;
    } else if ((tok === "-c" || tok === "--ctx-size") && next) {
      tags.push(`ctx ${next}`);
      i++;
    } else if ((tok === "-ngl" || tok === "--n-gpu-layers") && next) {
      tags.push(`ngl ${next}`);
      i++;
    } else if (tok === "--config" && next) {
      tags.push(baseName(next));
      i++;
    } else if (tok.startsWith("--provider=")) {
      tags.push(tok.slice("--provider=".length));
    } else if (tok === "--embedding") {
      tags.push("embed");
    } else if (tok === "--family" && next) {
      tags.push(next);
      i++;
    } else if (tok === "--task" && next) {
      tags.push(next);
      i++;
    } else if (tok === "--backend" && next) {
      tags.push(next);
      i++;
    }
  }

  return tags;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderHighlightedText(text: string, query: string): React.ReactNode {
  if (!query) return text;
  const lowerText = text.toLowerCase();
  const lowerQuery = query.toLowerCase();
  const parts: React.ReactNode[] = [];
  let cursor = 0;
  let matchIdx = lowerText.indexOf(lowerQuery, cursor);
  let key = 0;

  while (matchIdx !== -1) {
    if (matchIdx > cursor) {
      parts.push(text.slice(cursor, matchIdx));
    }
    parts.push(
      <mark
        key={key++}
        className="bg-[#f5a623]/25 text-[#fde68a] rounded px-0.5"
      >
        {text.slice(matchIdx, matchIdx + query.length)}
      </mark>
    );
    cursor = matchIdx + query.length;
    matchIdx = lowerText.indexOf(lowerQuery, cursor);
  }
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
}

const Sparkline: React.FC<{
  values: number[];
  latestPct: number;
  width?: number;
  height?: number;
}> = ({ values, latestPct, width = 64, height = 22 }) => {
  const color = strokeTone(latestPct);
  const pts =
    values.length >= 2
      ? values
      : [values[0] ?? latestPct, values[0] ?? latestPct];
  const stepX = width / Math.max(1, pts.length - 1);
  const coords = pts.map((v, i) => {
    const clamped = Math.max(0, Math.min(100, v));
    const x = i * stepX;
    const y = height - 2 - (clamped / 100) * (height - 4);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const areaCoords = `0,${height} ${coords.join(" ")} ${width},${height}`;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      className="shrink-0 overflow-visible"
      aria-hidden="true"
    >
      <polygon points={areaCoords} fill={color} fillOpacity={0.12} />
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={coords.join(" ")}
      />
    </svg>
  );
};

export const MonitorView: React.FC<MonitorViewProps> = ({
  isActive = true,
  routerStatus,
  routerBusy,
  system,
  telemetryHistory,
  telemetryStale,
  lastTelemetryAt,
  localModels,
  logs,
  concurrencyMode,
  defaultTtlSecs,
  onToggleRouter,
  onRestartRouter,
  onLoadModel,
  onUnloadModel,
  onUnloadAll,
  onKillProcess,
  onClearLogs,
  onRefreshMonitor,
  onOpenFolder,
  onGoToSettings,
  onGoToModels,
  onGoToBackends,
  onChatWithModel,
}) => {
  const [consoleTab, setConsoleTab] = useState<ConsoleTab>("logs");
  const [logFilter, setLogFilter] = useState("");
  const [levelFilter, setLevelFilter] = useState<LogLevelFilter>("all");
  const [followLogs, setFollowLogs] = useState(true);
  const [wrapLogs, setWrapLogs] = useState(true);
  const [unreadCount, setUnreadCount] = useState(0);

  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const [yamlConfig, setYamlConfig] = useState("");
  const [yamlLoading, setYamlLoading] = useState(false);

  // Active model busy states & quick-load
  const [unloadingIds, setUnloadingIds] = useState<Set<string>>(new Set());
  const [unloadingAll, setUnloadingAll] = useState(false);
  const [quickLoadId, setQuickLoadId] = useState("");
  const [quickLoadBusy, setQuickLoadBusy] = useState(false);

  // Process details & kill confirmation
  const [expandedPids, setExpandedPids] = useState<Set<number>>(new Set());
  const [killTarget, setKillTarget] = useState<RunningInferenceProcess | null>(
    null
  );
  const [killBusy, setKillBusy] = useState(false);

  // Connect & Smoke Test
  const [snippetTab, setSnippetTab] = useState<SnippetTab>("powershell");
  const [snippetEndpoint, setSnippetEndpoint] = useState<SnippetEndpoint>("chat");
  const [testModelId, setTestModelId] = useState("");
  const [testPrompt, setTestPrompt] = useState("Reply with just: OK");
  const [testBusy, setTestBusy] = useState(false);
  const [testResult, setTestResult] = useState<ModelTestResult | null>(null);
  const [testError, setTestError] = useState<string | null>(null);

  const logScrollRef = useRef<HTMLDivElement>(null);
  const prevLogLenRef = useRef(logs.length);

  const copyWithFeedback = (key: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => {
      setCopiedKey((prev) => (prev === key ? null : prev));
    }, 1500);
  };

  const routableModels = useMemo(
    () => localModels.filter((m) => m.routable),
    [localModels]
  );

  const testableModels = useMemo(
    () =>
      routableModels.filter(
        (m) => m.task === "chat" || m.task === "vision" || m.task === "embed"
      ),
    [routableModels]
  );

  const localModelById = useMemo(() => {
    const map = new Map<string, LocalModel>();
    for (const m of localModels) map.set(m.id, m);
    return map;
  }, [localModels]);

  const runningStateById = useMemo(() => {
    const map = new Map<string, string>();
    for (const entry of routerStatus?.runningModelStates ?? []) {
      map.set(entry.id, entry.state);
    }
    return map;
  }, [routerStatus?.runningModelStates]);

  // Keep testModelId valid (auto-heals if deleted or unroutable)
  useEffect(() => {
    const validIds = new Set([
      ...testableModels.map((m) => m.id),
      ...(routerStatus?.runningModels ?? []).filter((id) => {
        const meta = localModelById.get(id);
        return (
          !meta ||
          meta.task === "chat" ||
          meta.task === "vision" ||
          meta.task === "embed"
        );
      }),
    ]);
    if (testModelId && validIds.has(testModelId)) return;

    const runningTestable = (routerStatus?.runningModels ?? []).find((id) =>
      validIds.has(id)
    );
    if (runningTestable) {
      setTestModelId(runningTestable);
    } else if (testableModels.length > 0) {
      setTestModelId(testableModels[0].id);
    } else {
      setTestModelId("");
    }
  }, [routerStatus?.runningModels, testableModels, localModelById, testModelId]);

  // Keep quickLoadId valid
  useEffect(() => {
    if (quickLoadId && routableModels.some((m) => m.id === quickLoadId)) return;
    setQuickLoadId(routableModels[0]?.id ?? "");
  }, [routableModels, quickLoadId]);

  const loadFullYaml = async () => {
    setYamlLoading(true);
    try {
      const y = await api.getGeneratedConfigYaml();
      setYamlConfig(y);
    } catch {
      setYamlConfig("# Failed to load generated llama-swap-config.yaml");
    } finally {
      setYamlLoading(false);
    }
  };

  useEffect(() => {
    if (isActive && consoleTab === "yaml") {
      loadFullYaml();
    }
  }, [isActive, consoleTab, localModels, concurrencyMode]);

  const highlightedYaml = useMemo(() => {
    const src = yamlConfig || "# No routable models configured yet.";
    try {
      return hljs.highlight(src, { language: "yaml" }).value;
    } catch {
      return escapeHtml(src);
    }
  }, [yamlConfig]);

  // Auto-scroll & unread log tracking
  useEffect(() => {
    const delta = logs.length - prevLogLenRef.current;
    prevLogLenRef.current = logs.length;

    if (logs.length === 0) {
      setUnreadCount(0);
      return;
    }

    if (isActive && followLogs && consoleTab === "logs" && logScrollRef.current) {
      logScrollRef.current.scrollTop = logScrollRef.current.scrollHeight;
      setUnreadCount(0);
    } else if (delta > 0) {
      setUnreadCount((c) => c + delta);
    }
  }, [isActive, logs.length, followLogs, consoleTab]);

  const jumpToBottom = () => {
    setFollowLogs(true);
    setUnreadCount(0);
    if (logScrollRef.current) {
      logScrollRef.current.scrollTop = logScrollRef.current.scrollHeight;
    }
  };

  const handleLogScroll = () => {
    const el = logScrollRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 28;
    if (!atBottom && followLogs) {
      setFollowLogs(false);
    } else if (atBottom && !followLogs) {
      setFollowLogs(true);
      setUnreadCount(0);
    }
  };

  const logCounts = useMemo(() => {
    let warn = 0;
    let error = 0;
    for (const l of logs) {
      if (l.level === "error") error++;
      else if (l.level === "warn") warn++;
    }
    return { warn, error };
  }, [logs]);

  const trimmedQuery = logFilter.trim();
  const filteredLogs = useMemo(() => {
    const q = trimmedQuery.toLowerCase();
    return logs.filter((l) => {
      if (levelFilter !== "all" && l.level !== levelFilter) return false;
      if (q && !l.message.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [logs, trimmedQuery, levelFilter]);

  const cpuPct = Math.min(100, Math.round(system?.cpuUsagePct ?? 0));
  const ramPct =
    system && system.ramTotalBytes > 0
      ? Math.round((system.ramUsedBytes / system.ramTotalBytes) * 100)
      : 0;
  const ramFreeBytes = system
    ? Math.max(0, system.ramTotalBytes - system.ramUsedBytes)
    : 0;

  const storagePct =
    system && system.storage.totalBytes > 0
      ? Math.round((system.storage.usedBytes / system.storage.totalBytes) * 100)
      : 0;
  const storageFreeBytes = system
    ? Math.max(0, system.storage.totalBytes - system.storage.usedBytes)
    : 0;

  const cpuSeries = useMemo(
    () => telemetryHistory.map((s) => s.cpuPct),
    [telemetryHistory]
  );
  const ramSeries = useMemo(
    () => telemetryHistory.map((s) => s.ramPct),
    [telemetryHistory]
  );
  const cpuPeak = useMemo(
    () => (cpuSeries.length ? Math.max(...cpuSeries) : cpuPct),
    [cpuSeries, cpuPct]
  );

  const isRunning = Boolean(routerStatus?.running);
  const isManaged = Boolean(routerStatus?.managedByTonic);
  const isExternalRunning = isRunning && !isManaged;
  const missingBinary = Boolean(routerStatus && !routerStatus.binaryPath);
  const isLanExposed =
    routerStatus?.listenHost === "0.0.0.0" || routerStatus?.listenHost === "::";

  const runningModels = routerStatus?.runningModels ?? [];
  const externalRouterProc = useMemo(() => {
    if (!isExternalRunning || !system) return null;
    return (
      system.inferenceProcesses.find(
        (p) => !p.managedByTonic && p.name.toLowerCase().includes("llama-swap")
      ) ?? null
    );
  }, [isExternalRunning, system]);

  const endpointUrl = routerStatus?.endpointUrl ?? "http://127.0.0.1:8080/v1";
  const anthropicBaseUrl = endpointUrl.replace(/\/v1\/?$/, "");
  const exampleModel = testModelId || "your-model-id";
  const exampleTtsModel =
    localModels.find((m) => m.task === "tts" && m.routable)?.id ??
    localModels.find((m) => m.task === "tts")?.id ??
    "your-tts-model-id";
  const exampleSttModel =
    localModels.find((m) => m.task === "stt" && m.routable)?.id ??
    localModels.find((m) => m.task === "stt")?.id ??
    "your-stt-model-id";
  const selectedTestMeta = testModelId ? localModelById.get(testModelId) : null;
  const isEmbedTest = selectedTestMeta?.task === "embed";

  const snippetText = useMemo(() => {
    if (snippetEndpoint === "tts") {
      if (snippetTab === "powershell") {
        return `$body = @{
  model    = "${exampleTtsModel}"
  voice    = "Vivian"
  input    = "Hello from Tonic!"
  instruct = "Speak warmly and clearly"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "${endpointUrl}/audio/speech" \`
  -ContentType "application/json" -Body $body -OutFile "speech.wav"`;
      }
      if (snippetTab === "curl") {
        return `curl ${endpointUrl}/audio/speech \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${exampleTtsModel}","voice":"Vivian","input":"Hello from Tonic!","instruct":"Speak warmly and clearly"}' \\
  -o speech.wav`;
      }
      if (snippetTab === "python") {
        return `from openai import OpenAI
client = OpenAI(base_url="${endpointUrl}", api_key="tonic")
with client.audio.speech.with_streaming_response.create(
    model="${exampleTtsModel}",
    voice="Vivian",
    input="Hello from Tonic!",
    extra_body={"instruct": "Speak warmly and clearly"},
) as resp:
    resp.stream_to_file("speech.wav")`;
      }
      return `OpenAI Speech URL:  ${endpointUrl}/audio/speech
API Key:            tonic (any non-empty string)
TTS Model ID:       ${exampleTtsModel}
Output Format:      audio/wav (OpenAI-compatible /v1/audio/speech)`;
    }

    if (snippetEndpoint === "stt") {
      if (snippetTab === "powershell") {
        return `curl.exe -s ${endpointUrl}/audio/transcriptions \`
  -F "model=${exampleSttModel}" \`
  -F "file=@sample.wav"`;
      }
      if (snippetTab === "curl") {
        return `curl ${endpointUrl}/audio/transcriptions \\
  -F "model=${exampleSttModel}" \\
  -F "file=@sample.wav"`;
      }
      if (snippetTab === "python") {
        return `from openai import OpenAI
client = OpenAI(base_url="${endpointUrl}", api_key="tonic")
with open("sample.wav", "rb") as audio:
    resp = client.audio.transcriptions.create(
        model="${exampleSttModel}",
        file=audio,
    )
print(resp.text)`;
      }
      return `OpenAI Transcribe:  ${endpointUrl}/audio/transcriptions
API Key:            tonic (any non-empty string)
STT Model ID:       ${exampleSttModel}
Formats:            WAV (and MP3/FLAC/OGG for audio.cpp)`;
    }

    if (snippetTab === "powershell") {
      if (isEmbedTest) {
        return `$body = @{
  model = "${exampleModel}"
  input = "Hello from PowerShell"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "${endpointUrl}/embeddings" \`
  -ContentType "application/json" -Body $body`;
      }
      return `$body = @{
  model    = "${exampleModel}"
  messages = @(@{ role = "user"; content = "Hello!" })
} | ConvertTo-Json -Depth 4
(Invoke-RestMethod -Method Post -Uri "${endpointUrl}/chat/completions" \`
  -ContentType "application/json" -Body $body).choices[0].message.content`;
    }
    if (snippetTab === "curl") {
      if (isEmbedTest) {
        return `curl ${endpointUrl}/embeddings \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${exampleModel}","input":"Hello!"}'`;
      }
      return `curl ${endpointUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${exampleModel}","messages":[{"role":"user","content":"Hello!"}]}'`;
    }
    if (snippetTab === "python") {
      if (isEmbedTest) {
        return `from openai import OpenAI
client = OpenAI(base_url="${endpointUrl}", api_key="tonic")
resp = client.embeddings.create(model="${exampleModel}", input="Hello!")
print(len(resp.data[0].embedding), "dimensions")`;
      }
      return `from openai import OpenAI
client = OpenAI(base_url="${endpointUrl}", api_key="tonic")
resp = client.chat.completions.create(
    model="${exampleModel}",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)`;
    }
    return `OpenAI Base URL:    ${endpointUrl}
Anthropic Base URL: ${anthropicBaseUrl}
API Key:            tonic (any non-empty string)
Model ID:           ${exampleModel}
Clients:            Open WebUI, Continue, Cursor, Cline, Claude Code`;
  }, [
    snippetTab,
    snippetEndpoint,
    endpointUrl,
    anthropicBaseUrl,
    exampleModel,
    exampleTtsModel,
    exampleSttModel,
    isEmbedTest,
  ]);

  const handleRunSmokeTest = async () => {
    if (!testModelId || !isRunning) return;
    setTestBusy(true);
    setTestError(null);
    setTestResult(null);
    try {
      const res = await api.testModelInference(
        testModelId,
        testPrompt.trim() || (isEmbedTest ? "Tonic embedding check" : "Hello")
      );
      setTestResult(res);
    } catch (err) {
      setTestError(String(err));
    } finally {
      setTestBusy(false);
    }
  };

  const handleUnloadOne = async (modelId: string) => {
    setUnloadingIds((prev) => new Set(prev).add(modelId));
    try {
      await onUnloadModel(modelId);
    } finally {
      setUnloadingIds((prev) => {
        const next = new Set(prev);
        next.delete(modelId);
        return next;
      });
    }
  };

  const handleUnloadAllClick = async () => {
    if (runningModels.length === 0 || unloadingAll) return;
    setUnloadingAll(true);
    try {
      await onUnloadAll();
    } finally {
      setUnloadingAll(false);
    }
  };

  const handleQuickLoad = async () => {
    if (!quickLoadId || quickLoadBusy) return;
    setQuickLoadBusy(true);
    try {
      await onLoadModel(quickLoadId);
    } finally {
      setQuickLoadBusy(false);
    }
  };

  const handleManualRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefreshMonitor();
    } finally {
      setTimeout(() => setRefreshing(false), 300);
    }
  };

  const toggleExpandPid = (pid: number) => {
    setExpandedPids((prev) => {
      const next = new Set(prev);
      if (next.has(pid)) next.delete(pid);
      else next.add(pid);
      return next;
    });
  };

  const gpusToShow = system?.gpus.length ? system.gpus : [null];
  const unroutableCount = Math.max(
    0,
    localModels.length - routableModels.length
  );

  return (
    <div className="h-full flex flex-col overflow-y-auto bg-[#0b0e14] px-5 py-4 gap-3.5">
      {/* Row 1: Compact Operational Header Strip */}
      <div className="shrink-0 rounded-xl bg-[#131822] border border-[#1e2636] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center flex-wrap gap-2 min-w-0">
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium ${
              missingBinary
                ? "bg-rose-500/12 text-rose-300 border border-rose-500/30"
                : isRunning
                  ? "bg-emerald-500/12 text-emerald-400 border border-emerald-500/25"
                  : "bg-[#1a2130] text-[#808ba0] border border-[#252f42]"
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                missingBinary
                  ? "bg-rose-400"
                  : isRunning
                    ? "bg-emerald-400"
                    : "bg-slate-500"
              }`}
            />
            {missingBinary
              ? "llama-swap Missing"
              : isRunning
                ? "Router Running"
                : "Router Stopped"}
          </span>

          {isRunning && (
            <span
              className={`px-2 py-0.5 rounded-md text-[11px] border ${
                isManaged
                  ? "bg-[#1a2130] border-[#252f42] text-[#9aa4b8]"
                  : "bg-sky-500/12 border-sky-500/30 text-sky-300"
              }`}
              title={
                isManaged
                  ? routerStatus?.binaryPath ?? "Managed by Tonic"
                  : "Launched outside Tonic (e.g. Windows startup or external terminal)"
              }
            >
              {isManaged
                ? `Managed${routerStatus?.uptimeSecs != null ? ` · Up ${formatUptime(routerStatus.uptimeSecs)}` : ""}`
                : "External Process"}
            </span>
          )}

          {routerStatus?.version && (
            <span
              className="px-2 py-0.5 rounded-md bg-[#1a2130] border border-[#252f42] text-[11px] font-mono text-[#9aa4b8]"
              title={routerStatus.binaryPath ?? undefined}
            >
              {routerStatus.version}
            </span>
          )}

          <button
            type="button"
            onClick={onGoToSettings}
            title="Change global model concurrency mode in Settings"
            className="px-2 py-0.5 rounded-md bg-[#1a2130] hover:bg-[#232d40] border border-[#252f42] text-[11px] text-[#f5b038] cursor-pointer transition-colors"
          >
            Mode: {CONCURRENCY_LABELS[concurrencyMode]}
          </button>

          <button
            type="button"
            onClick={onGoToModels}
            title={
              unroutableCount > 0
                ? `${routableModels.length} routable models, ${unroutableCount} missing an installed backend`
                : `${routableModels.length} routable models configured`
            }
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#1a2130] hover:bg-[#232d40] border border-[#252f42] text-[11px] font-mono text-[#9aa4b8] hover:text-[#e6ecf5] cursor-pointer transition-colors"
          >
            <Box className="w-3 h-3 text-[#687389]" />
            <span>
              {routableModels.length}
              {unroutableCount > 0 ? `/${localModels.length}` : ""} routable
            </span>
          </button>

          {isLanExposed && (
            <span
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-amber-500/12 border border-amber-500/30 text-[11px] text-amber-300"
              title={`Listening on ${routerStatus?.listenHost}:${routerStatus?.listenPort} — reachable from your local network without authentication`}
            >
              <ShieldAlert className="w-3 h-3" />
              <span>LAN Exposed ({routerStatus?.listenHost})</span>
            </span>
          )}

          {telemetryStale && (
            <button
              type="button"
              onClick={handleManualRefresh}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-amber-500/12 border border-amber-500/30 text-[11px] text-amber-300 hover:bg-amber-500/20 cursor-pointer transition-colors"
              title={
                lastTelemetryAt
                  ? `Last updated ${new Date(lastTelemetryAt).toLocaleTimeString()}`
                  : "Telemetry poll failed"
              }
            >
              <AlertTriangle className="w-3 h-3" />
              <span>Telemetry Stale · Retry</span>
            </button>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          {missingBinary ? (
            <button
              type="button"
              onClick={onGoToBackends}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer transition-colors"
            >
              <span>Install llama-swap</span>
            </button>
          ) : !isRunning ? (
            <button
              type="button"
              onClick={onToggleRouter}
              disabled={routerBusy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
            >
              <Play className="w-3 h-3 fill-current" />
              <span>{routerBusy ? "Starting..." : "Start Router"}</span>
            </button>
          ) : (
            <>
              {isManaged ? (
                <button
                  type="button"
                  onClick={onRestartRouter}
                  disabled={routerBusy}
                  title="Restart Tonic-managed llama-swap router"
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#d5deed] cursor-pointer transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
                >
                  <RotateCw
                    className={`w-3.5 h-3.5 ${routerBusy ? "animate-spin" : ""}`}
                  />
                  <span>{routerBusy ? "Restarting..." : "Restart"}</span>
                </button>
              ) : (
                externalRouterProc && (
                  <button
                    type="button"
                    onClick={() => setKillTarget(externalRouterProc)}
                    title="Terminate external llama-swap process so Tonic can manage it"
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-rose-500/12 hover:bg-rose-500/22 border border-rose-500/30 text-xs text-rose-300 cursor-pointer transition-colors"
                  >
                    <Skull className="w-3.5 h-3.5" />
                    <span>Stop External</span>
                  </button>
                )
              )}

              <button
                type="button"
                onClick={handleUnloadAllClick}
                disabled={runningModels.length === 0 || unloadingAll}
                title={
                  runningModels.length === 0
                    ? "No models currently loaded"
                    : "Unload all active models from memory"
                }
                className="px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#d5deed] cursor-pointer transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {unloadingAll ? "Unloading..." : "Unload All"}
              </button>

              <button
                type="button"
                onClick={() => routerStatus && openUrl(routerStatus.uiUrl)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#d5deed] cursor-pointer transition-colors"
              >
                <span>llama-swap UI</span>
                <ExternalLink className="w-3 h-3" />
              </button>
            </>
          )}

          <button
            type="button"
            onClick={handleManualRefresh}
            disabled={refreshing}
            title="Refresh telemetry & router status"
            className="p-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-[#9aa4b8] hover:text-[#f3f6fb] cursor-pointer transition-colors disabled:opacity-50"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${refreshing ? "animate-spin" : ""}`}
            />
          </button>
        </div>
      </div>

      {/* Row 2: Unified Hardware Telemetry Strip */}
      <div className="shrink-0 grid grid-cols-[repeat(auto-fit,minmax(215px,1fr))] gap-3">
        {/* CPU */}
        <div className="rounded-xl bg-[#131822] border border-[#1e2636] px-3.5 py-3 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2 text-[11px] text-[#8792a7]">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Cpu className="w-3.5 h-3.5 text-[#9aa4b8]" />
              <span>CPU Usage</span>
            </span>
            <span className={`font-mono font-medium ${pctTextTone(cpuPct)}`}>
              {system ? `${cpuPct}%` : "—"}
            </span>
          </div>
          <div className="flex items-end justify-between gap-2 mt-1.5">
            <div className="text-base font-semibold text-[#f3f6fb] font-mono leading-tight">
              {system ? `${cpuPct}%` : "—"}
              <span className="text-[11px] font-normal text-[#687389] ml-1.5">
                peak {cpuPeak}%
              </span>
            </div>
            <Sparkline values={cpuSeries} latestPct={cpuPct} />
          </div>
          <div className="mt-2 h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
            <div
              className={`h-full transition-all ${barTone(cpuPct)}`}
              style={{ width: `${cpuPct}%` }}
            />
          </div>
          <div className="flex items-center justify-between text-[11px] text-[#788399] mt-1.5 font-mono truncate">
            <span className="truncate">{system?.osName || "Windows"}</span>
            <span className="shrink-0">
              {system?.inferenceProcesses.length ?? 0} AI proc
            </span>
          </div>
        </div>

        {/* System RAM */}
        <div className="rounded-xl bg-[#131822] border border-[#1e2636] px-3.5 py-3 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2 text-[11px] text-[#8792a7]">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <MemoryStick className="w-3.5 h-3.5 text-[#9aa4b8]" />
              <span>System RAM</span>
            </span>
            <span className={`font-mono font-medium ${pctTextTone(ramPct)}`}>
              {system ? `${ramPct}%` : "—"}
            </span>
          </div>
          <div className="flex items-end justify-between gap-2 mt-1.5">
            <div className="text-base font-semibold text-[#f3f6fb] font-mono leading-tight truncate">
              {system ? `${formatBytes(ramFreeBytes)} free` : "—"}
            </div>
            <Sparkline values={ramSeries} latestPct={ramPct} />
          </div>
          <div className="mt-2 h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
            <div
              className={`h-full transition-all ${barTone(ramPct)}`}
              style={{ width: `${ramPct}%` }}
            />
          </div>
          <div className="flex items-center justify-between text-[11px] text-[#788399] mt-1.5 font-mono">
            <span>
              {system ? `${formatBytes(system.ramUsedBytes)} used` : "—"}
            </span>
            <span>
              {system ? `${formatBytes(system.ramTotalBytes)} total` : "—"}
            </span>
          </div>
        </div>

        {/* Storage */}
        <div className="rounded-xl bg-[#131822] border border-[#1e2636] px-3.5 py-3 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2 text-[11px] text-[#8792a7]">
            <span className="inline-flex items-center gap-1.5 font-medium truncate">
              <HardDrive className="w-3.5 h-3.5 text-[#9aa4b8] shrink-0" />
              <span className="truncate">
                Models Drive ({system?.storage.mountPoint ?? "C:\\"})
              </span>
            </span>
            <span
              className={`font-mono font-medium shrink-0 ${pctTextTone(storagePct)}`}
            >
              {system ? `${storagePct}%` : "—"}
            </span>
          </div>
          <div className="flex items-end justify-between gap-2 mt-1.5 h-[22px]">
            <div className="text-base font-semibold text-[#f3f6fb] font-mono leading-tight truncate">
              {system ? `${formatBytes(storageFreeBytes)} free` : "—"}
            </div>
          </div>
          <div className="mt-2 h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
            <div
              className={`h-full transition-all ${barTone(storagePct)}`}
              style={{ width: `${storagePct}%` }}
            />
          </div>
          <div className="flex items-center justify-between text-[11px] text-[#788399] mt-1.5 font-mono">
            <span>
              {system ? `${formatBytes(system.storage.usedBytes)} used` : "—"}
            </span>
            <span>
              {system ? `${formatBytes(system.storage.totalBytes)} total` : "—"}
            </span>
          </div>
        </div>

        {/* GPU Cards */}
        {gpusToShow.map((gpu, idx) => {
          const isLive = Boolean(
            gpu &&
              gpu.telemetryLive !== false &&
              gpu.vramUsedMb !== null &&
              gpu.vramUsedMb !== undefined &&
              gpu.vramTotalMb
          );
          const vramPct =
            isLive && gpu && gpu.vramUsedMb != null && gpu.vramTotalMb
              ? Math.min(100, Math.round((gpu.vramUsedMb / gpu.vramTotalMb) * 100))
              : 0;
          const vramFreeMb =
            isLive && gpu && gpu.vramUsedMb != null && gpu.vramTotalMb
              ? Math.max(0, gpu.vramTotalMb - gpu.vramUsedMb)
              : null;
          const gpuSeries = telemetryHistory.map(
            (s) => s.gpuVramPcts[idx] ?? vramPct
          );

          const driverMeta = [
            gpu?.driverVersion ? `Drv ${gpu.driverVersion}` : null,
            gpu?.cudaVersion ? `CUDA ${gpu.cudaVersion}` : null,
          ]
            .filter(Boolean)
            .join(" · ");

          return (
            <div
              key={idx}
              className="rounded-xl bg-[#131822] border border-[#1e2636] px-3.5 py-3 flex flex-col justify-between"
            >
              <div className="flex items-center justify-between gap-2 text-[11px] text-[#8792a7]">
                <span
                  className="inline-flex items-center gap-1.5 font-medium truncate"
                  title={
                    gpu
                      ? `${gpu.name}${driverMeta ? ` (${driverMeta})` : ""}`
                      : "GPU"
                  }
                >
                  <Activity className="w-3.5 h-3.5 text-[#9aa4b8] shrink-0" />
                  <span className="truncate">
                    {gpu
                      ? gpusToShow.length > 1
                        ? `GPU ${idx}: ${gpu.name}`
                        : gpu.name
                      : "GPU"}
                  </span>
                </span>
                <span
                  className={`font-mono font-medium shrink-0 ${
                    isLive ? pctTextTone(vramPct) : "text-[#687389]"
                  }`}
                >
                  {isLive ? `${vramPct}%` : gpu?.vendor ?? "—"}
                </span>
              </div>

              <div className="flex items-end justify-between gap-2 mt-1.5">
                <div className="text-base font-semibold text-[#f3f6fb] font-mono leading-tight truncate">
                  {vramFreeMb !== null
                    ? `${(vramFreeMb / 1024).toFixed(1)} GB free`
                    : gpu?.vramTotalMb
                      ? `${(gpu.vramTotalMb / 1024).toFixed(1)} GB VRAM`
                      : "—"}
                </div>
                {isLive && (
                  <Sparkline values={gpuSeries} latestPct={vramPct} />
                )}
              </div>

              <div className="mt-2 h-1.5 w-full bg-[#1e2636] rounded-full overflow-hidden">
                {isLive ? (
                  <div
                    className={`h-full transition-all ${barTone(vramPct)}`}
                    style={{ width: `${vramPct}%` }}
                  />
                ) : (
                  <div className="h-full w-full bg-[#242e40]/60" />
                )}
              </div>

              {isLive && gpu ? (
                <div
                  className="flex items-center justify-between gap-1.5 text-[11px] text-[#788399] mt-1.5 font-mono"
                  title={
                    [
                      gpu.vramUsedMb != null && gpu.vramTotalMb
                        ? `VRAM: ${(gpu.vramUsedMb / 1024).toFixed(1)} / ${(gpu.vramTotalMb / 1024).toFixed(1)} GB`
                        : null,
                      gpu.memoryUtilizationPct != null
                        ? `Mem Bus: ${gpu.memoryUtilizationPct}%`
                        : null,
                      driverMeta || null,
                    ]
                      .filter(Boolean)
                      .join(" · ")
                  }
                >
                  <span className="truncate">
                    {gpu.vramUsedMb != null && gpu.vramTotalMb
                      ? `${(gpu.vramUsedMb / 1024).toFixed(1)}/${(gpu.vramTotalMb / 1024).toFixed(1)}G`
                      : ""}
                    {gpu.utilizationPct != null
                      ? ` · ${gpu.utilizationPct}%`
                      : ""}
                    {gpu.powerDrawW != null
                      ? ` · ${Math.round(gpu.powerDrawW)}${gpu.powerLimitW ? `/${Math.round(gpu.powerLimitW)}` : ""}W`
                      : ""}
                  </span>
                  <span className="shrink-0 flex items-center gap-1.5">
                    {gpu.cudaVersion && (
                      <span className="text-[10px] text-[#687389]">
                        CU{gpu.cudaVersion}
                      </span>
                    )}
                    {gpu.temperatureC != null && (
                      <span className={tempTone(gpu.temperatureC)}>
                        {gpu.temperatureC}°C
                      </span>
                    )}
                  </span>
                </div>
              ) : (
                <div className="text-[11px] text-[#687389] mt-1.5 truncate">
                  {gpu
                    ? "Static WMI info (live metrics require NVIDIA)"
                    : "No discrete GPU detected"}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Row 3: Active Models + Detected Local AI Processes */}
      <div className="shrink-0 grid grid-cols-1 lg:grid-cols-2 gap-3.5">
        {/* Active Models */}
        <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-3.5 flex flex-col max-h-[195px]">
          <div className="flex items-center justify-between gap-2 mb-2.5 shrink-0">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#9aa4b8]">
              Active Models ({runningModels.length})
            </h2>
            {isRunning && routableModels.length > 0 && runningModels.length > 0 && (
              <button
                type="button"
                onClick={onGoToModels}
                className="text-[11px] text-[#788399] hover:text-[#e6ecf5] cursor-pointer transition-colors"
              >
                Manage in Models
              </button>
            )}
          </div>

          {runningModels.length === 0 ? (
            <div className="flex-1 flex flex-col justify-center gap-2.5 py-1">
              <p className="text-xs text-[#788399]">
                {missingBinary
                  ? "llama-swap is not installed yet."
                  : !isRunning
                    ? "Start the router to load and serve models on demand."
                    : routableModels.length > 0
                      ? "No models currently loaded. Load one directly or send a request."
                      : "No routable models configured yet."}
              </p>
              <div className="flex items-center gap-2">
                {missingBinary ? (
                  <button
                    type="button"
                    onClick={onGoToBackends}
                    className="px-2.5 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer transition-colors"
                  >
                    Go to Backends
                  </button>
                ) : !isRunning ? (
                  <button
                    type="button"
                    onClick={onToggleRouter}
                    disabled={routerBusy}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer transition-colors disabled:opacity-45"
                  >
                    <Play className="w-3 h-3 fill-current" />
                    <span>{routerBusy ? "Starting..." : "Start Router"}</span>
                  </button>
                ) : routableModels.length > 0 ? (
                  <>
                    <div className="flex-1 min-w-0">
                      <Select
                        value={quickLoadId}
                        onChange={setQuickLoadId}
                        placeholder="Select model to load..."
                        options={routableModels.map((m) => ({
                          value: m.id,
                          label: m.name,
                          hint: m.quantization ?? m.backendId,
                        }))}
                      />
                    </div>
                    <button
                      type="button"
                      onClick={quickLoadBusy ? () => api.cancelModelLoad(quickLoadId) : handleQuickLoad}
                      disabled={!quickLoadId}
                      className="px-3 py-2 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#2a364d] text-xs font-medium text-[#e6ecf5] cursor-pointer transition-colors disabled:opacity-45 shrink-0"
                    >
                      {quickLoadBusy ? "Stop waiting" : "Load"}
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={onGoToModels}
                    className="px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#2a364d] text-xs font-medium text-[#e6ecf5] cursor-pointer transition-colors"
                  >
                    Go to Models
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="space-y-1.5 overflow-y-auto pr-1 flex-1 min-h-0">
              {runningModels.map((modelId) => {
                const meta = localModelById.get(modelId);
                const stateStr = runningStateById.get(modelId) ?? "ready";
                const isTransitioning =
                  stateStr !== "ready" && stateStr !== "running";
                const isUnloading = unloadingIds.has(modelId) || unloadingAll;
                const effectiveTtl = meta?.ttlSecs ?? defaultTtlSecs;
                const canChat =
                  !meta || meta.task === "chat" || meta.task === "vision";

                const subline = [
                  meta?.quantization,
                  meta?.sizeBytes ? formatBytes(meta.sizeBytes) : null,
                  meta?.backendId,
                  meta?.ctxSize ? `ctx ${meta.ctxSize}` : null,
                  formatTtl(effectiveTtl),
                ]
                  .filter(Boolean)
                  .join(" · ");

                return (
                  <div
                    key={modelId}
                    className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-[#171d29] border border-[#232c3d]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <span
                          className={`w-2 h-2 rounded-full shrink-0 ${
                            isTransitioning
                              ? "bg-amber-400 animate-pulse"
                              : "bg-emerald-400"
                          }`}
                          title={`State: ${stateStr}`}
                        />
                        <span
                          className="text-xs font-mono text-[#f3f6fb] truncate"
                          title={modelId}
                        >
                          {modelId}
                        </span>
                        {isTransitioning && (
                          <span className="px-1.5 py-0.2 rounded bg-amber-500/12 border border-amber-500/25 text-[10px] text-amber-300 capitalize shrink-0">
                            {stateStr}
                          </span>
                        )}
                        {meta?.concurrency === "coexist" && (
                          <span className="px-1.5 py-0.2 rounded bg-sky-500/12 border border-sky-500/25 text-[10px] text-sky-300 shrink-0">
                            Pinned
                          </span>
                        )}
                        {meta?.concurrency === "exclusive" && (
                          <span className="px-1.5 py-0.2 rounded bg-amber-500/12 border border-amber-500/25 text-[10px] text-amber-300 shrink-0">
                            Exclusive
                          </span>
                        )}
                        {meta && meta.concurrency === "auto" && (
                          <span className="px-1.5 py-0.2 rounded bg-[#1f2738] border border-[#2b354b] text-[10px] text-[#8f9ab0] capitalize shrink-0">
                            {meta.task}
                          </span>
                        )}
                      </div>
                      {subline && (
                        <div className="text-[11px] font-mono text-[#788399] truncate mt-0.5 pl-4">
                          {subline}
                        </div>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      {canChat && (
                        <button
                          type="button"
                          onClick={() => onChatWithModel(modelId)}
                          title={`Open ${modelId} in Chat`}
                          className="p-1.5 rounded-md bg-[#1f2738] hover:bg-[#2a354d] text-[#9aa4b8] hover:text-[#f3f6fb] cursor-pointer transition-colors"
                        >
                          <MessageSquare className="w-3.5 h-3.5" />
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => handleUnloadOne(modelId)}
                        disabled={isUnloading}
                        className="px-2.5 py-1 rounded-md bg-rose-500/15 hover:bg-rose-500/25 text-[11px] text-rose-300 cursor-pointer transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
                      >
                        {isUnloading ? "Unloading..." : "Unload"}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Detected Local AI Processes */}
        <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-3.5 flex flex-col max-h-[195px]">
          <div className="flex items-center justify-between gap-2 mb-2.5 shrink-0">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#9aa4b8]">
              Local AI Processes ({system?.inferenceProcesses.length ?? 0})
            </h2>
            <span className="text-[10px] font-mono text-[#687389]">
              VRAM · RAM · CPU
            </span>
          </div>

          {(system?.inferenceProcesses.length ?? 0) === 0 ? (
            <div className="flex-1 flex items-center text-xs text-[#6c778c]">
              No local inference processes detected on this machine.
            </div>
          ) : (
            <div className="space-y-1.5 overflow-y-auto pr-1 flex-1 min-h-0">
              {system!.inferenceProcesses.map((p) => {
                const isExpanded = expandedPids.has(p.pid);
                const tags = summarizeProcessCmd(p.cmd);
                const cpu = Math.round(p.cpuUsagePct ?? 0);
                const isRouter =
                  p.role === "router" ||
                  p.name.toLowerCase().includes("llama-swap");

                return (
                  <div
                    key={p.pid}
                    className="rounded-lg bg-[#171d29] border border-[#232c3d] px-3 py-2 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => p.cmd && toggleExpandPid(p.pid)}
                        className="flex items-center gap-1.5 min-w-0 flex-1 text-left cursor-pointer"
                        title={
                          p.cmd ? "Click to toggle full command line" : undefined
                        }
                      >
                        {p.cmd ? (
                          isExpanded ? (
                            <ChevronDown className="w-3 h-3 text-[#687389] shrink-0" />
                          ) : (
                            <ChevronRight className="w-3 h-3 text-[#687389] shrink-0" />
                          )
                        ) : null}
                        <span className="font-mono text-[#e6ecf5] truncate">
                          {p.name}
                        </span>
                        <span className="text-[10px] font-mono text-[#6c778c] shrink-0">
                          #{p.pid}
                        </span>
                        <span
                          className={`text-[10px] px-1.5 py-0.2 rounded border shrink-0 ${
                            p.managedByTonic
                              ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
                              : "bg-sky-500/10 text-sky-300 border-sky-500/25"
                          }`}
                        >
                          {p.managedByTonic ? "Tonic" : "External"}
                          {isRouter ? " · Router" : ""}
                        </span>
                      </button>

                      <div className="flex items-center gap-2 shrink-0 font-mono text-[11px]">
                        {p.vramMb != null && p.vramMb > 0 && (
                          <span
                            className="text-emerald-300"
                            title="GPU VRAM allocated by this process"
                          >
                            {formatMb(p.vramMb)} VRAM
                          </span>
                        )}
                        <span
                          className="text-[#9aa4b8]"
                          title="System RAM working set"
                        >
                          {formatMb(p.memoryMb)} RAM
                        </span>
                        <span
                          className={
                            cpu >= 50 ? "text-amber-300" : "text-[#788399]"
                          }
                          title="Process CPU utilization"
                        >
                          {cpu}%
                        </span>
                        <button
                          type="button"
                          onClick={() => setKillTarget(p)}
                          className="p-1 rounded-md bg-[#1f2738] hover:bg-rose-500/20 text-[#8e98ad] hover:text-rose-300 transition-colors cursor-pointer"
                          title={`Terminate ${p.name} (PID ${p.pid})`}
                        >
                          <Skull className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>

                    {!isExpanded && tags.length > 0 && (
                      <div className="flex items-center flex-wrap gap-1 mt-1 pl-4">
                        {tags.slice(0, 5).map((tag, i) => (
                          <span
                            key={i}
                            className="px-1.5 py-0.2 rounded bg-[#111620] border border-[#222c3e] text-[10px] font-mono text-[#8792a7] max-w-[200px] truncate"
                            title={tag}
                          >
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}

                    {isExpanded && p.cmd && (
                      <div className="mt-1.5 pl-4 flex items-start gap-2">
                        <code className="flex-1 text-[10px] font-mono text-[#9aa4b8] bg-[#0d1118] border border-[#1f2839] rounded-md p-2 break-words leading-relaxed">
                          {p.cmd}
                        </code>
                        <button
                          type="button"
                          onClick={() => copyWithFeedback(`cmd-${p.pid}`, p.cmd)}
                          className="p-1.5 rounded-md bg-[#1f2738] hover:bg-[#2a354d] text-[#9aa4b8] hover:text-[#f3f6fb] cursor-pointer shrink-0"
                          title="Copy full command"
                        >
                          {copiedKey === `cmd-${p.pid}` ? (
                            <Check className="w-3 h-3 text-emerald-400" />
                          ) : (
                            <Copy className="w-3 h-3" />
                          )}
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Row 4: Operational Console (Fills Remaining Viewport) */}
      <div className="flex-1 min-h-[240px] rounded-xl bg-[#0f131b] border border-[#1e2636] flex flex-col overflow-hidden">
        {/* Console Header */}
        <div className="shrink-0 px-3.5 py-2.5 border-b border-[#1c2332] flex flex-wrap items-center justify-between gap-2.5">
          {/* Console Tabs */}
          <div className="inline-flex items-center gap-1 bg-[#141a24] border border-[#20293a] rounded-lg p-0.5">
            <button
              type="button"
              onClick={() => setConsoleTab("logs")}
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                consoleTab === "logs"
                  ? "bg-[#222b3c] text-[#f3f6fb]"
                  : "text-[#848fa4] hover:text-[#e6ecf5]"
              }`}
            >
              <Terminal className="w-3.5 h-3.5 text-[#f5b038]" />
              <span>Live Logs ({logs.length})</span>
              {logCounts.error > 0 && (
                <span className="px-1.5 py-0.2 rounded-full bg-rose-500/20 text-rose-300 text-[10px] font-mono">
                  {logCounts.error}
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => setConsoleTab("yaml")}
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                consoleTab === "yaml"
                  ? "bg-[#222b3c] text-[#f3f6fb]"
                  : "text-[#848fa4] hover:text-[#e6ecf5]"
              }`}
            >
              <FileCode2 className="w-3.5 h-3.5 text-[#f5b038]" />
              <span>Config YAML</span>
            </button>
            <button
              type="button"
              onClick={() => setConsoleTab("connect")}
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                consoleTab === "connect"
                  ? "bg-[#222b3c] text-[#f3f6fb]"
                  : "text-[#848fa4] hover:text-[#e6ecf5]"
              }`}
            >
              <Code2 className="w-3.5 h-3.5 text-[#f5b038]" />
              <span>Connect & Test</span>
            </button>
          </div>

          {/* Per-Tab Toolbar */}
          {consoleTab === "logs" && (
            <div className="flex flex-wrap items-center gap-1.5">
              <div className="inline-flex items-center bg-[#141a24] border border-[#222c3e] rounded-lg p-0.5 text-[11px]">
                {(["all", "info", "warn", "error"] as LogLevelFilter[]).map(
                  (lvl) => (
                    <button
                      key={lvl}
                      type="button"
                      onClick={() => setLevelFilter(lvl)}
                      className={`px-2 py-0.5 rounded capitalize cursor-pointer transition-colors ${
                        levelFilter === lvl
                          ? lvl === "error"
                            ? "bg-rose-500/20 text-rose-200"
                            : lvl === "warn"
                              ? "bg-amber-500/20 text-amber-200"
                              : "bg-[#222b3c] text-[#f3f6fb]"
                          : "text-[#7c879c] hover:text-[#e6ecf5]"
                      }`}
                    >
                      {lvl}
                      {lvl === "error" && logCounts.error > 0
                        ? ` (${logCounts.error})`
                        : lvl === "warn" && logCounts.warn > 0
                          ? ` (${logCounts.warn})`
                          : ""}
                    </button>
                  )
                )}
              </div>

              <div className="relative flex items-center">
                <input
                  value={logFilter}
                  onChange={(e) => setLogFilter(e.target.value)}
                  placeholder="Filter logs..."
                  className="w-40 pl-2.5 pr-6 py-1 rounded-lg bg-[#141a24] border border-[#222c3e] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623]/60"
                />
                {logFilter && (
                  <button
                    type="button"
                    onClick={() => setLogFilter("")}
                    className="absolute right-1.5 text-[#687389] hover:text-[#e6ecf5] cursor-pointer"
                    title="Clear filter"
                  >
                    <X className="w-3 h-3" />
                  </button>
                )}
              </div>

              {(trimmedQuery || levelFilter !== "all") && (
                <span className="text-[11px] font-mono text-[#788399]">
                  {filteredLogs.length}/{logs.length}
                </span>
              )}

              {logs.length >= MAX_LOG_BUFFER && (
                <span
                  className="text-[10px] font-mono text-[#687389] px-1.5"
                  title={`In-memory ring buffer keeps the latest ${MAX_LOG_BUFFER} lines`}
                >
                  last {MAX_LOG_BUFFER}
                </span>
              )}

              <button
                type="button"
                onClick={() => setWrapLogs((v) => !v)}
                className={`p-1.5 rounded-lg border text-xs cursor-pointer transition-colors ${
                  wrapLogs
                    ? "bg-[#1d273b] border-[#384c70] text-[#f3f6fb]"
                    : "bg-[#161c28] border-[#242e40] text-[#788399] hover:text-[#e6ecf5]"
                }`}
                title={wrapLogs ? "Line wrap enabled" : "Line wrap disabled"}
              >
                <WrapText className="w-3.5 h-3.5" />
              </button>

              <button
                type="button"
                onClick={() => {
                  if (followLogs) {
                    setFollowLogs(false);
                  } else {
                    jumpToBottom();
                  }
                }}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border text-xs cursor-pointer transition-colors ${
                  followLogs
                    ? "bg-[#261e12] border-[#f5a623]/30 text-[#f5b038]"
                    : "bg-[#161c28] border-[#242e40] text-[#9aa4b8] hover:text-[#e6ecf5]"
                }`}
                title={
                  followLogs
                    ? "Following live output (click to pause)"
                    : "Auto-scroll paused (click to resume)"
                }
              >
                {followLogs ? (
                  <>
                    <Pause className="w-3 h-3" />
                    <span>Follow</span>
                  </>
                ) : (
                  <>
                    <ArrowDown className="w-3 h-3" />
                    <span>Paused</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => {
                  const text = filteredLogs
                    .map((l) => `${l.timestamp} [${l.level}] ${l.message}`)
                    .join("\n");
                  copyWithFeedback("logs", text);
                }}
                disabled={filteredLogs.length === 0}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#161c28] hover:bg-[#1f2839] border border-[#242e40] text-xs text-[#9aa4b8] cursor-pointer disabled:opacity-40"
              >
                {copiedKey === "logs" ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3" />
                )}
                <span>{copiedKey === "logs" ? "Copied" : "Copy"}</span>
              </button>

              <button
                type="button"
                onClick={onClearLogs}
                disabled={logs.length === 0}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#161c28] hover:bg-[#1f2839] border border-[#242e40] text-xs text-[#9aa4b8] cursor-pointer disabled:opacity-40"
              >
                <Trash2 className="w-3 h-3" />
                <span>Clear</span>
              </button>
            </div>
          )}

          {consoleTab === "yaml" && (
            <div className="flex items-center gap-2">
              {routerStatus?.configPath && (
                <span
                  className="hidden md:inline text-[11px] font-mono text-[#6c778c] truncate max-w-xs"
                  title={routerStatus.configPath}
                >
                  {routerStatus.configPath}
                </span>
              )}
              <button
                type="button"
                onClick={loadFullYaml}
                disabled={yamlLoading}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#161c28] hover:bg-[#1f2839] border border-[#242e40] text-xs text-[#9aa4b8] cursor-pointer"
              >
                <RefreshCw
                  className={`w-3 h-3 ${yamlLoading ? "animate-spin" : ""}`}
                />
                <span>Refresh</span>
              </button>
              <button
                type="button"
                onClick={() => copyWithFeedback("yaml", yamlConfig)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#161c28] hover:bg-[#1f2839] border border-[#242e40] text-xs text-[#9aa4b8] cursor-pointer"
              >
                {copiedKey === "yaml" ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3" />
                )}
                <span>{copiedKey === "yaml" ? "Copied" : "Copy YAML"}</span>
              </button>
              {routerStatus?.configPath && (
                <button
                  type="button"
                  onClick={() => onOpenFolder(routerStatus.configPath)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#161c28] hover:bg-[#1f2839] border border-[#242e40] text-xs text-[#9aa4b8] cursor-pointer"
                >
                  <FolderOpen className="w-3 h-3" />
                  <span>Open Folder</span>
                </button>
              )}
            </div>
          )}

          {consoleTab === "connect" && (
            <div className="flex items-center gap-2 text-[11px] font-mono text-[#8792a7]">
              <span className="hidden sm:inline">OpenAI:</span>
              <button
                type="button"
                onClick={() => copyWithFeedback("openai-url", endpointUrl)}
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-[#141a24] hover:bg-[#1b2332] border border-[#222c3e] text-[#f5b038] cursor-pointer transition-colors"
                title="Copy OpenAI-compatible base URL"
              >
                <span>{endpointUrl}</span>
                {copiedKey === "openai-url" ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3 text-[#687389]" />
                )}
              </button>
              <span className="hidden md:inline">Anthropic:</span>
              <button
                type="button"
                onClick={() =>
                  copyWithFeedback("anthropic-url", anthropicBaseUrl)
                }
                className="hidden md:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-[#141a24] hover:bg-[#1b2332] border border-[#222c3e] text-[#c8d2e3] cursor-pointer transition-colors"
                title="Copy Anthropic-compatible base URL (no /v1 suffix)"
              >
                <span>{anthropicBaseUrl}</span>
                {copiedKey === "anthropic-url" ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3 text-[#687389]" />
                )}
              </button>
            </div>
          )}
        </div>

        {/* Console Body */}
        {consoleTab === "logs" && (
          <div className="relative flex-1 min-h-0 flex flex-col">
            <div
              ref={logScrollRef}
              onScroll={handleLogScroll}
              className="flex-1 min-h-0 overflow-auto p-3.5 font-mono text-[11px] space-y-0.5"
            >
              {filteredLogs.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-center gap-2.5 py-6 text-[#657086]">
                  {logs.length === 0 ? (
                    isExternalRunning ? (
                      <>
                        <p className="text-xs text-[#9aa4b8]">
                          Connected to an external llama-swap router — waiting
                          for new log events.
                        </p>
                        <p className="text-[11px] text-[#687389] max-w-md">
                          Startup output from before Tonic opened may only be
                          visible inside llama-swap&apos;s own web UI.
                        </p>
                        {routerStatus?.uiUrl && (
                          <button
                            type="button"
                            onClick={() => openUrl(routerStatus.uiUrl)}
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#d5deed] cursor-pointer"
                          >
                            <span>Open llama-swap UI</span>
                            <ExternalLink className="w-3 h-3" />
                          </button>
                        )}
                      </>
                    ) : (
                      <p className="text-xs">
                        Start llama-swap to stream live router and inference
                        server logs.
                      </p>
                    )
                  ) : (
                    <p className="text-xs">
                      No log lines match the active filter.
                    </p>
                  )}
                </div>
              ) : (
                filteredLogs.map((l, idx) => (
                  <div key={idx} className="flex gap-2.5 leading-relaxed">
                    <span className="text-[#5d687e] shrink-0 select-none">
                      {l.timestamp}
                    </span>
                    <span
                      className={`${
                        wrapLogs
                          ? "whitespace-pre-wrap break-words"
                          : "whitespace-pre"
                      } ${
                        l.level === "error"
                          ? "text-rose-300"
                          : l.level === "warn"
                            ? "text-amber-300/90"
                            : "text-[#c8d2e3]"
                      }`}
                    >
                      {renderHighlightedText(l.message, trimmedQuery)}
                    </span>
                  </div>
                ))
              )}
            </div>

            {!followLogs && filteredLogs.length > 0 && (
              <button
                type="button"
                onClick={jumpToBottom}
                className="absolute bottom-3 right-4 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#18202e]/95 hover:bg-[#222c3f] border border-[#f5a623]/40 text-[#f5b038] text-[11px] font-medium shadow-xl backdrop-blur-xs cursor-pointer transition-colors"
              >
                <ArrowDown className="w-3 h-3" />
                <span>
                  Jump to latest{unreadCount > 0 ? ` (+${unreadCount})` : ""}
                </span>
              </button>
            )}
          </div>
        )}

        {consoleTab === "yaml" && (
          <div className="flex-1 min-h-0 flex flex-col">
            {isExternalRunning && (
              <div className="shrink-0 px-3.5 py-2 bg-sky-500/8 border-b border-sky-500/20 text-[11px] text-sky-300 flex items-center gap-2">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>
                  Showing Tonic&apos;s generated YAML on disk. If the external
                  router was launched with a different{" "}
                  <code className="font-mono">--config</code> path, its live
                  routing may differ.
                </span>
              </div>
            )}
            <pre className="flex-1 min-h-0 p-4 overflow-auto text-[11.5px] font-mono leading-relaxed hljs m-0">
              <code dangerouslySetInnerHTML={{ __html: highlightedYaml }} />
            </pre>
          </div>
        )}

        {consoleTab === "connect" && (
          <div className="flex-1 min-h-0 overflow-y-auto p-4 grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* Quick Inference Smoke Test */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-[#c7d0e2]">
                  <Send className="w-3.5 h-3.5 text-[#f5b038]" />
                  <span>Quick Inference Test</span>
                </div>
                {!isRunning && (
                  <span className="text-[11px] text-[#788399]">
                    Router stopped
                  </span>
                )}
              </div>

              <div className="grid grid-cols-[1fr_auto] gap-2">
                <Select
                  value={testModelId}
                  onChange={setTestModelId}
                  placeholder={
                    testableModels.length === 0
                      ? "No chat/embed models available"
                      : "Select a chat or embed model..."
                  }
                  options={
                    testableModels.length > 0
                      ? testableModels.map((m) => ({
                          value: m.id,
                          label: m.name,
                          hint: runningModels.includes(m.id)
                            ? "Running"
                            : m.task === "embed"
                              ? "Embed"
                              : m.backendId,
                        }))
                      : runningModels.map((id) => ({
                          value: id,
                          label: id,
                          hint: "Running",
                        }))
                  }
                />
                <button
                  type="button"
                  onClick={handleRunSmokeTest}
                  disabled={testBusy || !testModelId || !isRunning}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
                >
                  <Send className="w-3 h-3" />
                  <span>{testBusy ? "Testing..." : "Send"}</span>
                </button>
              </div>

              <input
                value={testPrompt}
                onChange={(e) => setTestPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !testBusy &&
                    testModelId &&
                    isRunning
                  ) {
                    handleRunSmokeTest();
                  }
                }}
                placeholder={
                  isEmbedTest
                    ? "Enter text to generate an embedding vector..."
                    : "Enter a quick test prompt..."
                }
                className="w-full px-3 py-2 rounded-lg bg-[#141a24] border border-[#222c3e] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623]"
              />

              {testResult && (
                <div className="p-3 rounded-lg bg-[#131822] border border-emerald-500/25 space-y-1.5">
                  <div className="flex items-center flex-wrap justify-between gap-2 text-[11px] font-mono text-emerald-400">
                    <span>HTTP {testResult.statusCode} OK</span>
                    <span className="flex items-center gap-2 text-[#9aa4b8]">
                      <span>{testResult.latencyMs} ms total</span>
                      {testResult.promptMs != null && <span>{testResult.promptMs.toFixed(1)} ms prompt</span>}
                      {testResult.generationMs != null && <span>{testResult.generationMs.toFixed(1)} ms generation</span>}
                      {testResult.tokensPerSec != null && (
                        <span className="text-emerald-300">
                          {testResult.tokensPerSec.toFixed(1)} tok/s
                        </span>
                      )}
                      {(testResult.promptTokens != null ||
                        testResult.completionTokens != null) && (
                        <span>
                          {testResult.promptTokens ?? 0}→
                          {testResult.completionTokens ?? 0} tok
                        </span>
                      )}
                    </span>
                  </div>
                  <p className="text-xs text-[#d5deed] whitespace-pre-wrap break-words">
                    {testResult.reply}
                  </p>
                </div>
              )}
              {testError && (
                <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/25 text-xs text-rose-300 break-words">
                  {testError}
                </div>
              )}
            </div>

            {/* Client Snippets */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <div className="flex items-center gap-2">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#c7d0e2]">
                    <Code2 className="w-3.5 h-3.5 text-[#f5b038]" />
                    <span>Connect Client</span>
                  </div>
                  <div className="flex items-center gap-0.5 p-0.5 rounded-lg bg-[#111620] border border-[#1d2534]">
                    {(
                      [
                        { id: "chat", label: "Chat" },
                        { id: "tts", label: "Speech" },
                        { id: "stt", label: "Transcribe" },
                      ] as { id: SnippetEndpoint; label: string }[]
                    ).map((ep) => (
                      <button
                        key={ep.id}
                        type="button"
                        onClick={() => setSnippetEndpoint(ep.id)}
                        className={`px-2 py-0.5 rounded-md text-[10px] font-medium cursor-pointer transition-colors ${
                          snippetEndpoint === ep.id
                            ? "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30"
                            : "text-[#7c879c] hover:text-[#e6ecf5] border border-transparent"
                        }`}
                      >
                        {ep.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="flex items-center gap-1">
                  {(
                    [
                      { id: "powershell", label: "PowerShell" },
                      { id: "curl", label: "curl" },
                      { id: "python", label: "Python" },
                      { id: "apps", label: "Apps" },
                    ] as { id: SnippetTab; label: string }[]
                  ).map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setSnippetTab(t.id)}
                      className={`px-2 py-0.5 rounded-md text-[11px] font-medium cursor-pointer transition-colors ${
                        snippetTab === t.id
                          ? "bg-[#222b3c] text-[#f3f6fb]"
                          : "text-[#7c879c] hover:text-[#e6ecf5]"
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                  <button
                    type="button"
                    onClick={() => copyWithFeedback("snippet", snippetText)}
                    className="ml-1 inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-[11px] text-[#cfd8e8] cursor-pointer"
                  >
                    {copiedKey === "snippet" ? (
                      <Check className="w-3 h-3 text-emerald-400" />
                    ) : (
                      <Copy className="w-3 h-3" />
                    )}
                    <span>{copiedKey === "snippet" ? "Copied" : "Copy"}</span>
                  </button>
                </div>
              </div>
              <pre className="p-3 rounded-lg bg-[#131822] border border-[#1d2534] text-[11px] font-mono text-[#b8c2d4] overflow-x-auto leading-relaxed m-0">
                {snippetText}
              </pre>
            </div>
          </div>
        )}
      </div>

      {/* Kill Process Confirmation */}
      <ConfirmDialog
        open={Boolean(killTarget)}
        title="Terminate inference process?"
        description={
          killTarget ? (
            <>
              Forcefully terminate{" "}
              <span className="font-mono text-[#e6ecf5]">
                {killTarget.name} (PID {killTarget.pid})
              </span>
              ?{" "}
              {killTarget.role === "router" ||
              killTarget.name.toLowerCase().includes("llama-swap")
                ? "This is an active llama-swap router process — terminating it will disconnect all loaded models and clients immediately."
                : "Any active inference requests handled by this process will be interrupted immediately."}
            </>
          ) : null
        }
        confirmLabel="Terminate Process"
        destructive
        busy={killBusy}
        onConfirm={async () => {
          if (!killTarget) return;
          setKillBusy(true);
          try {
            await onKillProcess(killTarget.pid);
            setKillTarget(null);
          } finally {
            setKillBusy(false);
          }
        }}
        onCancel={() => setKillTarget(null)}
      />
    </div>
  );
};
