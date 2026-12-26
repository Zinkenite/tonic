import React from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  Download,
  ExternalLink,
  Globe,
  Heart,
  Lock,
  RefreshCw,
  Settings,
} from "lucide-react";
import { LLM_FLAG_BACKENDS } from "../../lib/advisor/memory";
import { type Options } from "../../lib/advisor/browser";
import { describeModelArchitecture } from "../../lib/modelAdvisor";
import { BrowserAdvisor } from "../BrowserAdvisor";
import { HfFileCard } from "./HfFileCard";
import { getFitAssessment } from "./modelUtils";
import {
  formatBytes,
  formatCount,
  type HfModelDetail,
  type LocalModel,
  type SystemSnapshot,
  type TrackedDownload,
} from "../../types";

interface DiscoverModelDetailProps {
  repoId: string;
  detail: HfModelDetail | null;
  loading: boolean;
  error: string | null;
  system: SystemSnapshot | null;
  browserOptions: Options;
  onChangeBrowserOptions: (o: Options) => void;
  downloads: Record<string, TrackedDownload>;
  localByFilename: Map<string, LocalModel>;
  onRetry: () => void;
  onSelectRepo: (repoId: string) => void;
  onOpenInstalled: (model: LocalModel) => void;
  onDownloadHfFile: (
    repoId: string,
    filename: string,
    expectedSize: number,
    propagate?: boolean,
  ) => Promise<void>;
  onCancelDownload: (id: string) => void;
  onGoToSettings?: () => void;
}

export const DiscoverModelDetail: React.FC<DiscoverModelDetailProps> = ({
  repoId,
  detail,
  loading,
  error,
  system,
  browserOptions,
  onChangeBrowserOptions,
  downloads,
  localByFilename,
  onRetry,
  onSelectRepo,
  onOpenInstalled,
  onDownloadHfFile,
  onCancelDownload,
  onGoToSettings,
}) => {
  if (loading) {
    return (
      <div className="max-w-3xl flex items-center gap-2.5 text-xs text-[#8b95aa] py-12">
        <RefreshCw className="w-4 h-4 animate-spin text-[#f5a623]" />
        <span>Loading repository {repoId}…</span>
      </div>
    );
  }

  if (error || !detail) {
    const isAuthOrRateError =
      Boolean(error) &&
      /(401|403|429|gated|token|rate limit)/i.test(error ?? "");
    return (
      <div className="max-w-2xl rounded-xl border border-rose-500/25 bg-rose-500/8 p-5 space-y-3">
        <div className="flex items-start gap-2.5">
          <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <div className="space-y-1 min-w-0">
            <h2 className="text-sm font-semibold text-[#f3f6fb] break-words">
              Could not load {repoId}
            </h2>
            <p className="text-xs text-rose-200/90 leading-relaxed">
              {error || "Hugging Face did not return repository metadata."}
            </p>
          </div>
        </div>
        <div className="flex items-center flex-wrap gap-2 pt-1">
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Retry</span>
          </button>
          {isAuthOrRateError && onGoToSettings && (
            <button
              type="button"
              onClick={onGoToSettings}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
            >
              <Settings className="w-3.5 h-3.5" />
              <span>Open Settings (HF Token)</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => openUrl(`https://huggingface.co/${repoId}`)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            <span>Open on Hugging Face</span>
          </button>
        </div>
      </div>
    );
  }

  const accessBlocked = Boolean(detail.accessBlocked);
  const hfArch = accessBlocked ? null : describeModelArchitecture(detail.ggufMeta);
  const modelFiles = detail.files.filter(
    (f) => !f.fileRole || f.fileRole === "model",
  );
  const auxFiles = detail.files.filter(
    (f) => f.fileRole === "mmproj" || f.fileRole === "auxiliary",
  );
  const isLlmRepo = LLM_FLAG_BACKENDS.has(detail.inferredBackend);

  const renderStandardFile = (
    f: (typeof detail.files)[number],
    isAux: boolean,
  ) => {
    const dlKey = `model:${detail.id}/${f.rfilename}`;
    const dl = downloads[dlKey] ?? null;
    const leafName = f.rfilename.split("/").pop()?.toLowerCase();
    const strippedArchiveLeaf = leafName?.replace(
      /\.(tar\.bz2|tbz2|tar\.gz|tgz)$/,
      "",
    );
    const existingLocal = leafName
      ? (localByFilename.get(leafName) ??
        (strippedArchiveLeaf && strippedArchiveLeaf !== leafName
          ? localByFilename.get(strippedArchiveLeaf)
          : undefined) ??
        null)
      : null;
    const fit =
      isAux || accessBlocked ? null : getFitAssessment(f.size, system);
    const auxLower = f.rfilename.toLowerCase();
    const auxRoleLabel =
      f.fileRole === "mmproj"
        ? f.size > 0
          ? `Vision Projector · +${formatBytes(f.size)} VRAM`
          : "Vision Projector"
        : auxLower.includes("imatrix")
          ? "Calibration Data (not runnable)"
          : auxLower.includes("mtp") ||
              auxLower.includes("dflash") ||
              auxLower.includes("draft") ||
              auxLower.includes("eagle") ||
              auxLower.includes("medusa")
            ? "Draft / MTP Head (not standalone)"
            : "LoRA / Adapter (not standalone)";

    return (
      <HfFileCard
        key={f.rfilename}
        title={f.rfilename}
        fullName={f.rfilename}
        sizeBytes={f.size}
        quantization={f.quantization}
        highlightBadge={
          !isAux && !accessBlocked && f.recommended ? "Popular quant" : null
        }
        secondaryBadge={isAux ? auxRoleLabel : null}
        fit={fit ? { ...fit, estimated: true } : null}
        downloadBlocked={accessBlocked}
        activeDownload={dl}
        installedModel={existingLocal}
        onOpenInstalled={onOpenInstalled}
        onDownload={() => onDownloadHfFile(detail.id, f.rfilename, f.size)}
        onCancel={onCancelDownload}
      />
    );
  };

  return (
    <div className="max-w-3xl space-y-6">
      {/* Header */}
      <div className="space-y-2.5">
        <div className="flex items-start justify-between gap-3">
          <h1 className="text-lg font-semibold text-[#f3f6fb] break-words leading-snug">
            {detail.id}
          </h1>
          <button
            type="button"
            onClick={() => openUrl(`https://huggingface.co/${detail.id}`)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#141a24] hover:bg-[#1c2536] border border-[#222c3e] text-xs text-[#cfd8e8] transition-colors cursor-pointer shrink-0"
          >
            <Globe className="w-3.5 h-3.5 text-[#f5b038]" />
            <span>Hugging Face</span>
            <ExternalLink className="w-3 h-3 text-[#7c879c]" />
          </button>
        </div>

        <div className="flex items-center flex-wrap gap-2 text-xs text-[#8b95aa]">
          <span className="px-2 py-0.5 rounded bg-[#171e2b] border border-[#232c3d] font-mono text-[#cfd8e8]">
            {detail.inferredBackend}
          </span>
          <span className="px-2 py-0.5 rounded bg-[#171e2b] border border-[#232c3d] capitalize">
            {detail.inferredTask === "vision" ? "chat" : detail.inferredTask}
          </span>
          {detail.inferredTask === "vision" && (
            <span className="px-2 py-0.5 rounded bg-sky-500/12 border border-sky-500/25 text-sky-300 text-[11px]">
              Vision
            </span>
          )}
          {detail.gated && (
            <span
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/12 border border-amber-500/25 text-amber-300 text-[11px]"
              title="Gated repository on Hugging Face — requires license acceptance and an HF token"
            >
              <Lock className="w-3 h-3" />
              <span>Gated</span>
            </span>
          )}
          <span className="inline-flex items-center gap-1 font-mono text-[11px]">
            <Download className="w-3.5 h-3.5 text-[#737e94]" />
            {formatCount(detail.downloads)}
          </span>
          <span className="inline-flex items-center gap-1 font-mono text-[11px]">
            <Heart className="w-3.5 h-3.5 text-[#737e94]" />
            {formatCount(detail.likes)}
          </span>
        </div>

        {/* Concise Architecture Spec Strip */}
        {hfArch &&
          (hfArch.kindLabel ||
            hfArch.activeLabel ||
            detail.ggufMeta?.contextLength ||
            hfArch.traits.length > 0) && (
            <div className="flex items-center flex-wrap gap-x-2 gap-y-1 text-[11px] text-[#8b95aa] font-mono">
              {[
                hfArch.kindLabel ? (
                  <span
                    key="kind"
                    className={
                      hfArch.isMoE ? "text-cyan-300" : "text-[#aeb8cb]"
                    }
                    title={
                      hfArch.architecture
                        ? `GGUF architecture: ${hfArch.architecture}`
                        : undefined
                    }
                  >
                    {hfArch.kindLabel}
                  </span>
                ) : null,
                hfArch.activeLabel ? (
                  <span key="active" className="text-[#cfd8e8]">
                    {hfArch.activeLabel}
                  </span>
                ) : null,
                detail.ggufMeta?.contextLength ? (
                  <span key="ctx">
                    {detail.ggufMeta.contextLength.toLocaleString()} max ctx
                  </span>
                ) : null,
                ...hfArch.traits.map((trait) => (
                  <span key={trait}>{trait}</span>
                )),
              ]
                .filter(Boolean)
                .map((node, idx) => (
                  <React.Fragment key={idx}>
                    {idx > 0 && <span className="text-[#4a556a]">·</span>}
                    {node}
                  </React.Fragment>
                ))}
            </div>
          )}
      </div>

      {/* Gated Access Notice */}
      {accessBlocked && (
        <div className="rounded-xl border border-amber-500/25 bg-amber-500/8 p-4 space-y-3">
          <div className="flex items-start gap-2.5">
            <Lock className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-1 min-w-0">
              <h2 className="text-xs font-semibold text-[#f3f6fb]">
                Gated repository — access required
              </h2>
              <p className="text-xs text-amber-100/80 leading-relaxed">
                Tonic cannot read this model&apos;s architecture, estimate
                hardware fit, or download its files until you accept the license
                on Hugging Face and configure an HF token in Settings.
              </p>
            </div>
          </div>
          <div className="flex items-center flex-wrap gap-2">
            <button
              type="button"
              onClick={() => openUrl(`https://huggingface.co/${detail.id}`)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              <span>Accept on Hugging Face</span>
            </button>
            {onGoToSettings && (
              <button
                type="button"
                onClick={onGoToSettings}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
              >
                <Settings className="w-3.5 h-3.5" />
                <span>Open Settings (HF Token)</span>
              </button>
            )}
            <button
              type="button"
              onClick={onRetry}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#161d29] hover:bg-[#1e2738] border border-[#29354d] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retry</span>
            </button>
          </div>
        </div>
      )}

      {/* Downloadable Files Section */}
      <div className="space-y-3">
        <div className="flex items-center justify-between gap-3 flex-wrap">
          <div>
            <h2 className="text-sm font-semibold text-[#e6ecf5]">
              Downloadable Files ({detail.files.length})
            </h2>
            <p className="text-xs text-[#6e798f] mt-0.5">
              Choose a file to download directly into your Tonic models folder.
            </p>
          </div>
          {system && system.gpus.some((g) => g.vramTotalMb) && (
            <span className="text-[11px] font-mono text-[#7c879c]">
              GPU{" "}
              {(
                Math.max(...system.gpus.map((g) => g.vramTotalMb ?? 0)) / 1024
              ).toFixed(1)}{" "}
              GB · RAM {formatBytes(system.ramTotalBytes)}
            </span>
          )}
        </div>

        {detail.files.length === 0 ? (
          <div className="rounded-xl border border-dashed border-[#232c3d] bg-[#111620] p-5 text-xs text-[#8b95aa] space-y-2.5">
            <div>
              No directly runnable <code className="font-mono">.gguf</code>,{" "}
              <code className="font-mono">.bin</code>,{" "}
              <code className="font-mono">.onnx</code>, or model archive files
              were found in this repository.
            </div>
            {detail.id.toLowerCase().includes("whisper") &&
            detail.inferredBackend !== "whisper.cpp" ? (
              <div className="text-[#9aa4b8]">
                This repo distributes{" "}
                <span className="font-mono text-[#cfd8e8]">
                  {detail.inferredBackend}
                </span>{" "}
                weights, which <code className="font-mono">whisper.cpp</code>{" "}
                cannot load directly.{" "}
                <button
                  type="button"
                  onClick={() => onSelectRepo("ggerganov/whisper.cpp")}
                  className="text-[#f5b038] hover:underline font-medium cursor-pointer"
                >
                  Open ggerganov/whisper.cpp →
                </button>
              </div>
            ) : [
                "safetensors",
                "transformers",
                "diffusers",
                "mlx",
                "ctranslate2",
                "onnx",
              ].includes(detail.inferredBackend) ? (
              <div className="text-[#9aa4b8]">
                This repo distributes{" "}
                <span className="font-mono text-[#cfd8e8]">
                  {detail.inferredBackend}
                </span>{" "}
                weights. Switch the format filter to{" "}
                <strong className="text-[#e6ecf5]">GGUF</strong>
                {detail.inferredTask === "audio"
                  ? " or Whisper GGML / ONNX"
                  : ""}{" "}
                to browse runnable conversions.
              </div>
            ) : null}
          </div>
        ) : (
          <div className="space-y-4">
            {isLlmRepo && !accessBlocked ? (
              <BrowserAdvisor
                key={detail.id}
                detail={detail}
                system={system}
                options={browserOptions}
                change={onChangeBrowserOptions}
                downloads={downloads}
                local={localByFilename}
                open={onOpenInstalled}
                download={onDownloadHfFile}
                cancel={onCancelDownload}
              />
            ) : (
              <div className="space-y-2">
                {modelFiles.map((f) => renderStandardFile(f, false))}
              </div>
            )}

            {auxFiles.length > 0 && (
              <div className="space-y-2.5 pt-3 border-t border-[#1c2332]">
                <div>
                  <h3 className="text-xs font-semibold text-[#aeb8cb]">
                    Vision Projectors &amp; Auxiliary Files ({auxFiles.length})
                  </h3>
                  <p className="text-[11px] text-[#6e798f] mt-0.5">
                    Not standalone models — only download a vision projector (
                    <code className="font-mono">mmproj</code>) if you need image
                    input.
                  </p>
                </div>
                <div className="space-y-2">
                  {auxFiles.map((f) => renderStandardFile(f, true))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
