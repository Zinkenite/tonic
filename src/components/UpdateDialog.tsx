import React, { useEffect } from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  ArrowRight,
  ArrowUpCircle,
  CheckCircle2,
  Download,
  ExternalLink,
  Info,
  RefreshCw,
  RotateCw,
  ShieldCheck,
  X,
} from "lucide-react";
import { MarkdownContent } from "./chat/MarkdownContent";
import {
  formatBytes,
  formatEta,
  formatSpeed,
  type RouterStatus,
  type TrackedAppUpdate,
} from "../types";

interface UpdateDialogProps {
  open: boolean;
  update: TrackedAppUpdate | null;
  skippedVersion: string | null;
  routerStatus: RouterStatus | null;
  activeDownloadCount: number;
  onClose: () => void;
  onDownload: () => void;
  onCancelDownload: () => void;
  onInstall: () => void;
  onRetry: () => void;
  onSkipVersion: (version: string) => void;
}

function formatReleaseDate(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) return null;
  return parsed.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

function formatVersionLabel(v: string): string {
  const trimmed = v.trim();
  return trimmed.startsWith("v") || trimmed.startsWith("V")
    ? trimmed
    : `v${trimmed}`;
}

export const UpdateDialog: React.FC<UpdateDialogProps> = ({
  open,
  update,
  skippedVersion,
  routerStatus,
  activeDownloadCount,
  onClose,
  onDownload,
  onCancelDownload,
  onInstall,
  onRetry,
  onSkipVersion,
}) => {
  const isInstalling = update?.phase === "installing";

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !isInstalling) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, isInstalling, onClose]);

  if (!open || !update) return null;

  const { phase, info, error, downloadedBytes, totalBytes, speedBps, etaSecs } =
    update;
  const pct =
    totalBytes > 0
      ? Math.min(100, Math.round((downloadedBytes / totalBytes) * 100))
      : 0;
  const speed = formatSpeed(speedBps);
  const eta = formatEta(etaSecs);
  const releaseDate = formatReleaseDate(info?.publishedAt);
  const releaseUrl = info?.releaseUrl ?? update.releasesUrl;

  const isManagedRouterRunning = Boolean(
    routerStatus?.running && routerStatus.managedByTonic
  );
  const isExternalRouterRunning = Boolean(
    routerStatus?.running && !routerStatus.managedByTonic
  );
  const loadedModelCount = routerStatus?.runningModels.length ?? 0;

  const impactItems: string[] = [];
  if (isManagedRouterRunning) {
    impactItems.push(
      loadedModelCount > 0
        ? `stop the local llama-swap router (${loadedModelCount} ${
            loadedModelCount === 1 ? "model" : "models"
          } loaded)`
        : "stop the local llama-swap router"
    );
  }
  if (activeDownloadCount > 0) {
    impactItems.push(
      `cancel ${activeDownloadCount} active ${
        activeDownloadCount === 1 ? "download" : "downloads"
      }`
    );
  }

  const title = (() => {
    switch (phase) {
      case "downloading":
        return "Downloading Tonic Update";
      case "verifying":
        return "Verifying Update Signature";
      case "ready":
        return "Update Ready to Install";
      case "installing":
        return "Installing Update...";
      case "error":
        return "Update Failed";
      default:
        return "Tonic Update Available";
    }
  })();

  const iconStyle =
    phase === "ready"
      ? "bg-emerald-500/12 border-emerald-500/30 text-emerald-400"
      : phase === "error"
        ? "bg-rose-500/12 border-rose-500/30 text-rose-400"
        : "bg-[#261e12] border-[#f5a623]/30 text-[#f5b038]";

  const renderHeaderIcon = () => {
    if (phase === "ready") return <CheckCircle2 className="w-4 h-4" />;
    if (phase === "error") return <AlertTriangle className="w-4 h-4" />;
    if (phase === "verifying") return <ShieldCheck className="w-4 h-4" />;
    if (phase === "downloading" || phase === "installing") {
      return <RefreshCw className="w-4 h-4 animate-spin" />;
    }
    return <ArrowUpCircle className="w-4 h-4" />;
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-xs flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !isInstalling) {
          onClose();
        }
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className="w-full max-w-lg rounded-2xl bg-[#121721] border border-[#242e40] p-5 shadow-2xl space-y-4"
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-start gap-3 min-w-0">
            <div
              className={`w-9 h-9 rounded-xl flex items-center justify-center shrink-0 border ${iconStyle}`}
            >
              {renderHeaderIcon()}
            </div>
            <div className="min-w-0">
              <h3 className="text-sm font-semibold text-[#f3f6fb] tracking-tight">
                {title}
              </h3>
              <div className="flex items-center flex-wrap gap-1.5 mt-1 text-[11px] text-[#8e98ad]">
                <span className="font-mono text-[#9aa4b8]">
                  {formatVersionLabel(update.currentVersion)}
                </span>
                {info && (
                  <>
                    <ArrowRight className="w-3 h-3 text-[#657086]" />
                    <span
                      className={`px-1.5 py-0.5 rounded font-mono font-medium border ${
                        phase === "ready"
                          ? "bg-emerald-500/12 border-emerald-500/30 text-emerald-300"
                          : "bg-[#261e12] border-[#f5a623]/30 text-[#f5b038]"
                      }`}
                    >
                      {formatVersionLabel(info.version)}
                    </span>
                  </>
                )}
                {releaseDate && (
                  <span className="text-[#687389]">· {releaseDate}</span>
                )}
                <button
                  type="button"
                  onClick={() => openUrl(releaseUrl).catch(() => {})}
                  className="inline-flex items-center gap-1 text-[#8e98ad] hover:text-[#f5b038] transition-colors cursor-pointer ml-1"
                  title="Open release on GitHub"
                >
                  <span>GitHub</span>
                  <ExternalLink className="w-3 h-3" />
                </button>
              </div>
            </div>
          </div>

          <button
            type="button"
            disabled={isInstalling}
            onClick={onClose}
            className="text-[#808ba0] hover:text-[#f3f6fb] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            title={phase === "downloading" ? "Hide to background" : "Close"}
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Release Notes */}
        {info && (
          <div className="space-y-1.5">
            <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
              What&apos;s New
            </div>
            <div className="rounded-xl bg-[#0d1118] border border-[#1d2534] p-4 max-h-60 overflow-y-auto">
              {info.notes.trim() ? (
                <MarkdownContent content={info.notes} />
              ) : (
                <p className="text-xs text-[#808ba0]">
                  No release notes were included for{" "}
                  <span className="font-mono text-[#cfd8e8]">
                    {formatVersionLabel(info.version)}
                  </span>
                  . View the release page on GitHub for full details.
                </p>
              )}
            </div>
          </div>
        )}

        {/* Download / Verification Progress */}
        {(phase === "downloading" || phase === "verifying") && (
          <div className="p-3 rounded-xl bg-[#171d29] border border-[#232c3d] space-y-2">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="text-[#e6ecf5] font-medium">
                {phase === "verifying"
                  ? "Verifying release signature..."
                  : "Downloading installer..."}
              </span>
              <span className="font-mono text-[11px] text-[#f5b038]">
                {phase === "verifying"
                  ? "100%"
                  : totalBytes > 0
                    ? `${pct}%`
                    : formatBytes(downloadedBytes)}
              </span>
            </div>
            <div className="h-1.5 w-full bg-[#242d3e] rounded-full overflow-hidden">
              <div
                className={`h-full transition-all ${
                  phase === "verifying"
                    ? "bg-emerald-400 animate-pulse"
                    : "bg-[#f5a623]"
                }`}
                style={{
                  width: `${phase === "verifying" ? 100 : Math.max(pct, totalBytes === 0 ? 12 : 0)}%`,
                }}
              />
            </div>
            <div className="flex items-center justify-between gap-2 text-[11px] text-[#808ba0]">
              <span className="truncate">
                {phase === "verifying"
                  ? "Checking cryptographic signature before staging"
                  : speed
                    ? `${speed}${eta ? ` · ${eta}` : ""}`
                    : "Connecting to GitHub Releases..."}
              </span>
              <span className="font-mono shrink-0">
                {totalBytes > 0
                  ? `${formatBytes(downloadedBytes)} / ${formatBytes(totalBytes)}`
                  : formatBytes(downloadedBytes)}
              </span>
            </div>
          </div>
        )}

        {/* Ready status hint */}
        {phase === "ready" && (
          <div className="rounded-xl bg-emerald-500/8 border border-emerald-500/25 px-3.5 py-2.5 flex items-center gap-2.5 text-xs text-emerald-200">
            <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
            <span>
              Installer downloaded and verified. Click{" "}
              <strong className="text-emerald-100">Install &amp; Restart</strong>{" "}
              to update Tonic—all models, backends, and chats are preserved.
            </span>
          </div>
        )}

        {/* Pre-Install Impact Banner */}
        {(phase === "available" || phase === "ready") &&
          impactItems.length > 0 && (
            <div className="rounded-xl bg-[#17140e] border border-[#f5a623]/30 px-3.5 py-2.5 flex items-start gap-2.5 text-xs text-amber-200/90">
              <AlertTriangle className="w-4 h-4 text-[#f5b038] shrink-0 mt-0.5" />
              <span>
                Installing will {impactItems.join(" and ")} before restarting
                Tonic.
              </span>
            </div>
          )}

        {/* External Router Info Note */}
        {(phase === "available" || phase === "ready") &&
          !isManagedRouterRunning &&
          isExternalRouterRunning && (
            <div className="rounded-xl bg-sky-500/8 border border-sky-500/25 px-3.5 py-2 flex items-center gap-2 text-[11px] text-sky-200/90">
              <Info className="w-3.5 h-3.5 text-sky-400 shrink-0" />
              <span>
                Your externally started llama-swap router will stay running
                during the update.
              </span>
            </div>
          )}

        {/* Error Details */}
        {phase === "error" && error && (
          <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-3 text-xs text-rose-200 flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
            <div className="min-w-0 break-words leading-relaxed">{error}</div>
          </div>
        )}

        {/* Footer Actions */}
        <div className="flex items-center justify-between gap-2 pt-1">
          <div>
            {phase === "available" &&
              info &&
              skippedVersion !== info.version && (
                <button
                  type="button"
                  onClick={() => {
                    onSkipVersion(info.version);
                    onClose();
                  }}
                  className="text-xs text-[#7c879c] hover:text-[#e6ecf5] transition-colors cursor-pointer"
                >
                  Skip {formatVersionLabel(info.version)}
                </button>
              )}
            {phase === "error" && (
              <button
                type="button"
                onClick={() => openUrl(releaseUrl).catch(() => {})}
                className="inline-flex items-center gap-1.5 text-xs text-[#9aa4b8] hover:text-[#f5b038] transition-colors cursor-pointer"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                <span>Download Manually</span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {phase === "available" && (
              <>
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3.5 py-2 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
                >
                  Later
                </button>
                <button
                  type="button"
                  onClick={onDownload}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer shadow-[0_1px_12px_rgba(245,166,35,0.2)]"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download Update</span>
                </button>
              </>
            )}

            {phase === "downloading" && (
              <>
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3.5 py-2 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
                >
                  Hide
                </button>
                <button
                  type="button"
                  onClick={onCancelDownload}
                  className="px-3.5 py-2 rounded-lg bg-[#1a2230] hover:bg-rose-500/20 hover:text-rose-200 border border-[#2a3448] hover:border-rose-500/35 text-xs text-[#cfd8e8] transition-colors cursor-pointer"
                >
                  Cancel
                </button>
              </>
            )}

            {phase === "verifying" && (
              <button
                type="button"
                onClick={onClose}
                className="px-3.5 py-2 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
              >
                Hide
              </button>
            )}

            {phase === "ready" && (
              <>
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3.5 py-2 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
                >
                  Later
                </button>
                <button
                  type="button"
                  onClick={onInstall}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer shadow-[0_1px_12px_rgba(245,166,35,0.2)]"
                >
                  <RotateCw className="w-3.5 h-3.5" />
                  <span>Install &amp; Restart</span>
                </button>
              </>
            )}

            {phase === "installing" && (
              <button
                type="button"
                disabled
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] text-[#0b0e14] text-xs font-semibold opacity-70 cursor-not-allowed"
              >
                <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                <span>Restarting...</span>
              </button>
            )}

            {phase === "error" && (
              <>
                <button
                  type="button"
                  onClick={onClose}
                  className="px-3.5 py-2 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-xs text-[#cfd8e8] transition-colors cursor-pointer"
                >
                  Close
                </button>
                <button
                  type="button"
                  onClick={onRetry}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Retry</span>
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
