import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Brain,
  Check,
  Cpu,
  RotateCcw,
  SlidersHorizontal,
  Wrench,
  X,
} from "lucide-react";
import type {
  HfArchitectureMode,
  HfSearchFilters,
  SystemSnapshot,
} from "../../types";

export interface DiscoverFilterState {
  architectureMode: HfArchitectureMode;
  minParamsB: number | null;
  maxParamsB: number | null;
  minContext: number | null;
  author: string;
  hideGated: boolean;
  hideInstalled: boolean;
  updatedWithinDays: number | null;
  requireThinking: boolean;
  requireTools: boolean;
}

export const DEFAULT_DISCOVER_FILTERS: DiscoverFilterState = {
  architectureMode: "any",
  minParamsB: null,
  maxParamsB: null,
  minContext: null,
  author: "",
  hideGated: false,
  hideInstalled: false,
  updatedWithinDays: null,
  requireThinking: false,
  requireTools: false,
};

export function toHfSearchFilters(
  state: DiscoverFilterState,
  format: string,
): HfSearchFilters | null {
  const isGgufScope = format === "gguf" || format === "all";
  const trimmedAuthor = format === "audiocpp" ? "" : state.author.trim();
  const payload: HfSearchFilters = {
    architectureMode: isGgufScope ? state.architectureMode : "any",
    minParamsB: isGgufScope ? state.minParamsB : null,
    maxParamsB: isGgufScope ? state.maxParamsB : null,
    minContext: isGgufScope ? state.minContext : null,
    author: trimmedAuthor || null,
    hideGated: state.hideGated,
    updatedWithinDays: state.updatedWithinDays,
    requireThinking: isGgufScope ? state.requireThinking : false,
    requireTools: isGgufScope ? state.requireTools : false,
  };
  const hasAny =
    payload.architectureMode !== "any" ||
    payload.minParamsB != null ||
    payload.maxParamsB != null ||
    payload.minContext != null ||
    payload.author != null ||
    payload.hideGated ||
    payload.updatedWithinDays != null ||
    payload.requireThinking ||
    payload.requireTools;
  return hasAny ? payload : null;
}

export function countActiveDiscoverFilters(
  state: DiscoverFilterState,
  format: string,
): number {
  const isGgufScope = format === "gguf" || format === "all";
  let count = 0;
  if (isGgufScope && state.architectureMode !== "any") count++;
  if (isGgufScope && (state.minParamsB != null || state.maxParamsB != null)) {
    count++;
  }
  if (isGgufScope && state.minContext != null) count++;
  if (isGgufScope && state.requireThinking) count++;
  if (isGgufScope && state.requireTools) count++;
  if (format !== "audiocpp" && state.author.trim() !== "") count++;
  if (state.hideGated) count++;
  if (state.hideInstalled) count++;
  if (state.updatedWithinDays != null) count++;
  return count;
}

export function formatContextShort(ctx: number): string {
  if (ctx >= 1_048_576) {
    const m = ctx / 1_048_576;
    return `${Number.isInteger(m) ? m : m.toFixed(1)}M`;
  }
  if (ctx >= 1024) {
    return `${Math.round(ctx / 1024)}K`;
  }
  return String(ctx);
}

export function getActiveFilterChips(
  state: DiscoverFilterState,
  format: string,
): { key: string; label: string; clear: (prev: DiscoverFilterState) => DiscoverFilterState }[] {
  const isGgufScope = format === "gguf" || format === "all";
  const chips: {
    key: string;
    label: string;
    clear: (prev: DiscoverFilterState) => DiscoverFilterState;
  }[] = [];

  if (isGgufScope && state.architectureMode === "moe") {
    chips.push({
      key: "arch",
      label: "MoE only",
      clear: (p) => ({ ...p, architectureMode: "any" }),
    });
  } else if (isGgufScope && state.architectureMode === "dense") {
    chips.push({
      key: "arch",
      label: "Dense only",
      clear: (p) => ({ ...p, architectureMode: "any" }),
    });
  }

  if (isGgufScope && (state.minParamsB != null || state.maxParamsB != null)) {
    const label =
      state.minParamsB != null && state.maxParamsB != null
        ? `${state.minParamsB}–${state.maxParamsB}B`
        : state.maxParamsB != null
          ? `≤ ${state.maxParamsB}B`
          : `${state.minParamsB}B+`;
    chips.push({
      key: "params",
      label,
      clear: (p) => ({ ...p, minParamsB: null, maxParamsB: null }),
    });
  }

  if (isGgufScope && state.minContext != null) {
    chips.push({
      key: "ctx",
      label: `${formatContextShort(state.minContext)}+ ctx`,
      clear: (p) => ({ ...p, minContext: null }),
    });
  }

  if (isGgufScope && state.requireThinking) {
    chips.push({
      key: "thinking",
      label: "Thinking",
      clear: (p) => ({ ...p, requireThinking: false }),
    });
  }

  if (isGgufScope && state.requireTools) {
    chips.push({
      key: "tools",
      label: "Tools",
      clear: (p) => ({ ...p, requireTools: false }),
    });
  }

  if (format !== "audiocpp" && state.author.trim() !== "") {
    chips.push({
      key: "author",
      label: `@${state.author.trim()}`,
      clear: (p) => ({ ...p, author: "" }),
    });
  }

  if (state.updatedWithinDays != null) {
    chips.push({
      key: "updated",
      label: `≤ ${state.updatedWithinDays}d`,
      clear: (p) => ({ ...p, updatedWithinDays: null }),
    });
  }

  if (state.hideGated) {
    chips.push({
      key: "gated",
      label: "No gated",
      clear: (p) => ({ ...p, hideGated: false }),
    });
  }

  if (state.hideInstalled) {
    chips.push({
      key: "installed",
      label: "Not local",
      clear: (p) => ({ ...p, hideInstalled: false }),
    });
  }

  return chips;
}

const PARAM_PRESETS: {
  id: string;
  label: string;
  min: number | null;
  max: number | null;
}[] = [
  { id: "any", label: "Any", min: null, max: null },
  { id: "le4", label: "≤ 4B", min: null, max: 4 },
  { id: "4-10", label: "4–10B", min: 4, max: 10 },
  { id: "10-35", label: "10–35B", min: 10, max: 35 },
  { id: "35-80", label: "35–80B", min: 35, max: 80 },
  { id: "80+", label: "80B+", min: 80, max: null },
];

const CONTEXT_PRESETS: { label: string; value: number | null }[] = [
  { label: "Any", value: null },
  { label: "32K+", value: 32_768 },
  { label: "128K+", value: 131_072 },
  { label: "256K+", value: 262_144 },
];

const QUANTIZER_PRESETS = [
  "unsloth",
  "bartowski",
  "ggml-org",
  "lmstudio-community",
  "mradermacher",
];

const UPDATED_PRESETS: { label: string; days: number | null }[] = [
  { label: "Any time", days: null },
  { label: "30 days", days: 30 },
  { label: "90 days", days: 90 },
];

interface DiscoverFilterPopoverProps {
  format: string;
  value: DiscoverFilterState;
  onChange: (next: DiscoverFilterState) => void;
  system: SystemSnapshot | null;
}

export const DiscoverFilterPopover: React.FC<DiscoverFilterPopoverProps> = ({
  format,
  value,
  onChange,
  system,
}) => {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);

  const isGgufScope = format === "gguf" || format === "all";
  const activeCount = useMemo(
    () => countActiveDiscoverFilters(value, format),
    [value, format],
  );

  // Opt-in hardware ceiling estimate for Q4_K_M (~0.62 GB/B + ~22% KV/runtime headroom)
  const hardwareFitCeiling = useMemo(() => {
    if (!system) return null;
    const maxVramMb = system.gpus.reduce(
      (best, g) => Math.max(best, g.vramTotalMb ?? 0),
      0,
    );
    if (maxVramMb >= 4096) {
      const vramGb = maxVramMb / 1024;
      const maxB = Math.max(2, Math.floor((vramGb * 0.78) / 0.62));
      return { maxB, label: `Fits GPU (≤${maxB}B)` };
    }
    const ramGb = system.ramTotalBytes / 1024 ** 3;
    if (ramGb >= 8) {
      const maxB = Math.max(2, Math.floor((ramGb * 0.6) / 0.62));
      return { maxB, label: `Fits RAM (≤${maxB}B)` };
    }
    return null;
  }, [system]);

  useEffect(() => {
    if (!open) return;
    const handleMouseDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", handleMouseDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleMouseDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  const pillClass = (active: boolean) =>
    `px-2 py-1 rounded-lg text-[11px] font-medium transition-colors cursor-pointer border ${
      active
        ? "bg-[#1d273b] text-[#f3f6fb] border-[#384c70]"
        : "bg-[#141a24] text-[#8b95aa] border-[#1f2839] hover:text-[#e6ecf5] hover:border-[#2c384e]"
    }`;

  return (
    <div ref={rootRef} className="relative shrink-0">
      <button
        ref={triggerRef}
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label="More Hub filters"
        title="More filters"
        className={`relative inline-flex items-center justify-center gap-1 h-[30px] px-2 rounded-lg border text-xs font-medium transition-colors cursor-pointer ${
          activeCount > 0
            ? "bg-[#261e12] text-[#f5b038] border-[#f5a623]/30 hover:bg-[#2f2414]"
            : open
              ? "bg-[#1a2232] text-[#f3f6fb] border-[#384c70]"
              : "bg-[#131822] text-[#9aa4b8] border-[#222c3e] hover:text-[#e6ecf5] hover:border-[#2c384e]"
        }`}
      >
        <SlidersHorizontal className="w-3.5 h-3.5" />
        {activeCount > 0 && (
          <span className="font-mono text-[10px] leading-none">
            {activeCount}
          </span>
        )}
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Discover filters"
          className="absolute right-0 mt-1.5 w-[312px] max-h-[min(520px,calc(100vh-220px))] overflow-y-auto bg-[#121721] border border-[#242e40] rounded-xl shadow-2xl p-3 z-50 space-y-3.5"
        >
          {/* Header */}
          <div className="flex items-center justify-between pb-2 border-b border-[#1c2332]">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-[#f3f6fb]">
                Discover Filters
              </span>
              {activeCount > 0 && (
                <span className="px-1.5 py-0.5 rounded-full bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30 text-[10px] font-mono leading-none">
                  {activeCount} active
                </span>
              )}
            </div>
            <div className="flex items-center gap-1.5">
              {activeCount > 0 && (
                <button
                  type="button"
                  onClick={() => onChange(DEFAULT_DISCOVER_FILTERS)}
                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[11px] text-[#f5b038] hover:bg-[#261e12] transition-colors cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Reset</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => setOpen(false)}
                aria-label="Close filters"
                className="p-0.5 rounded-md text-[#687389] hover:text-[#e6ecf5] hover:bg-[#1a2230] cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Architecture (GGUF / All) */}
          {isGgufScope && (
            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                Architecture
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    { id: "any", label: "Any" },
                    { id: "moe", label: "MoE only" },
                    { id: "dense", label: "Dense only" },
                  ] as { id: HfArchitectureMode; label: string }[]
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() =>
                      onChange({ ...value, architectureMode: opt.id })
                    }
                    className={pillClass(value.architectureMode === opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Parameter Size (GGUF / All) */}
          {isGgufScope && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                  Parameter Size
                </span>
                {hardwareFitCeiling && (
                  <button
                    type="button"
                    onClick={() =>
                      onChange({
                        ...value,
                        minParamsB: null,
                        maxParamsB:
                          value.minParamsB === null &&
                          value.maxParamsB === hardwareFitCeiling.maxB
                            ? null
                            : hardwareFitCeiling.maxB,
                      })
                    }
                    title="Approximate Q4_K_M ceiling for your detected GPU/RAM"
                    className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[10px] font-medium border transition-colors cursor-pointer ${
                      value.minParamsB === null &&
                      value.maxParamsB === hardwareFitCeiling.maxB
                        ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                        : "bg-[#141a24] text-[#8b95aa] border-[#1f2839] hover:text-emerald-300 hover:border-emerald-500/30"
                    }`}
                  >
                    <Cpu className="w-2.5 h-2.5" />
                    <span>{hardwareFitCeiling.label}</span>
                  </button>
                )}
              </div>
              <div className="grid grid-cols-3 gap-1">
                {PARAM_PRESETS.map((preset) => {
                  const active =
                    value.minParamsB === preset.min &&
                    value.maxParamsB === preset.max;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() =>
                        onChange({
                          ...value,
                          minParamsB: preset.min,
                          maxParamsB: preset.max,
                        })
                      }
                      className={pillClass(active)}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Minimum Context Length (GGUF / All) */}
          {isGgufScope && (
            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                Min Context Length
              </div>
              <div className="grid grid-cols-4 gap-1">
                {CONTEXT_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() =>
                      onChange({ ...value, minContext: preset.value })
                    }
                    className={pillClass(value.minContext === preset.value)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Capabilities (GGUF / All) */}
          {isGgufScope && (
            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                Capabilities
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() =>
                    onChange({
                      ...value,
                      requireThinking: !value.requireThinking,
                    })
                  }
                  className={`inline-flex items-center justify-center gap-1.5 ${pillClass(value.requireThinking)}`}
                >
                  <Brain className="w-3 h-3" />
                  <span>Thinking</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    onChange({
                      ...value,
                      requireTools: !value.requireTools,
                    })
                  }
                  className={`inline-flex items-center justify-center gap-1.5 ${pillClass(value.requireTools)}`}
                >
                  <Wrench className="w-3 h-3" />
                  <span>Tool calling</span>
                </button>
              </div>
            </div>
          )}

          {/* Publisher / Quantizer */}
          {format !== "audiocpp" && (
            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                Publisher / Quantizer
              </div>
              {isGgufScope && (
                <div className="flex flex-wrap gap-1">
                  {QUANTIZER_PRESETS.map((org) => {
                    const active =
                      value.author.trim().toLowerCase() === org.toLowerCase();
                    return (
                      <button
                        key={org}
                        type="button"
                        onClick={() =>
                          onChange({ ...value, author: active ? "" : org })
                        }
                        className={pillClass(active)}
                      >
                        {org}
                      </button>
                    );
                  })}
                </div>
              )}
              <div className="relative">
                <input
                  type="text"
                  value={value.author}
                  onChange={(e) =>
                    onChange({ ...value, author: e.target.value })
                  }
                  placeholder="Any Hugging Face org or user…"
                  className="w-full px-2.5 py-1.5 pr-7 rounded-lg bg-[#141a24] border border-[#222c3e] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#384c70]"
                />
                {value.author && (
                  <button
                    type="button"
                    onClick={() => onChange({ ...value, author: "" })}
                    aria-label="Clear publisher"
                    className="absolute right-2 top-1/2 -translate-y-1/2 text-[#687389] hover:text-[#e6ecf5] cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Access & Recency */}
          <div className="space-y-2 pt-1 border-t border-[#1c2332]">
            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
                Updated Within
              </div>
              <div className="grid grid-cols-3 gap-1">
                {UPDATED_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() =>
                      onChange({ ...value, updatedWithinDays: preset.days })
                    }
                    className={pillClass(
                      value.updatedWithinDays === preset.days,
                    )}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1 pt-0.5">
              <button
                type="button"
                onClick={() =>
                  onChange({ ...value, hideGated: !value.hideGated })
                }
                className="w-full flex items-center justify-between px-2 py-1.5 rounded-lg hover:bg-[#171f2e] text-xs text-[#c7d0e0] transition-colors cursor-pointer"
              >
                <span>Hide gated repositories</span>
                <span
                  className={`w-4 h-4 rounded flex items-center justify-center border transition-colors ${
                    value.hideGated
                      ? "bg-[#f5a623] border-[#f5a623] text-[#0b0e14]"
                      : "bg-[#141a24] border-[#2c384e]"
                  }`}
                >
                  {value.hideGated && <Check className="w-3 h-3 stroke-[2.5]" />}
                </span>
              </button>

              <button
                type="button"
                onClick={() =>
                  onChange({ ...value, hideInstalled: !value.hideInstalled })
                }
                className="w-full flex items-center justify-between px-2 py-1.5 rounded-lg hover:bg-[#171f2e] text-xs text-[#c7d0e0] transition-colors cursor-pointer"
              >
                <span>Hide already downloaded</span>
                <span
                  className={`w-4 h-4 rounded flex items-center justify-center border transition-colors ${
                    value.hideInstalled
                      ? "bg-[#f5a623] border-[#f5a623] text-[#0b0e14]"
                      : "bg-[#141a24] border-[#2c384e]"
                  }`}
                >
                  {value.hideInstalled && (
                    <Check className="w-3 h-3 stroke-[2.5]" />
                  )}
                </span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
