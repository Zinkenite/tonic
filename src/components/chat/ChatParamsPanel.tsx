import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  Brain,
  ChevronDown,
  ChevronRight,
  Gauge,
  RotateCcw,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { Select } from "../Select";
import {
  DEFAULT_CHAT_PARAMS,
  type ChatParams,
  type LocalModel,
  type ModelCapabilities,
} from "../../types";

interface ChatParamsPanelProps {
  params: ChatParams;
  selectedModel: LocalModel | null;
  capabilities: ModelCapabilities | null;
  capabilitiesLoading: boolean;
  onChange: (next: ChatParams) => void;
  onClose: () => void;
}

const SYSTEM_PRESETS = [
  {
    label: "Concise",
    prompt: "Be concise, direct, and accurate. Avoid unnecessary filler.",
  },
  {
    label: "Coding",
    prompt:
      "You are a senior software engineer. Provide clean, idiomatic code with brief explanations of tradeoffs and edge cases.",
  },
  {
    label: "Tutor",
    prompt:
      "Explain concepts step-by-step with clear examples and check for common misconceptions.",
  },
];

const EFFORT_LABELS: Record<string, string> = {
  off: "Off",
  none: "None",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "XHigh",
  max: "Max",
};

function formatEffortLabel(level: string): string {
  return EFFORT_LABELS[level.toLowerCase()] ?? level;
}

function formatContextLength(ctx: number): string {
  if (ctx >= 1_000_000) return `${(ctx / 1_000_000).toFixed(1)}M ctx`;
  if (ctx >= 1024) return `${Math.round(ctx / 1024)}k ctx`;
  return `${ctx} ctx`;
}

interface NullableSliderProps {
  label: string;
  value: number | null | undefined;
  defaultHint?: number | null;
  min: number;
  max: number;
  step: number;
  fallbackValue: number;
  decimals?: number;
  helpText?: string;
  onChange: (next: number | null) => void;
}

const NullableSlider: React.FC<NullableSliderProps> = ({
  label,
  value,
  defaultHint,
  min,
  max,
  step,
  fallbackValue,
  decimals = 2,
  helpText,
  onChange,
}) => {
  const isOverridden = value !== null && value !== undefined;
  const displaySliderVal = isOverridden
    ? value
    : defaultHint !== null && defaultHint !== undefined
      ? Math.min(max, Math.max(min, defaultHint))
      : fallbackValue;

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs gap-2">
        <label className="font-medium text-[#cfd8e8]">{label}</label>
        <div className="flex items-center gap-1.5">
          {isOverridden ? (
            <>
              <span className="font-mono text-[#f5b038]">
                {value.toFixed(decimals)}
              </span>
              <button
                type="button"
                onClick={() => onChange(null)}
                title={`Reset ${label} to Auto`}
                className="p-0.5 rounded text-[#7d889e] hover:text-[#f3f6fb] hover:bg-[#1a2230] transition-colors cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
              </button>
            </>
          ) : (
            <span className="font-mono text-[11px] text-[#7d889e]">
              {defaultHint !== null && defaultHint !== undefined
                ? `Auto (${defaultHint.toFixed(decimals)})`
                : "Auto"}
            </span>
          )}
        </div>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={displaySliderVal}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className={`w-full cursor-pointer ${
          isOverridden ? "accent-[#f5a623]" : "accent-[#4c5d7a] opacity-75 hover:opacity-100"
        }`}
      />
      {helpText && <p className="text-[11px] text-[#6c778c]">{helpText}</p>}
    </div>
  );
};

export const ChatParamsPanel: React.FC<ChatParamsPanelProps> = ({
  params,
  selectedModel,
  capabilities,
  capabilitiesLoading,
  onChange,
  onClose,
}) => {
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const thinkingValue = params.enableThinking ?? null;
  const effortValue = params.reasoningEffort ?? null;
  const budgetValue = params.reasoningBudgetTokens ?? null;

  const capsReady =
    capabilities && selectedModel && capabilities.modelId === selectedModel.id
      ? capabilities
      : null;

  const effortLevels = capsReady?.reasoningEffortLevels ?? [];
  const supportsEffort = Boolean(
    capsReady?.supportsReasoningEffort && effortLevels.length > 0
  );
  const supportsThinking = capsReady ? capsReady.supportsThinking : true;
  const effortOffLevel = supportsEffort
    ? effortLevels.find(
        (l) =>
          (l.toLowerCase() === "none" || l.toLowerCase() === "off") &&
          !(capsReady?.reasoningEffortRejected ?? []).some(
            (r) => r.toLowerCase() === l.toLowerCase()
          )
      ) ?? null
    : null;

  const staleEffort = Boolean(
    effortValue &&
      capsReady &&
      (!supportsEffort ||
        !effortLevels.some(
          (l) => l.toLowerCase() === effortValue.toLowerCase()
        ))
  );

  const activeOverrideCount = useMemo(() => {
    let count = 0;
    if (params.systemPrompt.trim()) count++;
    if (thinkingValue !== null) count++;
    if (effortValue !== null) count++;
    if (budgetValue !== null) count++;
    if (params.temperature !== null) count++;
    if (params.topP !== null) count++;
    if ((params.minP ?? null) !== null) count++;
    if ((params.topK ?? null) !== null) count++;
    if ((params.repeatPenalty ?? null) !== null) count++;
    if ((params.presencePenalty ?? null) !== null) count++;
    if (params.maxTokens !== null) count++;
    if (params.seed !== null) count++;
    return count;
  }, [params, thinkingValue, effortValue, budgetValue]);

  const advancedOverrideCount = useMemo(() => {
    let count = 0;
    if (budgetValue !== null) count++;
    if ((params.minP ?? null) !== null) count++;
    if ((params.topK ?? null) !== null) count++;
    if ((params.repeatPenalty ?? null) !== null) count++;
    if ((params.presencePenalty ?? null) !== null) count++;
    if (params.seed !== null) count++;
    return count;
  }, [params, budgetValue]);

  const thinkingHint = useMemo(() => {
    if (!capsReady) {
      return "Overrides reasoning mode for thinking models. Auto uses the model's default.";
    }
    if (!capsReady.supportsThinking) {
      return "Thinking template not detected for this model. Turning Off still sends token budget = 0.";
    }
    if (thinkingValue === false) {
      if (capsReady.supportsEnableThinking) {
        return "Uses template toggle (enable_thinking = false) + token budget = 0.";
      }
      if (effortOffLevel) {
        return `Sets reasoning effort to ${effortOffLevel} + token budget = 0.`;
      }
      if (supportsEffort) {
        const lowest = effortLevels[0] ?? "low";
        return `Template has no off mode — drops effort to ${lowest} + forces token budget = 0.`;
      }
      return "Forces token budget = 0 at the sampler level.";
    }
    if (capsReady.supportsEnableThinking) {
      return "Model supports native enable_thinking toggling. Auto uses its default.";
    }
    if (supportsEffort) {
      return "Model uses reasoning effort levels. Auto uses the template default.";
    }
    return "Overrides reasoning mode for this model. Auto uses its default.";
  }, [capsReady, thinkingValue, effortOffLevel, supportsEffort, effortLevels]);

  const effortOptions = useMemo(
    () => [
      { value: "", label: "Auto (model default)" },
      ...effortLevels.map((lvl) => ({
        value: lvl,
        label: formatEffortLabel(lvl),
      })),
    ],
    [effortLevels]
  );

  const defaults = capsReady?.defaultSampling;

  return (
    <aside className="w-[310px] shrink-0 bg-[#0f131b] border-l border-[#1c2332] flex flex-col min-h-0">
      {/* Header */}
      <div className="h-[52px] px-4 border-b border-[#1c2332] flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2 text-xs font-semibold text-[#f3f6fb]">
          <SlidersHorizontal className="w-3.5 h-3.5 text-[#f5b038]" />
          <span>Parameters</span>
          {activeOverrideCount > 0 && (
            <span className="px-1.5 py-0.5 rounded-full bg-[#261e12] border border-[#f5a623]/30 text-[10px] font-mono text-[#f5b038]">
              {activeOverrideCount}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1">
          {activeOverrideCount > 0 && (
            <button
              type="button"
              onClick={() => onChange({ ...DEFAULT_CHAT_PARAMS })}
              title="Reset all parameters to Auto"
              className="p-1.5 rounded-lg text-[#808ba0] hover:text-[#f3f6fb] hover:bg-[#1a2230] transition-colors cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            title="Close parameters"
            className="p-1.5 rounded-lg text-[#808ba0] hover:text-[#f3f6fb] hover:bg-[#1a2230] transition-colors cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Model Capabilities Strip */}
      {selectedModel && (
        <div className="px-4 py-2.5 border-b border-[#1c2332] bg-[#0d1119] space-y-1.5 shrink-0">
          <div className="flex items-center justify-between gap-2">
            <span
              className="text-[11px] font-medium text-[#cfd8e8] truncate"
              title={selectedModel.name}
            >
              {selectedModel.name}
            </span>
            <span
              className="inline-flex items-center gap-1 text-[10px] font-mono text-[#7d889e] shrink-0"
              title={
                capsReady?.source === "live"
                  ? "Capabilities read live from llama-server /props"
                  : capsReady?.source === "gguf"
                    ? "Capabilities inspected from GGUF header metadata"
                    : "Model capabilities"
              }
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  capsReady?.source === "live"
                    ? "bg-emerald-400"
                    : capsReady?.source === "gguf"
                      ? "bg-sky-400/80"
                      : "bg-[#4f5b73]"
                }`}
              />
              {capabilitiesLoading && !capsReady
                ? "Inspecting..."
                : capsReady?.source === "live"
                  ? "Live"
                  : capsReady?.source === "gguf"
                    ? "GGUF"
                    : "Basic"}
            </span>
          </div>

          {capsReady && (
            <div className="flex flex-wrap gap-1">
              {capsReady.supportsThinking && (
                <span className="px-1.5 py-0.5 rounded bg-[#261e12] border border-[#f5a623]/25 text-[10px] text-[#f5b038]">
                  Thinking
                </span>
              )}
              {supportsEffort && (
                <span className="px-1.5 py-0.5 rounded bg-[#18202e] border border-[#2a3852] text-[10px] text-[#cfd8e8]">
                  Effort ({effortLevels.length})
                </span>
              )}
              {capsReady.supportsVision && (
                <span className="px-1.5 py-0.5 rounded bg-sky-500/12 border border-sky-500/25 text-[10px] text-sky-300">
                  Vision
                </span>
              )}
              {capsReady.contextLength && (
                <span className="px-1.5 py-0.5 rounded bg-[#141a26] border border-[#222c3e] text-[10px] font-mono text-[#8d99b0]">
                  {formatContextLength(capsReady.contextLength)}
                </span>
              )}
              {!capsReady.supportsThinking &&
                !supportsEffort &&
                !capsReady.supportsVision &&
                !capsReady.contextLength && (
                  <span className="text-[10.5px] text-[#687389]">
                    Standard chat model
                  </span>
                )}
            </div>
          )}
        </div>
      )}

      {/* Scrollable Sections */}
      <div className="flex-1 overflow-y-auto p-4 space-y-5">
        {/* Section 1: Reasoning */}
        <section className="space-y-3">
          <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
            Reasoning
          </div>

          {/* Thinking Mode */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <label className="font-medium text-[#cfd8e8] flex items-center gap-1.5">
                <Brain className="w-3.5 h-3.5 text-[#f5b038]" />
                <span>Thinking</span>
              </label>
              <span className="font-mono text-[11px] text-[#8d99b0]">
                {thinkingValue === null
                  ? "Auto"
                  : thinkingValue
                    ? "On"
                    : "Off"}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1 p-1 rounded-xl bg-[#131822] border border-[#222c3e]">
              {(
                [
                  { label: "Auto", value: null },
                  { label: "On", value: true },
                  { label: "Off", value: false },
                ] as const
              ).map((opt) => {
                const active = thinkingValue === opt.value;
                return (
                  <button
                    key={opt.label}
                    type="button"
                    onClick={() =>
                      onChange({ ...params, enableThinking: opt.value })
                    }
                    className={`py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                      active
                        ? opt.value === null
                          ? "bg-[#1d273b] text-[#f3f6fb] border border-[#384c70]"
                          : "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30"
                        : "text-[#808ba0] hover:text-[#e6ecf5] hover:bg-[#18202e] border border-transparent"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
            <p
              className={`text-[11px] leading-relaxed ${
                supportsThinking ? "text-[#6c778c]" : "text-[#5c677d]"
              }`}
            >
              {thinkingHint}
            </p>
          </div>

          {/* Reasoning Effort */}
          {supportsEffort && (
            <div
              className={`space-y-2 transition-opacity ${
                thinkingValue === false ? "opacity-45 pointer-events-none" : ""
              }`}
            >
              <div className="flex items-center justify-between text-xs">
                <label className="font-medium text-[#cfd8e8] flex items-center gap-1.5">
                  <Gauge className="w-3.5 h-3.5 text-[#f5b038]" />
                  <span>Thinking Effort</span>
                </label>
                <div className="flex items-center gap-1.5">
                  <span className="font-mono text-[11px] text-[#8d99b0]">
                    {effortValue ? formatEffortLabel(effortValue) : "Auto"}
                  </span>
                  {effortValue && (
                    <button
                      type="button"
                      onClick={() =>
                        onChange({ ...params, reasoningEffort: null })
                      }
                      title="Reset effort to Auto"
                      className="p-0.5 rounded text-[#7d889e] hover:text-[#f3f6fb] hover:bg-[#1a2230] cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                    </button>
                  )}
                </div>
              </div>

              {effortLevels.length <= 4 ? (
                <div className="flex flex-wrap gap-1 p-1 rounded-xl bg-[#131822] border border-[#222c3e]">
                  {[
                    { value: null as string | null, label: "Auto" },
                    ...effortLevels.map((lvl) => ({
                      value: lvl as string | null,
                      label: formatEffortLabel(lvl),
                    })),
                  ].map((opt) => {
                    const active =
                      (effortValue ?? null)?.toLowerCase() ===
                      (opt.value ?? null)?.toLowerCase();
                    return (
                      <button
                        key={opt.label}
                        type="button"
                        onClick={() =>
                          onChange({ ...params, reasoningEffort: opt.value })
                        }
                        className={`flex-1 min-w-[46px] py-1.5 px-1.5 rounded-lg text-[11px] font-medium transition-colors cursor-pointer ${
                          active
                            ? opt.value === null
                              ? "bg-[#1d273b] text-[#f3f6fb] border border-[#384c70]"
                              : "bg-[#261e12] text-[#f5b038] border border-[#f5a623]/30"
                            : "text-[#808ba0] hover:text-[#e6ecf5] hover:bg-[#18202e] border border-transparent"
                        }`}
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
              ) : (
                <Select
                  value={effortValue ?? ""}
                  onChange={(val) =>
                    onChange({ ...params, reasoningEffort: val || null })
                  }
                  options={effortOptions}
                  placeholder="Auto (model default)"
                  size="md"
                />
              )}
              <p className="text-[11px] text-[#6c778c]">
                How deeply the model reasons before answering.
              </p>
            </div>
          )}

          {/* Stale effort warning when switching to a model that doesn't accept it */}
          {staleEffort && (
            <div className="flex items-start justify-between gap-2 px-2.5 py-2 rounded-lg bg-amber-500/10 border border-amber-500/25 text-[11px] text-amber-300">
              <div className="flex items-start gap-1.5 min-w-0">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                <span>
                  Saved effort <code className="font-mono">{effortValue}</code>{" "}
                  is ignored for this model.
                </span>
              </div>
              <button
                type="button"
                onClick={() => onChange({ ...params, reasoningEffort: null })}
                className="text-[10.5px] font-medium underline shrink-0 cursor-pointer"
              >
                Clear
              </button>
            </div>
          )}
        </section>

        <div className="border-t border-[#1c2332]" />

        {/* Section 2: System Prompt */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <label className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
              System Prompt
            </label>
            {params.systemPrompt && (
              <button
                type="button"
                onClick={() => onChange({ ...params, systemPrompt: "" })}
                className="text-[11px] text-[#7d889e] hover:text-[#e6ecf5] cursor-pointer"
              >
                Clear
              </button>
            )}
          </div>
          <textarea
            value={params.systemPrompt}
            onChange={(e) =>
              onChange({ ...params, systemPrompt: e.target.value })
            }
            rows={4}
            placeholder="Optional instructions sent at the start of this chat..."
            className="w-full rounded-xl bg-[#131822] border border-[#222c3e] focus:border-[#f5a623]/50 outline-none p-2.5 text-xs text-[#e6ecf5] placeholder:text-[#616c82] resize-y leading-relaxed"
          />
          <div className="flex flex-wrap gap-1.5">
            {SYSTEM_PRESETS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() =>
                  onChange({ ...params, systemPrompt: preset.prompt })
                }
                className="px-2 py-1 rounded-md bg-[#141a26] hover:bg-[#1c2434] border border-[#222c3e] text-[11px] text-[#9aa4b8] hover:text-[#e6ecf5] transition-colors cursor-pointer"
              >
                {preset.label}
              </button>
            ))}
          </div>
          <p className="text-[11px] text-[#6c778c]">
            Sets persistent behavior and tone for this chat.
          </p>
          {capsReady && !capsReady.supportsSystemRole && (
            <p className="text-[11px] text-amber-300/90">
              This model&apos;s chat template reports no native system role.
            </p>
          )}
        </section>

        <div className="border-t border-[#1c2332]" />

        {/* Section 3: Core Sampling */}
        <section className="space-y-4">
          <div className="text-[11px] font-semibold tracking-wider uppercase text-[#657086]">
            Sampling
          </div>

          <NullableSlider
            label="Temperature"
            value={params.temperature}
            defaultHint={defaults?.temperature}
            min={0}
            max={2}
            step={0.05}
            fallbackValue={0.7}
            helpText="Controls randomness. Lower is more focused and deterministic."
            onChange={(v) => onChange({ ...params, temperature: v })}
          />

          <NullableSlider
            label="Top P"
            value={params.topP}
            defaultHint={defaults?.topP}
            min={0.05}
            max={1}
            step={0.05}
            fallbackValue={0.95}
            helpText="Limits choices to the smallest set of tokens summing to P."
            onChange={(v) => onChange({ ...params, topP: v })}
          />

          {/* Max Tokens */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <label className="font-medium text-[#cfd8e8]">Max Tokens</label>
              {params.maxTokens !== null && (
                <button
                  type="button"
                  onClick={() => onChange({ ...params, maxTokens: null })}
                  title="Reset Max Tokens to Auto"
                  className="p-0.5 rounded text-[#7d889e] hover:text-[#f3f6fb] hover:bg-[#1a2230] cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" />
                </button>
              )}
            </div>
            <input
              type="number"
              min={1}
              step={256}
              value={params.maxTokens ?? ""}
              onChange={(e) => {
                const raw = e.target.value.trim();
                if (!raw) {
                  onChange({ ...params, maxTokens: null });
                } else {
                  const parsed = parseInt(raw, 10);
                  if (!Number.isNaN(parsed) && parsed > 0) {
                    onChange({ ...params, maxTokens: parsed });
                  }
                }
              }}
              placeholder="Auto (unlimited)"
              className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#222c3e] focus:border-[#f5a623]/50 outline-none text-xs font-mono text-[#e6ecf5] placeholder:text-[#616c82]"
            />
            <p className="text-[11px] text-[#6c778c]">
              Caps total generated tokens per reply, including thinking.
            </p>
          </div>
        </section>

        <div className="border-t border-[#1c2332]" />

        {/* Section 4: Collapsible Advanced */}
        <section className="space-y-3">
          <button
            type="button"
            onClick={() => setAdvancedOpen((v) => !v)}
            className="w-full flex items-center justify-between text-left group cursor-pointer"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider uppercase text-[#657086] group-hover:text-[#9aa4b8] transition-colors">
              {advancedOpen ? (
                <ChevronDown className="w-3.5 h-3.5" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" />
              )}
              <span>Advanced</span>
            </span>
            {advancedOverrideCount > 0 && (
              <span className="px-1.5 py-0.5 rounded-full bg-[#261e12] border border-[#f5a623]/30 text-[10px] font-mono text-[#f5b038]">
                {advancedOverrideCount}
              </span>
            )}
          </button>

          {advancedOpen && (
            <div className="space-y-4 pt-1">
              {/* Thinking Budget */}
              <div
                className={`space-y-1.5 ${
                  thinkingValue === false
                    ? "opacity-45 pointer-events-none"
                    : ""
                }`}
              >
                <div className="flex items-center justify-between text-xs">
                  <label className="font-medium text-[#cfd8e8]">
                    Thinking Budget
                  </label>
                  {budgetValue !== null && (
                    <button
                      type="button"
                      onClick={() =>
                        onChange({ ...params, reasoningBudgetTokens: null })
                      }
                      title="Reset Thinking Budget to Auto"
                      className="p-0.5 rounded text-[#7d889e] hover:text-[#f3f6fb] hover:bg-[#1a2230] cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                    </button>
                  )}
                </div>
                <input
                  type="number"
                  min={0}
                  step={256}
                  value={budgetValue ?? ""}
                  onChange={(e) => {
                    const raw = e.target.value.trim();
                    if (!raw) {
                      onChange({ ...params, reasoningBudgetTokens: null });
                    } else {
                      const parsed = parseInt(raw, 10);
                      if (!Number.isNaN(parsed) && parsed >= 0) {
                        onChange({ ...params, reasoningBudgetTokens: parsed });
                      }
                    }
                  }}
                  placeholder="Auto (unrestricted)"
                  className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#222c3e] focus:border-[#f5a623]/50 outline-none text-xs font-mono text-[#e6ecf5] placeholder:text-[#616c82]"
                />
                <p className="text-[11px] text-[#6c778c]">
                  Caps reasoning tokens before wrapping up (0 = off on
                  llama.cpp).
                </p>
              </div>

              <NullableSlider
                label="Min P"
                value={params.minP}
                defaultHint={defaults?.minP}
                min={0}
                max={1}
                step={0.01}
                fallbackValue={0.05}
                helpText="Drops tokens below this fraction of the top token's probability."
                onChange={(v) => onChange({ ...params, minP: v })}
              />

              {/* Top K */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label className="font-medium text-[#cfd8e8]">Top K</label>
                  <div className="flex items-center gap-1.5">
                    {params.topK !== null && params.topK !== undefined ? (
                      <button
                        type="button"
                        onClick={() => onChange({ ...params, topK: null })}
                        title="Reset Top K to Auto"
                        className="p-0.5 rounded text-[#7d889e] hover:text-[#f3f6fb] hover:bg-[#1a2230] cursor-pointer"
                      >
                        <RotateCcw className="w-3 h-3" />
                      </button>
                    ) : (
                      <span className="font-mono text-[11px] text-[#7d889e]">
                        {defaults?.topK !== null && defaults?.topK !== undefined
                          ? `Auto (${defaults.topK})`
                          : "Auto"}
                      </span>
                    )}
                  </div>
                </div>
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={params.topK ?? ""}
                  onChange={(e) => {
                    const raw = e.target.value.trim();
                    if (!raw) {
                      onChange({ ...params, topK: null });
                    } else {
                      const parsed = parseInt(raw, 10);
                      if (!Number.isNaN(parsed) && parsed >= 0) {
                        onChange({ ...params, topK: parsed });
                      }
                    }
                  }}
                  placeholder={
                    defaults?.topK !== null && defaults?.topK !== undefined
                      ? `Auto (${defaults.topK})`
                      : "Auto"
                  }
                  className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#222c3e] focus:border-[#f5a623]/50 outline-none text-xs font-mono text-[#e6ecf5] placeholder:text-[#616c82]"
                />
                <p className="text-[11px] text-[#6c778c]">
                  Limits each step to the K most likely tokens (0 = disabled).
                </p>
              </div>

              <NullableSlider
                label="Repeat Penalty"
                value={params.repeatPenalty}
                defaultHint={defaults?.repeatPenalty}
                min={1}
                max={2}
                step={0.05}
                fallbackValue={1.1}
                helpText="Penalizes recently used tokens to reduce repetition."
                onChange={(v) => onChange({ ...params, repeatPenalty: v })}
              />

              <NullableSlider
                label="Presence Penalty"
                value={params.presencePenalty}
                defaultHint={defaults?.presencePenalty}
                min={-2}
                max={2}
                step={0.1}
                fallbackValue={0}
                decimals={1}
                helpText="Encourages new topics by penalizing tokens already used."
                onChange={(v) => onChange({ ...params, presencePenalty: v })}
              />

              {/* Seed */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label className="font-medium text-[#cfd8e8]">
                    Seed (optional)
                  </label>
                  {params.seed !== null && (
                    <button
                      type="button"
                      onClick={() => onChange({ ...params, seed: null })}
                      title="Reset Seed to Random"
                      className="p-0.5 rounded text-[#7d889e] hover:text-[#f3f6fb] hover:bg-[#1a2230] cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                    </button>
                  )}
                </div>
                <input
                  type="number"
                  value={params.seed ?? ""}
                  onChange={(e) => {
                    const raw = e.target.value.trim();
                    if (!raw) {
                      onChange({ ...params, seed: null });
                    } else {
                      const parsed = parseInt(raw, 10);
                      if (!Number.isNaN(parsed)) {
                        onChange({ ...params, seed: parsed });
                      }
                    }
                  }}
                  placeholder="Random"
                  className="w-full px-3 py-2 rounded-lg bg-[#131822] border border-[#222c3e] focus:border-[#f5a623]/50 outline-none text-xs font-mono text-[#e6ecf5] placeholder:text-[#616c82]"
                />
                <p className="text-[11px] text-[#6c778c]">
                  Fixes the RNG seed for repeatable outputs.
                </p>
              </div>
            </div>
          )}
        </section>
      </div>
    </aside>
  );
};
