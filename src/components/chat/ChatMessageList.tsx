import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  Box,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Layers,
  Loader2,
  Pencil,
  RefreshCw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { MarkdownContent } from "./MarkdownContent";
import type { ChatMessage, LocalModel } from "../../types";

interface ChatMessageListProps {
  messages: ChatMessage[];
  streamingMessageId: string | null;
  streamStatus: string | null;
  selectedModel: LocalModel | null;
  hasAnyModels: boolean;
  onSelectStarter: (prompt: string) => void;
  onEditAndResend: (messageId: string, newContent: string) => void;
  onRegenerate: (assistantMessageId: string) => void;
  onDeleteMessage: (messageId: string) => void;
  onGoToModels: () => void;
  onGoToBackends: () => void;
}

const STARTER_PROMPTS = [
  {
    title: "Explain a concept",
    prompt: "Explain how KV caching works in transformer inference, concisely with a small example.",
  },
  {
    title: "Write code",
    prompt: "Write a clean TypeScript debounce utility with cancel support and proper generics.",
  },
  {
    title: "Debug & refactor",
    prompt: "What are the most common causes of memory leaks in React effects and how do I avoid them?",
  },
  {
    title: "Summarize & structure",
    prompt: "Give me a crisp checklist for benchmarking local LLM quantization quality vs. speed.",
  },
];

function splitReasoningAndAnswer(
  content: string,
  explicitReasoning?: string | null
): { reasoning: string; answer: string; thinkingInProgress: boolean } {
  const extra = explicitReasoning?.trim() ?? "";

  // Check for inline <think>...</think> blocks
  const openIdx = content.indexOf("<think>");
  if (openIdx !== -1) {
    const closeIdx = content.indexOf("</think>", openIdx + 7);
    if (closeIdx !== -1) {
      const inlineThink = content.slice(openIdx + 7, closeIdx).trim();
      const before = content.slice(0, openIdx).trim();
      const after = content.slice(closeIdx + 8).trim();
      const answer = [before, after].filter(Boolean).join("\n\n");
      const combinedReasoning = [extra, inlineThink].filter(Boolean).join("\n\n");
      return {
        reasoning: combinedReasoning,
        answer,
        thinkingInProgress: false,
      };
    } else {
      const inlineThink = content.slice(openIdx + 7).trim();
      const before = content.slice(0, openIdx).trim();
      const combinedReasoning = [extra, inlineThink].filter(Boolean).join("\n\n");
      return {
        reasoning: combinedReasoning,
        answer: before,
        thinkingInProgress: true,
      };
    }
  }

  return {
    reasoning: extra,
    answer: content,
    thinkingInProgress: Boolean(extra && !content.trim()),
  };
}

const ReasoningBlock: React.FC<{
  reasoning: string;
  isStreaming: boolean;
  activeThinking: boolean;
}> = ({ reasoning, isStreaming, activeThinking }) => {
  const [manualToggle, setManualToggle] = useState<boolean | null>(null);
  const expanded =
    manualToggle !== null ? manualToggle : isStreaming && activeThinking;

  return (
    <div className="mb-3 rounded-xl bg-[#111622] border border-[#20293c] overflow-hidden">
      <button
        type="button"
        onClick={() => setManualToggle(!expanded)}
        className="w-full flex items-center justify-between px-3 py-2 text-[11.5px] text-[#9aa4b8] hover:text-[#e6ecf5] hover:bg-[#151c2a] transition-colors cursor-pointer"
      >
        <span className="flex items-center gap-2 font-medium">
          <Brain
            className={`w-3.5 h-3.5 ${
              isStreaming && activeThinking
                ? "text-[#f5b038] animate-pulse"
                : "text-[#808ba0]"
            }`}
          />
          <span>
            {isStreaming && activeThinking ? "Thinking..." : "Reasoning"}
          </span>
        </span>
        {expanded ? (
          <ChevronDown className="w-3.5 h-3.5 text-[#687389]" />
        ) : (
          <ChevronRight className="w-3.5 h-3.5 text-[#687389]" />
        )}
      </button>
      {expanded && (
        <div className="px-3.5 pb-3 pt-1 border-t border-[#1c2434] text-xs text-[#8f9bb2] whitespace-pre-wrap leading-relaxed font-mono max-h-72 overflow-y-auto">
          {reasoning}
        </div>
      )}
    </div>
  );
};

export const ChatMessageList: React.FC<ChatMessageListProps> = ({
  messages,
  streamingMessageId,
  streamStatus,
  selectedModel,
  hasAnyModels,
  onSelectStarter,
  onEditAndResend,
  onRegenerate,
  onDeleteMessage,
  onGoToModels,
  onGoToBackends,
}) => {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stuckToBottomRef = useRef(true);
  const isProgrammaticScrollRef = useRef(false);
  const lastScrollTopRef = useRef(0);
  const [showJumpBottom, setShowJumpBottom] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState("");

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (e.deltaY < 0) {
      const el = scrollRef.current;
      stuckToBottomRef.current = false;
      isProgrammaticScrollRef.current = false;
      if (el && el.scrollHeight > el.clientHeight + 4 && messages.length > 0) {
        setShowJumpBottom(true);
      }
    }
  };

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;

    const currentTop = el.scrollTop;
    const prevTop = lastScrollTopRef.current;
    lastScrollTopRef.current = currentTop;

    if (isProgrammaticScrollRef.current) {
      isProgrammaticScrollRef.current = false;
      return;
    }

    const distFromBottom = el.scrollHeight - currentTop - el.clientHeight;
    const scrollingUp = currentTop < prevTop;

    if (scrollingUp) {
      stuckToBottomRef.current = false;
    } else if (distFromBottom <= 24) {
      stuckToBottomRef.current = true;
    }

    setShowJumpBottom(
      !stuckToBottomRef.current && distFromBottom > 24 && messages.length > 0
    );
  };

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !stuckToBottomRef.current) return;
    const maxTop = el.scrollHeight - el.clientHeight;
    if (maxTop <= el.scrollTop) return;
    isProgrammaticScrollRef.current = true;
    el.scrollTop = el.scrollHeight;
    lastScrollTopRef.current = el.scrollTop;
  }, [messages, streamStatus]);

  const scrollToBottom = () => {
    const el = scrollRef.current;
    if (!el) return;
    stuckToBottomRef.current = true;
    isProgrammaticScrollRef.current = false;
    setShowJumpBottom(false);
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1600);
  };

  if (messages.length === 0) {
    return (
      <div className="flex-1 overflow-y-auto px-6 py-10 flex items-center justify-center">
        <div className="w-full max-w-2xl space-y-7">
          {/* Welcome Header */}
          <div className="text-center space-y-3">
            <div className="w-12 h-12 mx-auto rounded-2xl bg-[#151a24] border border-[#f5a623]/45 flex items-center justify-center shadow-[0_0_24px_rgba(245,166,35,0.14)]">
              <Sparkles className="w-5 h-5 text-[#f5b038]" />
            </div>
            <div className="space-y-1">
              <h1 className="text-xl font-semibold tracking-tight text-[#f3f6fb]">
                {selectedModel
                  ? `Chat with ${selectedModel.name}`
                  : "Local AI Chat"}
              </h1>
              <p className="text-xs text-[#808ba0] max-w-md mx-auto leading-relaxed">
                {selectedModel
                  ? "Private local inference routed through llama-swap. Switch models anytime from the header."
                  : hasAnyModels
                    ? "Install a routable server backend (like llama.cpp) to chat with your local models."
                    : "Download a local GGUF model and backend to start chatting."}
              </p>
            </div>
          </div>

          {selectedModel ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {STARTER_PROMPTS.map((item) => (
                <button
                  key={item.title}
                  type="button"
                  onClick={() => onSelectStarter(item.prompt)}
                  className="text-left p-3.5 rounded-xl bg-[#121722] hover:bg-[#171e2d] border border-[#1f2839] hover:border-[#2f3d58] transition-all cursor-pointer group"
                >
                  <div className="text-xs font-semibold text-[#e6ecf5] group-hover:text-[#f5b038] transition-colors">
                    {item.title}
                  </div>
                  <div className="text-[11.5px] text-[#7f8ba3] mt-1 line-clamp-2 leading-relaxed">
                    {item.prompt}
                  </div>
                </button>
              ))}
            </div>
          ) : (
            <div className="flex items-center justify-center gap-3">
              <button
                type="button"
                onClick={onGoToModels}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer"
              >
                <Box className="w-3.5 h-3.5" />
                <span>Open Models</span>
              </button>
              <button
                type="button"
                onClick={onGoToBackends}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-xs font-medium text-[#d5deed] transition-colors cursor-pointer"
              >
                <Layers className="w-3.5 h-3.5 text-[#f5b038]" />
                <span>Install Backends</span>
              </button>
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="relative flex-1 min-h-0">
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        onWheel={handleWheel}
        className="h-full overflow-y-auto px-4 sm:px-6 py-6"
      >
        <div className="max-w-3xl mx-auto space-y-6 pb-4">
          {messages.map((msg) => {
            const isUser = msg.role === "user";
            const isStreamingThis = msg.id === streamingMessageId;

            if (isUser) {
              const isEditing = editingId === msg.id;
              return (
                <div key={msg.id} className="flex flex-col items-end group">
                  <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-[#18202e] border border-[#263248] px-4 py-3 text-[13.5px] leading-relaxed text-[#f3f6fb] shadow-sm">
                    {msg.images && msg.images.length > 0 && (
                      <div className="flex flex-wrap gap-2 mb-2.5">
                        {msg.images.map((img) => (
                          <img
                            key={img.id}
                            src={img.dataUrl}
                            alt={img.name}
                            className="max-h-48 max-w-[240px] rounded-lg border border-[#2c3952] object-cover"
                          />
                        ))}
                      </div>
                    )}

                    {isEditing ? (
                      <div className="space-y-2 min-w-[280px] sm:min-w-[420px]">
                        <textarea
                          autoFocus
                          rows={3}
                          value={editDraft}
                          onChange={(e) => setEditDraft(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Escape") setEditingId(null);
                            if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                              e.preventDefault();
                              if (editDraft.trim()) {
                                onEditAndResend(msg.id, editDraft.trim());
                                setEditingId(null);
                              }
                            }
                          }}
                          className="w-full rounded-lg bg-[#0f131b] border border-[#f5a623]/50 p-2.5 text-xs text-[#f3f6fb] outline-none resize-y"
                        />
                        <div className="flex items-center justify-end gap-1.5">
                          <button
                            type="button"
                            onClick={() => setEditingId(null)}
                            className="px-2.5 py-1 rounded-md bg-[#121721] border border-[#242e40] text-[11px] text-[#9aa4b8] hover:text-[#f3f6fb] cursor-pointer"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={!editDraft.trim()}
                            onClick={() => {
                              if (editDraft.trim()) {
                                onEditAndResend(msg.id, editDraft.trim());
                                setEditingId(null);
                              }
                            }}
                            className="px-3 py-1 rounded-md bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-[11px] font-semibold cursor-pointer disabled:opacity-40"
                          >
                            Save & Resend
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="whitespace-pre-wrap break-words">
                        {msg.content}
                      </div>
                    )}
                  </div>

                  {!isEditing && (
                    <div className="mt-1 flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity pr-1">
                      <button
                        type="button"
                        onClick={() => handleCopy(msg.id, msg.content)}
                        title="Copy"
                        className="p-1 rounded-md text-[#6c778c] hover:text-[#e6ecf5] hover:bg-[#161d29] cursor-pointer"
                      >
                        {copiedId === msg.id ? (
                          <Check className="w-3 h-3 text-emerald-400" />
                        ) : (
                          <Copy className="w-3 h-3" />
                        )}
                      </button>
                      {!streamingMessageId && (
                        <>
                          <button
                            type="button"
                            onClick={() => {
                              setEditingId(msg.id);
                              setEditDraft(msg.content);
                            }}
                            title="Edit & resend"
                            className="p-1 rounded-md text-[#6c778c] hover:text-[#e6ecf5] hover:bg-[#161d29] cursor-pointer"
                          >
                            <Pencil className="w-3 h-3" />
                          </button>
                          <button
                            type="button"
                            onClick={() => onDeleteMessage(msg.id)}
                            title="Delete message"
                            className="p-1 rounded-md text-[#6c778c] hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </>
                      )}
                    </div>
                  )}
                </div>
              );
            }

            // Assistant message
            const { reasoning, answer, thinkingInProgress } =
              splitReasoningAndAnswer(msg.content, msg.reasoning);
            const hasContent = Boolean(answer.trim() || reasoning.trim());

            return (
              <div key={msg.id} className="group flex items-start gap-3">
                <div className="w-7 h-7 rounded-full bg-[#151a24] border border-[#f5a623]/45 flex items-center justify-center shrink-0 mt-0.5">
                  <span className="text-[11px] font-extrabold text-[#f5b038]">
                    T
                  </span>
                </div>

                <div className="flex-1 min-w-0">
                  {/* Model Name Header */}
                  <div className="flex items-center gap-2 mb-1.5">
                    <span className="text-xs font-semibold text-[#cfd8e8] truncate">
                      {msg.modelId ?? selectedModel?.id ?? "Assistant"}
                    </span>
                    {isStreamingThis && (
                      <span className="inline-flex items-center gap-1.5 text-[11px] text-[#f5b038]">
                        <Loader2 className="w-3 h-3 animate-spin" />
                        <span>{streamStatus || "Generating..."}</span>
                      </span>
                    )}
                  </div>

                  {/* Reasoning / Thinking Block */}
                  {reasoning && (
                    <ReasoningBlock
                      reasoning={reasoning}
                      isStreaming={isStreamingThis}
                      activeThinking={thinkingInProgress}
                    />
                  )}

                  {/* Main Markdown Body */}
                  {answer ? (
                    <MarkdownContent content={answer} />
                  ) : isStreamingThis && !reasoning ? (
                    <div className="flex items-center gap-1.5 py-2 text-xs text-[#808ba0]">
                      <span className="w-1.5 h-1.5 rounded-full bg-[#f5a623] animate-bounce [animation-delay:-0.2s]" />
                      <span className="w-1.5 h-1.5 rounded-full bg-[#f5a623] animate-bounce [animation-delay:-0.1s]" />
                      <span className="w-1.5 h-1.5 rounded-full bg-[#f5a623] animate-bounce" />
                    </div>
                  ) : null}

                  {/* Error Banner */}
                  {msg.error && (
                    <div className="mt-2.5 p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 flex items-start justify-between gap-3">
                      <div className="flex items-start gap-2 text-xs text-rose-200 min-w-0">
                        <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                        <span className="break-words">{msg.error}</span>
                      </div>
                      {!streamingMessageId && (
                        <button
                          type="button"
                          onClick={() => onRegenerate(msg.id)}
                          className="px-2.5 py-1 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 text-[11px] font-medium shrink-0 cursor-pointer"
                        >
                          Retry
                        </button>
                      )}
                    </div>
                  )}

                  {/* Footer Actions & Metrics */}
                  {!isStreamingThis && (hasContent || msg.error) && (
                    <div className="mt-2 flex items-center flex-wrap justify-between gap-2">
                      <div className="flex items-center gap-1 opacity-70 group-hover:opacity-100 transition-opacity">
                        {answer && (
                          <button
                            type="button"
                            onClick={() => handleCopy(msg.id, answer)}
                            title="Copy response"
                            className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] text-[#7d889e] hover:text-[#e6ecf5] hover:bg-[#161d29] cursor-pointer"
                          >
                            {copiedId === msg.id ? (
                              <>
                                <Check className="w-3 h-3 text-emerald-400" />
                                <span className="text-emerald-300">Copied</span>
                              </>
                            ) : (
                              <>
                                <Copy className="w-3 h-3" />
                                <span>Copy</span>
                              </>
                            )}
                          </button>
                        )}
                        {!streamingMessageId && (
                          <>
                            <button
                              type="button"
                              onClick={() => onRegenerate(msg.id)}
                              title="Regenerate response"
                              className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] text-[#7d889e] hover:text-[#e6ecf5] hover:bg-[#161d29] cursor-pointer"
                            >
                              <RefreshCw className="w-3 h-3" />
                              <span>Regenerate</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => onDeleteMessage(msg.id)}
                              title="Delete message"
                              className="p-1 rounded-md text-[#7d889e] hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </>
                        )}
                      </div>

                      {msg.metrics && (
                        <div className="flex items-center gap-2 text-[10.5px] font-mono text-[#626e85]">
                          {msg.metrics.tokensPerSec ? (
                            <span>
                              {msg.metrics.tokensPerSec.toFixed(1)} tok/s
                            </span>
                          ) : null}
                          {msg.metrics.completionTokens ? (
                            <span>{msg.metrics.completionTokens} tok</span>
                          ) : null}
                          {msg.metrics.ttftMs !== null &&
                          msg.metrics.ttftMs !== undefined ? (
                            <span>
                              {(msg.metrics.ttftMs / 1000).toFixed(2)}s TTFT
                            </span>
                          ) : null}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Floating Scroll to Bottom Button */}
      {showJumpBottom && (
        <button
          type="button"
          onClick={scrollToBottom}
          className="absolute bottom-3 left-1/2 -translate-x-1/2 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#171f2e]/95 hover:bg-[#202b40] border border-[#2c3a54] text-[11px] text-[#cfd8e8] shadow-xl backdrop-blur-xs cursor-pointer"
        >
          <ArrowDown className="w-3 h-3 text-[#f5b038]" />
          <span>Scroll to bottom</span>
        </button>
      )}
    </div>
  );
};
