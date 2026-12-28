import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Box,
  Check,
  ChevronDown,
  PanelLeft,
  Play,
  Search,
  SlidersHorizontal,
  Square,
  Star,
  Trash2,
} from "lucide-react";
import { api } from "../../api";
import { ConfirmDialog } from "../ConfirmDialog";
import { ChatComposer } from "./ChatComposer";
import { ChatMessageList } from "./ChatMessageList";
import { ChatParamsPanel } from "./ChatParamsPanel";
import { ChatSidebar } from "./ChatSidebar";
import {
  DEFAULT_CHAT_PARAMS,
  formatBytes,
  type ChatConversation,
  type ChatConversationSummary,
  type ChatImageAttachment,
  type ChatMessage,
  type ChatParams,
  type LocalModel,
  type ModelCapabilities,
  type RouterStatus,
} from "../../types";

interface ChatViewProps {
  isActive: boolean;
  localModels: LocalModel[];
  routerStatus: RouterStatus | null;
  requestedModelId: string | null;
  onConsumeRequestedModel: () => void;
  onRefreshRouter: () => Promise<void>;
  onStartRouter: () => Promise<void>;
  onUnloadModel: (modelId: string) => Promise<void>;
  onGoToModels: () => void;
  onGoToBackends: () => void;
  onNotify: (kind: "info" | "error", text: string) => void;
}

function makeId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}_${crypto.randomUUID().replace(/-/g, "")}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function createDraftConversation(
  modelId: string | null,
  params?: ChatParams
): ChatConversation {
  const now = new Date().toISOString();
  return {
    id: makeId("chat"),
    title: "New Chat",
    modelId,
    params: params ? { ...params } : { ...DEFAULT_CHAT_PARAMS },
    messages: [],
    createdAt: now,
    updatedAt: now,
  };
}

function deriveTitle(text: string): string {
  const cleaned = text.replace(/\s+/g, " ").trim();
  if (!cleaned) return "New Chat";
  return cleaned.length > 48 ? `${cleaned.slice(0, 48).trimEnd()}…` : cleaned;
}

export const ChatView: React.FC<ChatViewProps> = ({
  isActive,
  localModels,
  routerStatus,
  requestedModelId,
  onConsumeRequestedModel,
  onRefreshRouter,
  onStartRouter,
  onUnloadModel,
  onGoToModels,
  onGoToBackends,
  onNotify,
}) => {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [paramsOpen, setParamsOpen] = useState(false);

  const [conversations, setConversations] = useState<ChatConversationSummary[]>(
    []
  );
  const [activeConv, setActiveConv] = useState<ChatConversation>(() =>
    createDraftConversation(null)
  );
  const [isPersisted, setIsPersisted] = useState(false);

  const [draftInput, setDraftInput] = useState("");
  const [draftImages, setDraftImages] = useState<ChatImageAttachment[]>([]);

  const [streamingStreamId, setStreamingStreamId] = useState<string | null>(
    null
  );
  const [streamingConvId, setStreamingConvId] = useState<string | null>(null);
  const [streamingMessageId, setStreamingMessageId] = useState<string | null>(
    null
  );
  const [streamStatus, setStreamStatus] = useState<string | null>(null);

  const [modelPickerOpen, setModelPickerOpen] = useState(false);
  const [modelSearch, setModelSearch] = useState("");
  const modelPickerRef = useRef<HTMLDivElement>(null);

  const [deleteTarget, setDeleteTarget] =
    useState<ChatConversationSummary | null>(null);
  const [clearConfirmOpen, setClearConfirmOpen] = useState(false);

  const [modelCapabilities, setModelCapabilities] =
    useState<ModelCapabilities | null>(null);
  const [capabilitiesLoading, setCapabilitiesLoading] = useState(false);

  // Refs to keep background streaming consistent even if user switches active conversation
  const activeConvIdRef = useRef(activeConv.id);
  activeConvIdRef.current = activeConv.id;

  const streamCtxRef = useRef<{
    streamId: string;
    assistantMessageId: string;
    conv: ChatConversation;
  } | null>(null);

  const runningSet = useMemo(
    () => new Set(routerStatus?.runningModelStates?.filter(m => m.state === "ready").map(m => m.id) ?? routerStatus?.runningModels ?? []),
    [routerStatus]
  );

  // Routable chat/vision models (sorted: running -> favorite -> alphabetical)
  const chatModels = useMemo(() => {
    const eligible = localModels.filter(
      (m) => m.routable && (m.task === "chat" || m.task === "vision")
    );
    return eligible.sort((a, b) => {
      const aRun = runningSet.has(a.id) ? 1 : 0;
      const bRun = runningSet.has(b.id) ? 1 : 0;
      if (aRun !== bRun) return bRun - aRun;
      if (a.favorite !== b.favorite) return a.favorite ? -1 : 1;
      return a.name.localeCompare(b.name);
    });
  }, [localModels, runningSet]);

  const defaultModelId = useMemo(
    () => chatModels[0]?.id ?? null,
    [chatModels]
  );

  const selectedModel = useMemo(
    () =>
      chatModels.find((m) => m.id === activeConv.modelId) ??
      localModels.find((m) => m.id === activeConv.modelId) ??
      null,
    [chatModels, localModels, activeConv.modelId]
  );

  const filteredModels = useMemo(() => {
    const q = modelSearch.trim().toLowerCase();
    if (!q) return chatModels;
    return chatModels.filter(
      (m) =>
        m.name.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        (m.quantization?.toLowerCase().includes(q) ?? false)
    );
  }, [chatModels, modelSearch]);

  const refreshConversations = useCallback(async () => {
    try {
      const list = await api.listConversations();
      setConversations(list);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    refreshConversations();
  }, [refreshConversations]);

  // Auto-pick a model for empty draft if none selected yet
  useEffect(() => {
    if (!activeConv.modelId && defaultModelId) {
      setActiveConv((prev) =>
        prev.modelId ? prev : { ...prev, modelId: defaultModelId }
      );
    }
  }, [activeConv.modelId, defaultModelId]);

  // Handle "Chat" click from ModelsView
  useEffect(() => {
    if (!requestedModelId) return;
    if (activeConv.messages.length === 0 && !isPersisted) {
      setActiveConv((prev) => ({ ...prev, modelId: requestedModelId }));
    } else {
      setActiveConv(createDraftConversation(requestedModelId, activeConv.params));
      setIsPersisted(false);
    }
    onConsumeRequestedModel();
  }, [
    requestedModelId,
    activeConv.messages.length,
    activeConv.params,
    isPersisted,
    onConsumeRequestedModel,
  ]);

  // Close model picker on outside click / Escape
  useEffect(() => {
    if (!modelPickerOpen) return;
    const onMouseDown = (e: MouseEvent) => {
      if (
        modelPickerRef.current &&
        !modelPickerRef.current.contains(e.target as Node)
      ) {
        setModelPickerOpen(false);
        setModelSearch("");
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setModelPickerOpen(false);
        setModelSearch("");
      }
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [modelPickerOpen]);

  const persistConversation = useCallback(
    async (conv: ChatConversation) => {
      try {
        await api.saveConversation(conv);
        await refreshConversations();
      } catch (err) {
        onNotify("error", `Failed to save chat: ${err}`);
      }
    },
    [onNotify, refreshConversations]
  );

  // Listen to backend chat-stream events
  useEffect(() => {
    const unlistenPromise = api.onChatStream((ev) => {
      const ctx = streamCtxRef.current;
      if (!ctx || ctx.streamId !== ev.streamId) return;

      if (ev.kind === "status") {
        setStreamStatus(ev.content);
        return;
      }

      const updateAssistant = (
        updater: (msg: ChatMessage) => ChatMessage
      ): ChatConversation => {
        const updatedMessages = ctx.conv.messages.map((m) =>
          m.id === ctx.assistantMessageId ? updater(m) : m
        );
        const updatedConv: ChatConversation = {
          ...ctx.conv,
          messages: updatedMessages,
          updatedAt: new Date().toISOString(),
        };
        ctx.conv = updatedConv;
        if (activeConvIdRef.current === updatedConv.id) {
          setActiveConv(updatedConv);
        }
        return updatedConv;
      };

      if (ev.kind === "delta" && ev.content) {
        setStreamStatus(null);
        updateAssistant((m) => ({
          ...m,
          content: m.content + ev.content,
        }));
      } else if (ev.kind === "reasoning" && ev.content) {
        setStreamStatus("Thinking...");
        updateAssistant((m) => ({
          ...m,
          reasoning: (m.reasoning ?? "") + ev.content,
        }));
      } else if (ev.kind === "done" || ev.kind === "cancelled") {
        const finalConv = updateAssistant((m) => ({
          ...m,
          metrics: ev.metrics ?? m.metrics,
        }));
        streamCtxRef.current = null;
        setStreamingStreamId(null);
        setStreamingConvId(null);
        setStreamingMessageId(null);
        setStreamStatus(null);
        persistConversation(finalConv);
        onRefreshRouter();
      } else if (ev.kind === "error") {
        const finalConv = updateAssistant((m) => ({
          ...m,
          error: ev.error || "Inference failed",
        }));
        streamCtxRef.current = null;
        setStreamingStreamId(null);
        setStreamingConvId(null);
        setStreamingMessageId(null);
        setStreamStatus(null);
        persistConversation(finalConv);
        onRefreshRouter();
      }
    });

    return () => {
      unlistenPromise.then((u) => u());
    };
  }, [onRefreshRouter, persistConversation]);

  const handleNewChat = useCallback(() => {
    const nextModel = activeConv.modelId ?? defaultModelId;
    setActiveConv(createDraftConversation(nextModel, activeConv.params));
    setIsPersisted(false);
    setDraftInput("");
    setDraftImages([]);
  }, [activeConv.modelId, activeConv.params, defaultModelId]);

  // Ctrl+N -> New Chat when Chat tab is active
  useEffect(() => {
    if (!isActive) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n") {
        e.preventDefault();
        handleNewChat();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isActive, handleNewChat]);

  const handleSelectConversation = async (id: string) => {
    if (id === activeConv.id) return;
    // If the clicked conversation is currently streaming in background, show live state
    if (streamCtxRef.current && streamCtxRef.current.conv.id === id) {
      setActiveConv(streamCtxRef.current.conv);
      setIsPersisted(true);
      return;
    }
    try {
      const conv = await api.getConversation(id);
      setActiveConv(conv);
      setIsPersisted(true);
    } catch (err) {
      onNotify("error", String(err));
    }
  };

  const handleRenameConversation = async (id: string, title: string) => {
    try {
      if (id === activeConv.id) {
        const updated = {
          ...activeConv,
          title,
          updatedAt: new Date().toISOString(),
        };
        setActiveConv(updated);
        if (isPersisted) {
          await persistConversation(updated);
        }
      } else {
        const conv = await api.getConversation(id);
        await persistConversation({
          ...conv,
          title,
          updatedAt: new Date().toISOString(),
        });
      }
    } catch (err) {
      onNotify("error", String(err));
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    const targetId = deleteTarget.id;
    try {
      if (streamCtxRef.current?.conv.id === targetId && streamingStreamId) {
        await api.chatStreamCancel(streamingStreamId).catch(() => {});
        streamCtxRef.current = null;
        setStreamingStreamId(null);
        setStreamingConvId(null);
        setStreamingMessageId(null);
        setStreamStatus(null);
      }
      await api.deleteConversation(targetId);
      await refreshConversations();
      if (activeConv.id === targetId) {
        handleNewChat();
      }
    } catch (err) {
      onNotify("error", String(err));
    } finally {
      setDeleteTarget(null);
    }
  };

  const launchStream = useCallback(
    async (convWithHistory: ChatConversation, modelId: string) => {
      if (streamCtxRef.current) {
        onNotify("info", "Wait for the current response or stop it first.");
        return;
      }

      const streamId = makeId("stream");
      const assistantMessage: ChatMessage = {
        id: makeId("msg"),
        role: "assistant",
        content: "",
        reasoning: null,
        images: [],
        createdAt: new Date().toISOString(),
        modelId,
        metrics: null,
        error: null,
      };

      const updatedConv: ChatConversation = {
        ...convWithHistory,
        modelId,
        messages: [...convWithHistory.messages, assistantMessage],
        updatedAt: new Date().toISOString(),
      };

      streamCtxRef.current = {
        streamId,
        assistantMessageId: assistantMessage.id,
        conv: updatedConv,
      };

      setActiveConv(updatedConv);
      setIsPersisted(true);
      setStreamingStreamId(streamId);
      setStreamingConvId(updatedConv.id);
      setStreamingMessageId(assistantMessage.id);
      setStreamStatus("Sending...");

      // Persist immediately so user message is safe on disk
      persistConversation(updatedConv);

      try {
        await api.chatStreamStart({
          streamId,
          modelId,
          messages: convWithHistory.messages,
          params: updatedConv.params,
        });
      } catch (err) {
        const failedConv: ChatConversation = {
          ...updatedConv,
          messages: updatedConv.messages.map((m) =>
            m.id === assistantMessage.id ? { ...m, error: String(err) } : m
          ),
        };
        streamCtxRef.current = null;
        setStreamingStreamId(null);
        setStreamingConvId(null);
        setStreamingMessageId(null);
        setStreamStatus(null);
        setActiveConv(failedConv);
        persistConversation(failedConv);
      }
    },
    [onNotify, persistConversation]
  );

  const handleSend = useCallback(
    async (overridePrompt?: string) => {
      const content = (overridePrompt ?? draftInput).trim();
      const imagesToSend = overridePrompt ? [] : draftImages;
      if (!content && imagesToSend.length === 0) return;

      const modelId = activeConv.modelId ?? defaultModelId;
      if (!modelId) {
        onNotify(
          "error",
          "No routable chat model selected. Install a model and backend first."
        );
        return;
      }

      const userMessage: ChatMessage = {
        id: makeId("msg"),
        role: "user",
        content,
        reasoning: null,
        images: imagesToSend,
        createdAt: new Date().toISOString(),
        modelId: null,
        metrics: null,
        error: null,
      };

      const isFirstMessage = activeConv.messages.length === 0;
      const nextConv: ChatConversation = {
        ...activeConv,
        title:
          isFirstMessage || activeConv.title === "New Chat"
            ? deriveTitle(content || "Image chat")
            : activeConv.title,
        modelId,
        messages: [...activeConv.messages, userMessage],
        updatedAt: new Date().toISOString(),
      };

      if (!overridePrompt) {
        setDraftInput("");
        setDraftImages([]);
      }

      await launchStream(nextConv, modelId);
    },
    [
      activeConv,
      defaultModelId,
      draftImages,
      draftInput,
      launchStream,
      onNotify,
    ]
  );

  const handleStop = useCallback(async () => {
    if (!streamingStreamId) return;
    await api.chatStreamCancel(streamingStreamId).catch(() => {});
  }, [streamingStreamId]);

  const handleRegenerate = useCallback(
    async (assistantMessageId: string) => {
      const idx = activeConv.messages.findIndex(
        (m) => m.id === assistantMessageId
      );
      if (idx === -1) return;
      const modelId = activeConv.modelId ?? defaultModelId;
      if (!modelId) return;

      const trimmed: ChatConversation = {
        ...activeConv,
        messages: activeConv.messages.slice(0, idx),
        updatedAt: new Date().toISOString(),
      };
      await launchStream(trimmed, modelId);
    },
    [activeConv, defaultModelId, launchStream]
  );

  const handleEditAndResend = useCallback(
    async (messageId: string, newContent: string) => {
      const idx = activeConv.messages.findIndex((m) => m.id === messageId);
      if (idx === -1) return;
      const modelId = activeConv.modelId ?? defaultModelId;
      if (!modelId) return;

      const updatedMsg: ChatMessage = {
        ...activeConv.messages[idx],
        content: newContent,
      };
      const nextConv: ChatConversation = {
        ...activeConv,
        title: idx === 0 ? deriveTitle(newContent) : activeConv.title,
        messages: [...activeConv.messages.slice(0, idx), updatedMsg],
        updatedAt: new Date().toISOString(),
      };
      await launchStream(nextConv, modelId);
    },
    [activeConv, defaultModelId, launchStream]
  );

  const handleDeleteMessage = useCallback(
    async (messageId: string) => {
      const nextConv: ChatConversation = {
        ...activeConv,
        messages: activeConv.messages.filter((m) => m.id !== messageId),
        updatedAt: new Date().toISOString(),
      };
      setActiveConv(nextConv);
      if (isPersisted) {
        await persistConversation(nextConv);
      }
    },
    [activeConv, isPersisted, persistConversation]
  );

  const handleUpdateParams = (nextParams: ChatParams) => {
    const nextConv: ChatConversation = {
      ...activeConv,
      params: nextParams,
      updatedAt: new Date().toISOString(),
    };
    setActiveConv(nextConv);
    if (isPersisted) {
      persistConversation(nextConv);
    }
  };

  const handleSelectModel = (modelId: string) => {
    const nextConv: ChatConversation = {
      ...activeConv,
      modelId,
      updatedAt: new Date().toISOString(),
    };
    setActiveConv(nextConv);
    setModelPickerOpen(false);
    setModelSearch("");
    if (isPersisted) {
      persistConversation(nextConv);
    }
  };

  const handleClearMessages = async () => {
    setClearConfirmOpen(false);
    const nextConv: ChatConversation = {
      ...activeConv,
      title: "New Chat",
      messages: [],
      updatedAt: new Date().toISOString(),
    };
    setActiveConv(nextConv);
    if (isPersisted) {
      await persistConversation(nextConv);
    }
  };

  const isStreamingActiveConv = streamingConvId === activeConv.id;
  const isSelectedRunning = selectedModel
    ? runningSet.has(selectedModel.id)
    : false;

  // Fetch model capabilities (GGUF offline header or live /props when loaded)
  useEffect(() => {
    const modelId = activeConv.modelId;
    if (!modelId) {
      setModelCapabilities(null);
      return;
    }
    let cancelled = false;
    setCapabilitiesLoading(true);
    api
      .getModelCapabilities(modelId)
      .then((caps) => {
        if (!cancelled) setModelCapabilities(caps);
      })
      .catch(() => {
        if (!cancelled) setModelCapabilities(null);
      })
      .finally(() => {
        if (!cancelled) setCapabilitiesLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeConv.modelId, isSelectedRunning]);

  const hasCustomParams =
    activeConv.params.systemPrompt.trim().length > 0 ||
    activeConv.params.temperature !== null ||
    activeConv.params.topP !== null ||
    (activeConv.params.minP ?? null) !== null ||
    (activeConv.params.topK ?? null) !== null ||
    (activeConv.params.repeatPenalty ?? null) !== null ||
    (activeConv.params.presencePenalty ?? null) !== null ||
    activeConv.params.maxTokens !== null ||
    activeConv.params.seed !== null ||
    (activeConv.params.enableThinking ?? null) !== null ||
    (activeConv.params.reasoningEffort ?? null) !== null ||
    (activeConv.params.reasoningBudgetTokens ?? null) !== null;

  return (
    <div className="h-full w-full flex min-h-0 bg-[#0b0e14]">
      {/* Left Conversations Sidebar */}
      {sidebarOpen && (
        <ChatSidebar
          conversations={conversations}
          activeId={isPersisted ? activeConv.id : null}
          streamingConversationId={streamingConvId}
          onSelect={handleSelectConversation}
          onNewChat={handleNewChat}
          onRename={handleRenameConversation}
          onDelete={setDeleteTarget}
        />
      )}

      {/* Main Chat Column */}
      <div className="flex-1 flex flex-col min-w-0 min-h-0">
        {/* Compact Chat Header */}
        <div className="h-[52px] shrink-0 px-4 border-b border-[#1c2332] bg-[#0d111a]/85 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              title={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
              className={`p-1.5 rounded-lg border transition-colors cursor-pointer ${
                sidebarOpen
                  ? "bg-[#151c29] border-[#253044] text-[#cfd8e8]"
                  : "bg-transparent border-transparent text-[#808ba0] hover:text-[#e6ecf5] hover:bg-[#161d29]"
              }`}
            >
              <PanelLeft className="w-4 h-4" />
            </button>

            {/* Model Picker Dropdown */}
            <div ref={modelPickerRef} className="relative min-w-0">
              <button
                type="button"
                onClick={() => setModelPickerOpen((v) => !v)}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#131822] hover:bg-[#171f2d] border transition-colors cursor-pointer max-w-[360px] ${
                  modelPickerOpen
                    ? "border-[#f5a623]/50 text-[#f3f6fb]"
                    : "border-[#222c3e] text-[#e6ecf5]"
                }`}
              >
                <span
                  className={`w-2 h-2 rounded-full shrink-0 ${
                    isSelectedRunning
                      ? "bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.7)]"
                      : selectedModel
                        ? "bg-[#556178]"
                        : "bg-amber-400/70"
                  }`}
                />
                <span className="text-xs font-medium truncate">
                  {selectedModel
                    ? selectedModel.name
                    : chatModels.length === 0
                      ? "No chat models ready"
                      : "Select a model..."}
                </span>
                {selectedModel?.quantization && (
                  <span className="px-1.5 py-0.5 rounded bg-[#1b2434] text-[10px] font-mono text-[#9aa4b8] shrink-0">
                    {selectedModel.quantization}
                  </span>
                )}
                <ChevronDown
                  className={`w-3.5 h-3.5 text-[#7d889e] shrink-0 transition-transform ${
                    modelPickerOpen ? "rotate-180" : ""
                  }`}
                />
              </button>

              {modelPickerOpen && (
                <div className="absolute left-0 mt-1.5 w-[340px] max-w-[80vw] rounded-xl bg-[#121824] border border-[#263248] shadow-[0_16px_40px_rgba(0,0,0,0.7)] z-40 overflow-hidden">
                  {chatModels.length > 5 && (
                    <div className="p-2 border-b border-[#1d2638]">
                      <div className="relative">
                        <Search className="w-3.5 h-3.5 text-[#687389] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                        <input
                          autoFocus
                          type="text"
                          value={modelSearch}
                          onChange={(e) => setModelSearch(e.target.value)}
                          placeholder="Filter chat models..."
                          className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-[#0d111a] border border-[#222c3e] focus:border-[#3a4d70] outline-none text-xs text-[#e6ecf5] placeholder:text-[#616c82]"
                        />
                      </div>
                    </div>
                  )}

                  <div className="max-h-72 overflow-y-auto py-1">
                    {filteredModels.length === 0 ? (
                      <div className="px-4 py-6 text-center space-y-2">
                        <p className="text-xs text-[#808ba0]">
                          {chatModels.length === 0
                            ? "No routable chat models found."
                            : "No models match your search."}
                        </p>
                        {chatModels.length === 0 && (
                          <button
                            type="button"
                            onClick={() => {
                              setModelPickerOpen(false);
                              onGoToModels();
                            }}
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#f5a623] text-[#0b0e14] text-xs font-semibold cursor-pointer"
                          >
                            <Box className="w-3.5 h-3.5" />
                            <span>Browse Models</span>
                          </button>
                        )}
                      </div>
                    ) : (
                      filteredModels.map((m) => {
                        const isSelected = m.id === activeConv.modelId;
                        const isRunning = runningSet.has(m.id);
                        return (
                          <button
                            key={m.id}
                            type="button"
                            onClick={() => handleSelectModel(m.id)}
                            className={`w-full flex items-center justify-between gap-2.5 px-3 py-2 text-left transition-colors cursor-pointer ${
                              isSelected
                                ? "bg-[#1a2334] text-[#f3f6fb]"
                                : "text-[#a7b2c6] hover:bg-[#161f2f] hover:text-[#f3f6fb]"
                            }`}
                          >
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center gap-1.5">
                                <span
                                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                                    isRunning
                                      ? "bg-emerald-400"
                                      : "bg-[#434f66]"
                                  }`}
                                />
                                <span className="text-xs font-medium truncate">
                                  {m.name}
                                </span>
                                {m.favorite && (
                                  <Star className="w-3 h-3 text-[#f5b038] fill-[#f5b038] shrink-0" />
                                )}
                              </div>
                              <div className="mt-0.5 pl-3 flex items-center gap-1.5 text-[10px] text-[#6d7890] font-mono">
                                <span>{m.quantization ?? m.format}</span>
                                <span>·</span>
                                <span>{formatBytes(m.sizeBytes)}</span>
                                {m.task === "vision" && (
                                  <>
                                    <span>·</span>
                                    <span className="text-sky-400">vision</span>
                                  </>
                                )}
                                {isRunning && (
                                  <>
                                    <span>·</span>
                                    <span className="text-emerald-400">
                                      loaded
                                    </span>
                                  </>
                                )}
                              </div>
                            </div>
                            {isSelected && (
                              <Check className="w-3.5 h-3.5 text-[#f5b038] shrink-0" />
                            )}
                          </button>
                        );
                      })
                    )}
                  </div>

                  <div className="px-3 py-2 border-t border-[#1d2638] bg-[#0f141e] flex items-center justify-between">
                    <span className="text-[10.5px] text-[#6c778c]">
                      {chatModels.length} routable model
                      {chatModels.length === 1 ? "" : "s"}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setModelPickerOpen(false);
                        onGoToModels();
                      }}
                      className="text-[11px] text-[#f5b038] hover:underline cursor-pointer"
                    >
                      Manage models
                    </button>
                  </div>
                </div>
              )}
            </div>

            {selectedModel && isSelectedRunning && (
              <button
                type="button"
                onClick={() => onUnloadModel(selectedModel.id)}
                title="Unload model from VRAM"
                className="hidden sm:inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#151c29] hover:bg-rose-500/15 border border-[#222c3e] hover:border-rose-500/30 text-[11px] text-[#9aa4b8] hover:text-rose-200 transition-colors cursor-pointer"
              >
                <Square className="w-2.5 h-2.5 fill-current" />
                <span>Unload</span>
              </button>
            )}
          </div>

          {/* Right Header Controls */}
          <div className="flex items-center gap-1.5 shrink-0">
            {routerStatus && !routerStatus.running && selectedModel && (
              <button
                type="button"
                onClick={onStartRouter}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#261e12] hover:bg-[#332716] border border-[#f5a623]/35 text-[11px] font-medium text-[#f5b038] transition-colors cursor-pointer"
                title="Router is stopped (sending a message will also auto-start it)"
              >
                <Play className="w-2.5 h-2.5 fill-current" />
                <span>Start Router</span>
              </button>
            )}

            {activeConv.messages.length > 0 && !isStreamingActiveConv && (
              <button
                type="button"
                onClick={() => setClearConfirmOpen(true)}
                title="Clear messages in this chat"
                className="p-1.5 rounded-lg text-[#7d889e] hover:text-rose-400 hover:bg-rose-500/10 transition-colors cursor-pointer"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            )}

            <button
              type="button"
              onClick={() => setParamsOpen((v) => !v)}
              title="Chat parameters & system prompt"
              className={`relative flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition-colors cursor-pointer ${
                paramsOpen
                  ? "bg-[#261e12] border-[#f5a623]/40 text-[#f5b038]"
                  : "bg-[#131822] border-[#222c3e] text-[#9aa4b8] hover:text-[#e6ecf5] hover:bg-[#18202e]"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Params</span>
              {hasCustomParams && (
                <span className="w-1.5 h-1.5 rounded-full bg-[#f5a623]" />
              )}
            </button>
          </div>
        </div>

        {/* Messages Thread */}
        <ChatMessageList
          messages={activeConv.messages}
          streamingMessageId={isStreamingActiveConv ? streamingMessageId : null}
          streamStatus={isStreamingActiveConv ? streamStatus : null}
          selectedModel={selectedModel}
          hasAnyModels={localModels.length > 0}
          onSelectStarter={(prompt) => handleSend(prompt)}
          onEditAndResend={handleEditAndResend}
          onRegenerate={handleRegenerate}
          onDeleteMessage={handleDeleteMessage}
          onGoToModels={onGoToModels}
          onGoToBackends={onGoToBackends}
        />

        {/* Bottom Composer */}
        <ChatComposer
          isActive={isActive}
          value={draftInput}
          onChange={setDraftInput}
          images={draftImages}
          onAddImages={(items) => setDraftImages((prev) => [...prev, ...items])}
          onRemoveImage={(id) =>
            setDraftImages((prev) => prev.filter((i) => i.id !== id))
          }
          selectedModel={selectedModel}
          params={activeConv.params}
          streaming={Boolean(streamingStreamId)}
          disabled={!selectedModel}
          onSend={() => handleSend()}
          onStop={handleStop}
        />
      </div>

      {/* Right Parameters Drawer */}
      {paramsOpen && (
        <ChatParamsPanel
          params={activeConv.params}
          selectedModel={selectedModel}
          capabilities={modelCapabilities}
          capabilitiesLoading={capabilitiesLoading}
          onChange={handleUpdateParams}
          onClose={() => setParamsOpen(false)}
        />
      )}

      {/* Delete Chat Confirm */}
      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete conversation?"
        description={
          <>
            Permanently remove{" "}
            <span className="text-[#f3f6fb] font-medium">
              {deleteTarget?.title || "this chat"}
            </span>
            ? This cannot be undone.
          </>
        }
        confirmLabel="Delete"
        destructive
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />

      {/* Clear Messages Confirm */}
      <ConfirmDialog
        open={clearConfirmOpen}
        title="Clear messages?"
        description="Remove all messages in this conversation while keeping your model and parameter settings?"
        confirmLabel="Clear"
        destructive
        onConfirm={handleClearMessages}
        onCancel={() => setClearConfirmOpen(false)}
      />
    </div>
  );
};
