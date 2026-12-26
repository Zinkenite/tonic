import React, { useMemo, useState } from "react";
import {
  Check,
  MessageSquare,
  Pencil,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import type { ChatConversationSummary } from "../../types";

interface ChatSidebarProps {
  conversations: ChatConversationSummary[];
  activeId: string | null;
  streamingConversationId: string | null;
  onSelect: (id: string) => void;
  onNewChat: () => void;
  onRename: (id: string, title: string) => void;
  onDelete: (summary: ChatConversationSummary) => void;
}

function getDateBucket(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "Older";
  const now = new Date();
  const startOfToday = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate()
  ).getTime();
  const diffDays = Math.floor(
    (startOfToday -
      new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime()) /
      86_400_000
  );
  if (diffDays <= 0) return "Today";
  if (diffDays === 1) return "Yesterday";
  if (diffDays < 7) return "Previous 7 Days";
  return "Older";
}

export const ChatSidebar: React.FC<ChatSidebarProps> = ({
  conversations,
  activeId,
  streamingConversationId,
  onSelect,
  onNewChat,
  onRename,
  onDelete,
}) => {
  const [query, setQuery] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");

  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? conversations.filter(
          (c) =>
            c.title.toLowerCase().includes(q) ||
            (c.modelId?.toLowerCase().includes(q) ?? false)
        )
      : conversations;

    const order = ["Today", "Yesterday", "Previous 7 Days", "Older"];
    const map = new Map<string, ChatConversationSummary[]>();
    for (const label of order) map.set(label, []);
    for (const item of filtered) {
      const bucket = getDateBucket(item.updatedAt);
      map.get(bucket)?.push(item);
    }
    return order
      .map((label) => ({ label, items: map.get(label) ?? [] }))
      .filter((g) => g.items.length > 0);
  }, [conversations, query]);

  const startEditing = (c: ChatConversationSummary) => {
    setEditingId(c.id);
    setEditTitle(c.title);
  };

  const commitEdit = () => {
    if (editingId && editTitle.trim()) {
      onRename(editingId, editTitle.trim());
    }
    setEditingId(null);
  };

  return (
    <aside className="w-[264px] shrink-0 bg-[#0f131b] border-r border-[#1c2332] flex flex-col min-h-0 select-none">
      {/* Top Action + Search */}
      <div className="p-3 space-y-2.5 border-b border-[#1c2332]">
        <button
          type="button"
          onClick={onNewChat}
          className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer shadow-[0_2px_10px_rgba(245,166,35,0.16)]"
          title="Start a new chat (Ctrl+N)"
        >
          <Plus className="w-3.5 h-3.5 stroke-[2.5]" />
          <span>New Chat</span>
        </button>

        <div className="relative">
          <Search className="w-3.5 h-3.5 text-[#687389] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search chats..."
            className="w-full pl-8 pr-7 py-1.5 rounded-lg bg-[#131822] border border-[#20293a] focus:border-[#364869] outline-none text-xs text-[#e6ecf5] placeholder:text-[#616c82]"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="absolute right-2 top-1/2 -translate-y-1/2 text-[#687389] hover:text-[#cfd8e8] cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>

      {/* Conversations List */}
      <div className="flex-1 overflow-y-auto p-2 space-y-4">
        {grouped.length === 0 ? (
          <div className="px-3 py-10 text-center space-y-2">
            <MessageSquare className="w-5 h-5 text-[#49546b] mx-auto" />
            <p className="text-xs text-[#6c778c]">
              {query ? "No matching chats" : "No saved chats yet"}
            </p>
          </div>
        ) : (
          grouped.map((group) => (
            <div key={group.label} className="space-y-1">
              <div className="px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-[#626e85]">
                {group.label}
              </div>
              {group.items.map((c) => {
                const isActive = c.id === activeId;
                const isStreaming = c.id === streamingConversationId;
                const isEditing = editingId === c.id;

                return (
                  <div
                    key={c.id}
                    onClick={() => {
                      if (!isEditing) onSelect(c.id);
                    }}
                    className={`group relative rounded-xl px-2.5 py-2 transition-colors border ${
                      isActive
                        ? "bg-[#171f2e] border-[#28344b] text-[#f3f6fb]"
                        : "bg-transparent border-transparent hover:bg-[#141a26] text-[#a7b2c6] hover:text-[#e6ecf5]"
                    } ${isEditing ? "" : "cursor-pointer"}`}
                  >
                    {isEditing ? (
                      <div
                        className="flex items-center gap-1"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <input
                          autoFocus
                          value={editTitle}
                          onChange={(e) => setEditTitle(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") commitEdit();
                            if (e.key === "Escape") setEditingId(null);
                          }}
                          onBlur={commitEdit}
                          className="flex-1 min-w-0 px-2 py-0.5 rounded bg-[#0d111a] border border-[#f5a623]/50 text-xs text-[#f3f6fb] outline-none"
                        />
                        <button
                          type="button"
                          onMouseDown={(e) => e.preventDefault()}
                          onClick={commitEdit}
                          className="p-1 text-emerald-400 hover:text-emerald-300 cursor-pointer"
                        >
                          <Check className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ) : (
                      <>
                        <div className="flex items-center gap-1.5 pr-11">
                          {isStreaming && (
                            <span
                              className="w-1.5 h-1.5 rounded-full bg-[#f5a623] animate-pulse shrink-0"
                              title="Generating..."
                            />
                          )}
                          <span className="text-xs font-medium truncate">
                            {c.title || "Untitled chat"}
                          </span>
                        </div>
                        <div className="mt-0.5 flex items-center gap-1.5 text-[10px] text-[#687389] pr-11">
                          <span className="truncate font-mono">
                            {c.modelId ?? "No model"}
                          </span>
                          <span>·</span>
                          <span className="shrink-0">{c.messageCount}</span>
                        </div>

                        {/* Hover Actions */}
                        <div
                          className={`absolute right-1.5 top-1/2 -translate-y-1/2 flex items-center gap-0.5 transition-opacity ${
                            isActive
                              ? "opacity-100"
                              : "opacity-0 group-hover:opacity-100"
                          }`}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            type="button"
                            onClick={() => startEditing(c)}
                            title="Rename chat"
                            className="p-1 rounded-md text-[#7d889e] hover:text-[#f3f6fb] hover:bg-[#222c40] cursor-pointer"
                          >
                            <Pencil className="w-3 h-3" />
                          </button>
                          <button
                            type="button"
                            onClick={() => onDelete(c)}
                            title="Delete chat"
                            className="p-1 rounded-md text-[#7d889e] hover:text-rose-400 hover:bg-rose-500/15 cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                );
              })}
            </div>
          ))
        )}
      </div>
    </aside>
  );
};
