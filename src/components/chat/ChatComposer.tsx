import React, { useEffect, useRef } from "react";
import { ArrowUp, ImagePlus, Square, X } from "lucide-react";
import type { ChatImageAttachment, ChatParams, LocalModel } from "../../types";

interface ChatComposerProps {
  isActive?: boolean;
  value: string;
  onChange: (value: string) => void;
  images: ChatImageAttachment[];
  onAddImages: (items: ChatImageAttachment[]) => void;
  onRemoveImage: (id: string) => void;
  selectedModel: LocalModel | null;
  params: ChatParams;
  streaming: boolean;
  disabled: boolean;
  onSend: () => void;
  onStop: () => void;
}

function readFilesAsAttachments(files: File[]): Promise<ChatImageAttachment[]> {
  const imageFiles = files.filter((f) => f.type.startsWith("image/"));
  return Promise.all(
    imageFiles.map(
      (file) =>
        new Promise<ChatImageAttachment>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => {
            resolve({
              id: `img_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
              name: file.name || "pasted-image.png",
              mimeType: file.type || "image/png",
              dataUrl: String(reader.result || ""),
            });
          };
          reader.onerror = () => reject(reader.error);
          reader.readAsDataURL(file);
        })
    )
  );
}

export const ChatComposer: React.FC<ChatComposerProps> = ({
  isActive = true,
  value,
  onChange,
  images,
  onAddImages,
  onRemoveImage,
  selectedModel,
  params,
  streaming,
  disabled,
  onSend,
  onStop,
}) => {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    const scrollHeight = el.scrollHeight;
    if (scrollHeight === 0) {
      el.style.height = "";
      el.style.overflowY = "hidden";
      return;
    }
    const nextHeight = Math.min(scrollHeight, 200);
    el.style.height = `${nextHeight}px`;
    el.style.overflowY = scrollHeight > 200 ? "auto" : "hidden";
  }, [value, isActive]);

  const canSend =
    !disabled && !streaming && (value.trim().length > 0 || images.length > 0);
  const isVision = selectedModel?.task === "vision";

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files ?? []);
    if (files.length === 0) return;
    const attached = await readFilesAsAttachments(files).catch(() => []);
    if (attached.length > 0) onAddImages(attached);
    e.target.value = "";
  };

  const handlePaste = async (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items ?? []);
    const files: File[] = [];
    for (const item of items) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length > 0) {
      e.preventDefault();
      const attached = await readFilesAsAttachments(files).catch(() => []);
      if (attached.length > 0) onAddImages(attached);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSend) onSend();
    }
  };

  return (
    <div className="shrink-0 px-4 pb-4 pt-2 bg-gradient-to-t from-[#0b0e14] via-[#0b0e14] to-transparent">
      <div className="max-w-3xl mx-auto">
        <div
          className={`rounded-2xl bg-[#131822] border transition-colors shadow-[0_8px_28px_rgba(0,0,0,0.35)] ${
            disabled
              ? "border-[#1d2534] opacity-75"
              : "border-[#232d40] focus-within:border-[#f5a623]/55"
          }`}
        >
          {/* Image attachment strip */}
          {images.length > 0 && (
            <div className="px-3.5 pt-3 flex flex-wrap gap-2">
              {images.map((img) => (
                <div
                  key={img.id}
                  className="relative group w-16 h-16 rounded-xl overflow-hidden border border-[#2a364d] bg-[#0d111a]"
                >
                  <img
                    src={img.dataUrl}
                    alt={img.name}
                    className="w-full h-full object-cover"
                  />
                  <button
                    type="button"
                    onClick={() => onRemoveImage(img.id)}
                    className="absolute top-1 right-1 w-5 h-5 rounded-full bg-black/80 text-white flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity cursor-pointer"
                    title="Remove image"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Input Area */}
          <div className="flex items-end gap-2 px-3 py-2.5">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={handleFileChange}
            />
            <button
              type="button"
              disabled={disabled || streaming}
              onClick={() => fileInputRef.current?.click()}
              title={
                isVision
                  ? "Attach image (or paste from clipboard)"
                  : "Attach image (requires a vision/multimodal model)"
              }
              className={`p-2 rounded-xl border transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed shrink-0 ${
                isVision
                  ? "bg-[#1a2232] border-[#f5a623]/30 text-[#f5b038] hover:bg-[#222c40]"
                  : "bg-transparent border-transparent text-[#7d889e] hover:text-[#cfd8e8] hover:bg-[#1a2230]"
              }`}
            >
              <ImagePlus className="w-4 h-4" />
            </button>

            <textarea
              ref={textareaRef}
              rows={1}
              value={value}
              disabled={disabled}
              onChange={(e) => onChange(e.target.value)}
              onKeyDown={handleKeyDown}
              onPaste={handlePaste}
              placeholder={
                selectedModel
                  ? `Message ${selectedModel.name}...`
                  : "Select or install a chat model to start..."
              }
              className="flex-1 bg-transparent outline-none resize-none text-[13.5px] leading-relaxed text-[#f3f6fb] placeholder:text-[#636f86] py-1.5 max-h-[200px]"
            />

            {streaming ? (
              <button
                type="button"
                onClick={onStop}
                title="Stop generating"
                className="w-9 h-9 rounded-xl bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-300 flex items-center justify-center transition-colors cursor-pointer shrink-0"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="button"
                disabled={!canSend}
                onClick={onSend}
                title="Send message (Enter)"
                className="w-9 h-9 rounded-xl bg-[#f5a623] hover:bg-[#f7b643] disabled:bg-[#1e2636] disabled:text-[#556078] text-[#0b0e14] flex items-center justify-center transition-colors cursor-pointer disabled:cursor-not-allowed shrink-0"
              >
                <ArrowUp className="w-4 h-4 stroke-[2.5]" />
              </button>
            )}
          </div>
        </div>

        {/* Subtle footer hint */}
        <div className="mt-1.5 px-2 flex items-center justify-between text-[10.5px] text-[#626e85] select-none">
          <div className="flex items-center gap-2 truncate">
            {selectedModel && (
              <>
                <span className="font-mono text-[#7f8ba3] truncate">
                  {selectedModel.id}
                </span>
                {params.temperature !== null &&
                  params.temperature !== undefined && (
                    <>
                      <span>·</span>
                      <span>Temp {params.temperature.toFixed(2)}</span>
                    </>
                  )}
                {params.enableThinking !== undefined &&
                  params.enableThinking !== null && (
                    <>
                      <span>·</span>
                      <span className="text-[#f5b038]/80">
                        {params.enableThinking ? "Thinking on" : "Thinking off"}
                      </span>
                    </>
                  )}
                {params.enableThinking !== false &&
                  params.reasoningEffort && (
                    <>
                      <span>·</span>
                      <span className="text-[#f5b038]/80 capitalize">
                        Effort {params.reasoningEffort}
                      </span>
                    </>
                  )}
                {params.systemPrompt.trim() && (
                  <>
                    <span>·</span>
                    <span className="text-[#f5b038]/80">System prompt active</span>
                  </>
                )}
              </>
            )}
          </div>
          <span className="shrink-0 hidden sm:inline">
            Enter to send · Shift+Enter for newline
          </span>
        </div>
      </div>
    </div>
  );
};
