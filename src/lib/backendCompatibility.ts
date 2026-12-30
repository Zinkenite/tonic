import { isRustingStrataSupportedArch } from "./advisor/memory.ts";
import type { LocalModel } from "../types.ts";

export interface BackendOption {
  id: string;
  name: string;
  variants: string[];
  isCustom?: boolean;
  supportedExtensions?: string[];
}

export interface CompatibleBackendSelectOption {
  value: string;
  label: string;
  hint?: string;
}

const DIFFUSION_GGUF_ARCHS = new Set([
  "flux",
  "flux2",
  "sd1",
  "sd2",
  "sd3",
  "sdxl",
  "wan",
  "chroma",
  "lumina",
  "lumina2",
  "ltxv",
  "hunyuan_video",
  "qwen_image",
  "z_image",
  "cosmos",
  "auraflow",
  "hidream",
]);

function normalizeExt(raw: string): string {
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed) return "";
  return trimmed.startsWith(".") ? trimmed : `.${trimmed}`;
}

function matchesCustomExtensions(
  model: Pick<LocalModel, "format" | "filePath">,
  supportedExtensions?: string[],
): boolean {
  const exts = (supportedExtensions ?? []).map(normalizeExt).filter(Boolean);
  if (exts.length === 0) return true;
  if (model.format === "ONNX (Sherpa)") {
    return exts.includes(".onnx");
  }
  if (model.format === "Safetensors (audio.cpp)") {
    return exts.includes(".safetensors");
  }
  if (model.format === "Basalt") {
    return exts.includes(".basalt");
  }
  const lowerPath = model.filePath.toLowerCase();
  return exts.some((ext) => lowerPath.endsWith(ext));
}

export function isBackendCompatibleWithModel(
  model: Pick<
    LocalModel,
    | "format"
    | "filePath"
    | "task"
    | "detectedAudioFamily"
    | "ggufMeta"
  >,
  backend: Pick<BackendOption, "id" | "isCustom" | "supportedExtensions">,
): boolean {
  if (backend.isCustom) {
    return matchesCustomExtensions(model, backend.supportedExtensions);
  }

  const format = model.format;
  const arch = model.ggufMeta?.architecture?.trim().toLowerCase() ?? null;
  const isAudioCppGguf =
    format === "GGUF" &&
    (Boolean(model.detectedAudioFamily?.trim()) ||
      Boolean(model.ggufMeta?.audiocppFamily?.trim()) ||
      arch === "audiocpp");
  const isDiffusionGguf =
    format === "GGUF" &&
    !isAudioCppGguf &&
    ((arch !== null && DIFFUSION_GGUF_ARCHS.has(arch)) ||
      (model.task === "image" && model.ggufMeta?.contextLength == null));
  const isKnownLlmGguf =
    format === "GGUF" &&
    !isAudioCppGguf &&
    !isDiffusionGguf &&
    (arch !== null ||
      model.ggufMeta?.contextLength != null ||
      model.ggufMeta?.blockCount != null ||
      model.ggufMeta?.kvBytesPerTokenF16 != null);

  switch (backend.id) {
    case "whisper.cpp":
      return format === "GGML";
    case "sherpa-onnx":
      return format === "ONNX (Sherpa)";
    case "audio.cpp":
      if (format === "Safetensors (audio.cpp)") return true;
      if (format !== "GGUF") return false;
      if (isAudioCppGguf) return true;
      return !isKnownLlmGguf && !isDiffusionGguf;
    case "stable-diffusion.cpp":
      if (format !== "GGUF") return false;
      if (isDiffusionGguf) return true;
      return !isAudioCppGguf && !isKnownLlmGguf;
    case "llama.cpp":
      return format === "GGUF" && !isAudioCppGguf && !isDiffusionGguf;
    case "rustingstrata":
      if (format !== "GGUF" || isAudioCppGguf || isDiffusionGguf) return false;
      if (model.task === "embed") return false;
      return isRustingStrataSupportedArch(model.ggufMeta?.architecture) !== false;
    case "basalt-ampere":
      return format === "Basalt";
    default:
      return true;
  }
}

export function getCompatibleBackendSelectOptions(
  model: Pick<
    LocalModel,
    | "format"
    | "filePath"
    | "task"
    | "detectedAudioFamily"
    | "ggufMeta"
  >,
  availableBackendOptions: BackendOption[],
  selectedBackendId: string,
): CompatibleBackendSelectOption[] {
  const compatible: CompatibleBackendSelectOption[] = availableBackendOptions
    .filter((b) => isBackendCompatibleWithModel(model, b))
    .map((b) => ({
      value: b.id,
      label: b.name,
    }));

  if (
    selectedBackendId &&
    !compatible.some((opt) => opt.value === selectedBackendId)
  ) {
    const existing = availableBackendOptions.find(
      (b) => b.id === selectedBackendId,
    );
    compatible.unshift({
      value: selectedBackendId,
      label: existing?.name ?? selectedBackendId,
      hint: "Not compatible with this model",
    });
  }

  return compatible;
}
