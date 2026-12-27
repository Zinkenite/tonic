import React, { useEffect, useMemo, useRef, useState } from "react";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  Check,
  Copy,
  Download,
  FileAudio,
  Loader2,
  Mic,
  Pause,
  Play,
  Volume2,
  X,
} from "lucide-react";
import { api } from "../../api";
import { Select } from "../Select";
import {
  formatBytes,
  type AudioModelLiveInfo,
  type LocalModel,
} from "../../types";

export const QWEN3_CUSTOM_VOICES: { value: string; label: string }[] = [
  { value: "Vivian", label: "Vivian (ZH / EN)" },
  { value: "Ryan", label: "Ryan (EN)" },
  { value: "Serena", label: "Serena (ZH / EN)" },
  { value: "Dylan", label: "Dylan (ZH)" },
  { value: "Eric", label: "Eric (ZH)" },
  { value: "Aiden", label: "Aiden (EN)" },
  { value: "Sohee", label: "Sohee (KO)" },
  { value: "Ono_Anna", label: "Ono Anna (JA)" },
  { value: "Uncle_Fu", label: "Uncle Fu (ZH)" },
];

export const KOKORO_VOICES: { value: string; label: string }[] = [
  { value: "af_heart", label: "af_heart (US Female)" },
  { value: "af_bella", label: "af_bella (US Female)" },
  { value: "am_michael", label: "am_michael (US Male)" },
  { value: "am_adam", label: "am_adam (US Male)" },
  { value: "bf_emma", label: "bf_emma (UK Female)" },
  { value: "bm_george", label: "bm_george (UK Male)" },
];

export const AUDIO_LANGUAGES: { value: string; label: string }[] = [
  { value: "", label: "Auto" },
  { value: "en", label: "en (English)" },
  { value: "zh", label: "zh (Chinese)" },
  { value: "ja", label: "ja (Japanese)" },
  { value: "ko", label: "ko (Korean)" },
  { value: "de", label: "de (German)" },
  { value: "fr", label: "fr (French)" },
  { value: "es", label: "es (Spanish)" },
  { value: "it", label: "it (Italian)" },
  { value: "pt", label: "pt (Portuguese)" },
  { value: "ru", label: "ru (Russian)" },
];

const LANG_LABELS: Record<string, string> = {
  en: "English",
  "en-us": "English (US)",
  "en-gb": "English (UK)",
  zh: "Chinese",
  ja: "Japanese",
  ko: "Korean",
  de: "German",
  fr: "French",
  "fr-fr": "French",
  es: "Spanish",
  it: "Italian",
  pt: "Portuguese",
  "pt-br": "Portuguese (BR)",
  ru: "Russian",
  hi: "Hindi",
  ar: "Arabic",
};

function formatLanguageOption(code: string): { value: string; label: string } {
  const lower = code.toLowerCase();
  const pretty = LANG_LABELS[lower];
  return { value: code, label: pretty ? `${code} (${pretty})` : code };
}

export interface AudioTestContract {
  mode: "tts" | "stt" | "unsupported";
  supportsVoiceId: boolean;
  supportsLanguage: boolean;
  languages: { value: string; label: string }[];
  supportsInstruct: boolean;
  supportsVoiceRef: boolean;
  supportsReferenceText: boolean;
  requiresReferenceText: boolean;
}

const KNOWN_TTS_FAMILIES = new Set([
  "qwen3_tts",
  "kokoro_tts",
  "pocket_tts",
  "chatterbox",
  "chatterbox_turbo",
  "cosyvoice",
  "cosyvoice3",
  "irodori_tts",
  "irodori_tts_v5",
  "index_tts2",
  "indextts",
  "voxcpm1",
  "voxcpm2",
  "voxcpm",
  "f5_tts",
  "chotu_tts",
  "breeze_tts",
  "breezetts",
  "vibevoice",
  "zonos2",
  "zonos3",
  "fish_audio",
  "soprano_tts",
  "supertonic",
  "neutts",
  "outetts",
  "voxtral_tts",
  "moss_tts_local",
  "kitten_tts",
  "longcat_audiodit2",
  "xtts_v2",
]);

const KNOWN_STT_FAMILIES = new Set(["qwen3_asr", "vibevoice_asr"]);

const FALLBACK_CLONE_FAMILIES = new Set([
  "chatterbox",
  "chatterbox_turbo",
  "pocket_tts",
  "cosyvoice",
  "cosyvoice3",
  "index_tts2",
  "indextts",
  "f5_tts",
  "fish_audio",
  "xtts_v2",
]);

export function resolveAudioTestContract(
  model: LocalModel,
  effectiveFamily: string | null,
  effectiveAudioTask: string,
  liveInfo: AudioModelLiveInfo | null,
): AudioTestContract {
  const empty: AudioTestContract = {
    mode: "unsupported",
    supportsVoiceId: false,
    supportsLanguage: false,
    languages: AUDIO_LANGUAGES,
    supportsInstruct: false,
    supportsVoiceRef: false,
    supportsReferenceText: false,
    requiresReferenceText: false,
  };

  if (model.backendId === "whisper.cpp" || model.backendId === "sherpa-onnx") {
    return { ...empty, mode: "stt", supportsLanguage: true };
  }

  if (model.backendId !== "audio.cpp") {
    return empty;
  }

  const family = (effectiveFamily ?? "").toLowerCase();
  const variant = (model.detectedAudioVariant ?? "").toLowerCase();
  const spec = model.ggufMeta?.audiocppSpec ?? null;

  let mode: "tts" | "stt" | "unsupported" = "unsupported";
  if (spec && spec.tasks.length > 0) {
    const hasTts = spec.tasks.some((t) =>
      ["tts", "clone", "clon", "design"].includes(t),
    );
    const hasAsr = spec.tasks.some((t) =>
      ["asr", "stt", "transcribe"].includes(t),
    );
    if (effectiveAudioTask === "asr" && hasAsr) {
      mode = "stt";
    } else if (hasTts) {
      mode = "tts";
    } else if (hasAsr) {
      mode = "stt";
    }
  } else if (KNOWN_STT_FAMILIES.has(family) || effectiveAudioTask === "asr") {
    mode = "stt";
  } else if (KNOWN_TTS_FAMILIES.has(family)) {
    mode = "tts";
  }

  if (mode !== "tts") {
    const rawLangs =
      liveInfo && liveInfo.languages.length > 0
        ? liveInfo.languages
        : (spec?.languages ?? []);
    return {
      ...empty,
      mode,
      supportsLanguage: mode === "stt",
      languages:
        rawLangs.length > 0
          ? [{ value: "", label: "Auto" }, ...rawLangs.map(formatLanguageOption)]
          : AUDIO_LANGUAGES,
    };
  }

  const reqOpts = new Set([
    ...(spec?.requestOptions ?? []),
    ...(liveInfo?.requestOptions ?? []),
  ]);
  const reqRequired = new Set([
    ...(spec?.requiredOptions ?? []),
    ...(liveInfo?.requiredOptions ?? []),
  ]);
  const caps = new Set(spec?.capabilities ?? []);
  const hasSpecOrLive = Boolean(spec) || Boolean(liveInfo?.loaded);

  const isCustomVoice = variant === "custom_voice";
  const isBaseClone = variant === "base";
  const isVoiceDesign = variant === "voice_design";

  const supportsVoiceId =
    !isBaseClone &&
    !isVoiceDesign &&
    (hasSpecOrLive
      ? reqOpts.has("voice_id") ||
        caps.has("built_in_voices") ||
        Boolean(liveInfo?.supportsVoiceId)
      : family === "qwen3_tts" || family === "kokoro_tts");

  const supportsLanguage = hasSpecOrLive
    ? reqOpts.has("language") || Boolean(liveInfo?.supportsLanguage)
    : family === "qwen3_tts" ||
      family === "kokoro_tts" ||
      family === "index_tts2" ||
      family === "xtts_v2";

  const supportsInstruct = hasSpecOrLive
    ? reqOpts.has("instruct") ||
      caps.has("style_control") ||
      caps.has("voice_design") ||
      Boolean(liveInfo?.supportsInstruct)
    : family === "qwen3_tts" ||
      family === "breeze_tts" ||
      family === "breezetts" ||
      family === "cosyvoice3" ||
      family === "cosyvoice";

  const supportsVoiceRef =
    !isCustomVoice &&
    !isVoiceDesign &&
    (isBaseClone ||
      (hasSpecOrLive
        ? caps.has("speaker_reference") || Boolean(liveInfo?.supportsVoiceRef)
        : FALLBACK_CLONE_FAMILIES.has(family)));

  const requiresReferenceText =
    supportsVoiceRef &&
    (reqRequired.has("reference_text") || (!hasSpecOrLive && family === "f5_tts"));

  const supportsReferenceText =
    supportsVoiceRef &&
    (requiresReferenceText ||
      reqOpts.has("reference_text") ||
      (!hasSpecOrLive &&
        (family === "qwen3_tts" ||
          family === "cosyvoice3" ||
          family === "cosyvoice" ||
          family === "fish_audio")));

  const rawLangs =
    liveInfo && liveInfo.languages.length > 0
      ? liveInfo.languages
      : (spec?.languages ?? []);
  const languages =
    rawLangs.length > 0
      ? [{ value: "", label: "Auto" }, ...rawLangs.map(formatLanguageOption)]
      : AUDIO_LANGUAGES;

  return {
    mode: "tts",
    supportsVoiceId,
    supportsLanguage,
    languages,
    supportsInstruct,
    supportsVoiceRef,
    supportsReferenceText,
    requiresReferenceText,
  };
}

export function getPresetVoicesForModel(
  family: string | null | undefined,
  variant: string | null | undefined,
): { value: string; label: string }[] {
  const fl = (family ?? "").toLowerCase();
  if (fl === "qwen3_tts") {
    if (variant === "base" || variant === "voice_design") return [];
    return QWEN3_CUSTOM_VOICES;
  }
  if (fl === "kokoro_tts") return KOKORO_VOICES;
  return [];
}

function formatAudioClock(secs: number): string {
  if (!Number.isFinite(secs) || secs < 0) return "0:00";
  const m = Math.floor(secs / 60);
  const s = Math.floor(secs % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function base64ToBlobUrl(b64: string, mimeType: string): string {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  const blob = new Blob([bytes], { type: mimeType });
  return URL.createObjectURL(blob);
}

interface ModelAudioTestTabProps {
  model: LocalModel;
  isRunning: boolean;
  effectiveFamily: string | null;
  effectiveAudioTask: string;
  onGoToBackends: () => void;
  onGoToConfig: () => void;
}

export const ModelAudioTestTab: React.FC<ModelAudioTestTabProps> = ({
  model,
  isRunning,
  effectiveFamily,
  effectiveAudioTask,
  onGoToBackends,
  onGoToConfig,
}) => {
  const [liveInfo, setLiveInfo] = useState<AudioModelLiveInfo | null>(null);
  const contract = useMemo(
    () =>
      resolveAudioTestContract(
        model,
        effectiveFamily,
        effectiveAudioTask,
        liveInfo,
      ),
    [model, effectiveFamily, effectiveAudioTask, liveInfo],
  );
  const isStt = contract.mode === "stt";

  // TTS state
  const [text, setText] = useState(
    "Hello! This speech is generated locally through Tonic.",
  );
  const [voice, setVoice] = useState<string>(model.audiocpp?.voiceId ?? "");
  const [customVoice, setCustomVoice] = useState("");
  const [language, setLanguage] = useState<string>(
    model.audiocpp?.language ?? "",
  );
  const [instruct, setInstruct] = useState<string>(
    model.audiocpp?.instruct ?? "",
  );
  const [voiceRef, setVoiceRef] = useState<string>(
    model.audiocpp?.voiceRef ?? "",
  );
  const [referenceText, setReferenceText] = useState<string>(
    model.audiocpp?.referenceText ?? "",
  );

  // Speech result + custom player state
  const [audioBase64, setAudioBase64] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [audioMeta, setAudioMeta] = useState<{
    latencyMs: number;
    sizeBytes: number;
    mimeType: string;
  } | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [savedPath, setSavedPath] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  // STT state
  const [sttFilePath, setSttFilePath] = useState("");
  const [sttText, setSttText] = useState<string | null>(null);
  const [sttLatencyMs, setSttLatencyMs] = useState<number | null>(null);
  const [sttCopied, setSttCopied] = useState(false);

  // Shared request state
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const activeRequestIdRef = useRef<string | null>(null);

  // Reset per-model defaults when switching models
  useEffect(() => {
    setError(null);
    setSavedPath(null);
    setSttText(null);
    setSttLatencyMs(null);
    setAudioBase64(null);
    setAudioMeta(null);
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setAudioUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
    const presets = getPresetVoicesForModel(
      effectiveFamily,
      model.detectedAudioVariant,
    );
    const savedVoice = model.audiocpp?.voiceId ?? "";
    if (savedVoice) {
      if (presets.length > 0 && !presets.some((p) => p.value === savedVoice)) {
        setVoice("__custom__");
        setCustomVoice(savedVoice);
      } else {
        setVoice(savedVoice);
        setCustomVoice("");
      }
    } else if (presets.length > 0) {
      setVoice(presets[0].value);
      setCustomVoice("");
    } else {
      setVoice("");
      setCustomVoice("");
    }
    setLanguage(model.audiocpp?.language ?? "");
    setInstruct(model.audiocpp?.instruct ?? "");
    setVoiceRef(model.audiocpp?.voiceRef ?? "");
    setReferenceText(model.audiocpp?.referenceText ?? "");
  }, [
    model.id,
    effectiveFamily,
    model.detectedAudioVariant,
    model.audiocpp?.voiceId,
    model.audiocpp?.language,
    model.audiocpp?.instruct,
    model.audiocpp?.voiceRef,
    model.audiocpp?.referenceText,
  ]);

  // Revoke object URL on unmount
  useEffect(() => {
    return () => {
      setAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return null;
      });
    };
  }, []);

  // Probe live voices/params only when model is already ready
  useEffect(() => {
    if (!isRunning || model.backendId !== "audio.cpp") {
      setLiveInfo(null);
      return;
    }
    let cancelled = false;
    api
      .getAudioModelInfo(model.id)
      .then((info) => {
        if (!cancelled) setLiveInfo(info);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [model.id, model.backendId, isRunning]);

  const voiceOptions = useMemo(() => {
    const presets = getPresetVoicesForModel(
      effectiveFamily,
      model.detectedAudioVariant,
    );
    const seen = new Set<string>();
    const merged: { value: string; label: string }[] = [];
    for (const v of liveInfo?.voices ?? []) {
      if (!seen.has(v)) {
        seen.add(v);
        merged.push({ value: v, label: v });
      }
    }
    for (const p of presets) {
      if (!seen.has(p.value)) {
        seen.add(p.value);
        merged.push(p);
      }
    }
    return merged;
  }, [effectiveFamily, model.detectedAudioVariant, liveInfo]);

  const supportsVoiceId = contract.supportsVoiceId;
  const supportsLanguage = contract.supportsLanguage;
  const supportsInstruct = contract.supportsInstruct;
  const showVoiceCloneFields =
    contract.supportsVoiceRef || Boolean(voiceRef.trim());
  const showReferenceText =
    showVoiceCloneFields &&
    (contract.supportsReferenceText || Boolean(referenceText.trim()));

  const effectiveVoice =
    voice === "__custom__" ? customVoice.trim() : voice.trim();

  const handleGenerateSpeech = async () => {
    if (!model.routable || busy) return;
    const trimmed = text.trim();
    if (!trimmed) {
      setError("Enter some text to synthesize first.");
      return;
    }
    if (contract.requiresReferenceText && !referenceText.trim()) {
      setError(
        "This model requires a reference transcript matching the reference audio.",
      );
      return;
    }
    const reqId = `tts_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    activeRequestIdRef.current = reqId;
    setBusy(true);
    setError(null);
    setSavedPath(null);
    try {
      const res = await api.testAudioSpeech({
        requestId: reqId,
        modelId: model.id,
        input: trimmed,
        voice: supportsVoiceId && effectiveVoice ? effectiveVoice : null,
        instruct: supportsInstruct && instruct.trim() ? instruct.trim() : null,
        language: supportsLanguage && language.trim() ? language.trim() : null,
        voiceRef: showVoiceCloneFields && voiceRef.trim() ? voiceRef.trim() : null,
        referenceText:
          showReferenceText && referenceText.trim()
            ? referenceText.trim()
            : null,
      });
      const nextUrl = base64ToBlobUrl(res.audioBase64, res.mimeType);
      setAudioBase64(res.audioBase64);
      setAudioMeta({
        latencyMs: res.latencyMs,
        sizeBytes: res.sizeBytes,
        mimeType: res.mimeType,
      });
      setCurrentTime(0);
      setDuration(0);
      setIsPlaying(false);
      setAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return nextUrl;
      });
    } catch (err) {
      const msg = String(err);
      if (!msg.toLowerCase().includes("cancelled")) {
        setError(msg);
      }
    } finally {
      if (activeRequestIdRef.current === reqId) {
        activeRequestIdRef.current = null;
      }
      setBusy(false);
    }
  };

  const handleTranscribe = async () => {
    if (!model.routable || busy) return;
    if (!sttFilePath.trim()) {
      setError("Select an audio file to transcribe first.");
      return;
    }
    const reqId = `stt_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    activeRequestIdRef.current = reqId;
    setBusy(true);
    setError(null);
    try {
      const res = await api.testAudioTranscription({
        requestId: reqId,
        modelId: model.id,
        filePath: sttFilePath.trim(),
        language: language.trim() || null,
      });
      setSttText(res.text);
      setSttLatencyMs(res.latencyMs);
    } catch (err) {
      const msg = String(err);
      if (!msg.toLowerCase().includes("cancelled")) {
        setError(msg);
      }
    } finally {
      if (activeRequestIdRef.current === reqId) {
        activeRequestIdRef.current = null;
      }
      setBusy(false);
    }
  };

  const handleCancel = () => {
    if (activeRequestIdRef.current) {
      api.cancelAudioTest(activeRequestIdRef.current).catch(() => {});
    }
  };

  const handleTogglePlay = () => {
    const el = audioRef.current;
    if (!el || !audioUrl) return;
    if (el.paused) {
      el.play().catch((e) => setError(`Playback failed: ${e}`));
    } else {
      el.pause();
    }
  };

  const handleSaveWav = async () => {
    if (!audioBase64) return;
    const dest = await saveDialog({
      defaultPath: `${model.id}-sample.wav`,
      filters: [{ name: "WAV Audio", extensions: ["wav"] }],
    });
    if (typeof dest === "string" && dest.trim()) {
      try {
        await api.saveAudioBytes(dest, audioBase64);
        setSavedPath(dest);
      } catch (err) {
        setError(String(err));
      }
    }
  };

  if (!model.routable) {
    return (
      <div className="mt-5 rounded-xl bg-amber-500/8 border border-amber-500/25 p-4 flex items-start gap-3 text-xs text-amber-200/90">
        <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <div className="space-y-2">
          <p>
            {!model.hasInstalledBackend
              ? `Install ${model.backendId} in Backends before testing this model.`
              : model.backendNote ??
                "Configure a model family or custom command before testing this model."}
          </p>
          <button
            type="button"
            onClick={!model.hasInstalledBackend ? onGoToBackends : onGoToConfig}
            className="px-3 py-1.5 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] font-semibold cursor-pointer"
          >
            {!model.hasInstalledBackend
              ? `Open Backends`
              : "Open Configuration"}
          </button>
        </div>
      </div>
    );
  }

  if (isStt) {
    return (
      <div className="mt-5 space-y-4">
        <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-4 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Mic className="w-3.5 h-3.5 text-[#f5b038]" />
              <span className="text-[11px] font-semibold tracking-wider uppercase text-[#8b95aa]">
                Speech-to-Text Test
              </span>
            </div>
            <span className="text-[11px] font-mono text-[#687389]">
              POST /v1/audio/transcriptions
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-[1fr_180px] gap-3">
            <div>
              <label className="block text-xs text-[#8b95aa] mb-1.5">
                Audio File
              </label>
              <div className="flex gap-2">
                <input
                  value={sttFilePath}
                  onChange={(e) => setSttFilePath(e.target.value)}
                  placeholder="Choose a WAV, MP3, FLAC, or OGG recording…"
                  className="flex-1 min-w-0 px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623]"
                />
                <button
                  type="button"
                  onClick={async () => {
                    const picked = await openDialog({
                      multiple: false,
                      filters: [
                        {
                          name: "Audio Files",
                          extensions: ["wav", "mp3", "flac", "ogg", "m4a", "webm"],
                        },
                      ],
                    });
                    if (typeof picked === "string") setSttFilePath(picked);
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-xs text-[#c5cfe0] shrink-0 cursor-pointer transition-colors"
                >
                  <FileAudio className="w-3.5 h-3.5 text-[#8b95aa]" />
                  <span>Browse</span>
                </button>
              </div>
            </div>

            <div>
              <label className="block text-xs text-[#8b95aa] mb-1.5">
                Language Hint
              </label>
              <Select
                value={language}
                onChange={setLanguage}
                options={contract.languages}
              />
            </div>
          </div>

          <div className="flex items-center gap-2 pt-0.5">
            <button
              type="button"
              disabled={busy || !sttFilePath.trim()}
              onClick={handleTranscribe}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {busy ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3 h-3 fill-current" />
              )}
              <span>
                {busy
                  ? isRunning
                    ? "Transcribing…"
                    : "Loading & transcribing…"
                  : "Transcribe"}
              </span>
            </button>

            {busy && (
              <button
                type="button"
                onClick={handleCancel}
                className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-xs font-medium text-rose-200 transition-colors cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                <span>Cancel</span>
              </button>
            )}
          </div>
        </div>

        {error && (
          <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-200 flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
            <span className="break-words">{error}</span>
          </div>
        )}

        {sttText !== null && (
          <div className="rounded-xl bg-[#131822] border border-emerald-500/25 p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="font-mono text-emerald-400">
                Transcript
                {sttLatencyMs !== null
                  ? ` · ${(sttLatencyMs / 1000).toFixed(2)}s`
                  : ""}
              </span>
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard.writeText(sttText);
                  setSttCopied(true);
                  setTimeout(() => setSttCopied(false), 1500);
                }}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-[11px] text-[#cfd8e8] cursor-pointer"
              >
                {sttCopied ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3" />
                )}
                <span>{sttCopied ? "Copied" : "Copy"}</span>
              </button>
            </div>
            <p className="text-xs text-[#e6ecf5] whitespace-pre-wrap leading-relaxed">
              {sttText || "(empty transcript)"}
            </p>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="mt-5 space-y-4">
      <div className="rounded-xl bg-[#131822] border border-[#1e2636] p-4 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Volume2 className="w-3.5 h-3.5 text-[#f5b038]" />
            <span className="text-[11px] font-semibold tracking-wider uppercase text-[#8b95aa]">
              Speech Synthesis Test
            </span>
          </div>
          <span className="text-[11px] font-mono text-[#687389]">
            POST /v1/audio/speech
          </span>
        </div>

        <div>
          <label className="block text-xs text-[#8b95aa] mb-1.5">
            Text to synthesize
          </label>
          <textarea
            rows={3}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                handleGenerateSpeech();
              }
            }}
            placeholder="Enter text for the model to speak…"
            className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623] resize-y leading-relaxed"
          />
        </div>

        {(supportsVoiceId || supportsLanguage || supportsInstruct) && (
          <div
            className={`grid grid-cols-1 gap-3 ${
              [supportsVoiceId, supportsLanguage, supportsInstruct].filter(
                Boolean,
              ).length >= 3
                ? "sm:grid-cols-3"
                : [supportsVoiceId, supportsLanguage, supportsInstruct].filter(
                      Boolean,
                    ).length === 2
                  ? "sm:grid-cols-2"
                  : ""
            }`}
          >
            {supportsVoiceId && (
              <div>
                <label className="block text-xs text-[#8b95aa] mb-1.5">
                  Voice
                </label>
                {voiceOptions.length > 0 ? (
                  <Select
                    value={voice}
                    onChange={(val) => setVoice(val)}
                    options={[
                      { value: "", label: "Model default" },
                      ...voiceOptions,
                      { value: "__custom__", label: "Custom voice ID…" },
                    ]}
                  />
                ) : (
                  <input
                    value={voice}
                    onChange={(e) => setVoice(e.target.value)}
                    placeholder="Model default"
                    className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623]"
                  />
                )}
              </div>
            )}

            {supportsLanguage && (
              <div>
                <label className="block text-xs text-[#8b95aa] mb-1.5">
                  Language
                </label>
                <Select
                  value={language}
                  onChange={setLanguage}
                  options={contract.languages}
                />
              </div>
            )}

            {supportsInstruct && (
              <div>
                <label className="block text-xs text-[#8b95aa] mb-1.5">
                  Style / Instruction
                </label>
                <input
                  value={instruct}
                  onChange={(e) => setInstruct(e.target.value)}
                  placeholder="e.g. Warm, calm narration"
                  className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623]"
                />
              </div>
            )}
          </div>
        )}

        {supportsVoiceId && voice === "__custom__" && (
          <div>
            <label className="block text-xs text-[#8b95aa] mb-1.5">
              Custom Voice ID
            </label>
            <input
              value={customVoice}
              onChange={(e) => setCustomVoice(e.target.value)}
              placeholder="Enter speaker or preset ID"
              className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623]"
            />
          </div>
        )}

        {showVoiceCloneFields && (
          <div
            className={`grid grid-cols-1 gap-3 pt-2 border-t border-[#1c2332] ${
              showReferenceText ? "sm:grid-cols-2" : ""
            }`}
          >
            <div>
              <label className="block text-xs text-[#8b95aa] mb-1.5">
                Reference Voice WAV
              </label>
              <div className="flex gap-2">
                <input
                  value={voiceRef}
                  onChange={(e) => setVoiceRef(e.target.value)}
                  placeholder="Select a reference WAV for voice cloning"
                  className="flex-1 min-w-0 px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs font-mono text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623]"
                />
                <button
                  type="button"
                  onClick={async () => {
                    const picked = await openDialog({
                      multiple: false,
                      filters: [{ name: "WAV Audio", extensions: ["wav"] }],
                    });
                    if (typeof picked === "string") setVoiceRef(picked);
                  }}
                  className="px-3 py-2 rounded-lg bg-[#161d29] hover:bg-[#1e2636] border border-[#242e40] text-xs text-[#c5cfe0] shrink-0 cursor-pointer"
                >
                  Browse
                </button>
              </div>
            </div>
            {showReferenceText && (
              <div>
                <label className="block text-xs text-[#8b95aa] mb-1.5">
                  Reference Transcript
                  {contract.requiresReferenceText && (
                    <span className="text-amber-300 ml-1">(required)</span>
                  )}
                </label>
                <input
                  value={referenceText}
                  onChange={(e) => setReferenceText(e.target.value)}
                  placeholder="Spoken text in the reference WAV"
                  className="w-full px-3 py-2 rounded-lg bg-[#0d1118] border border-[#232c3d] text-xs text-[#e6ecf5] placeholder-[#657086] focus:outline-none focus:border-[#f5a623]"
                />
              </div>
            )}
          </div>
        )}

        <div className="flex items-center justify-between gap-2 pt-0.5 flex-wrap">
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy || !text.trim()}
              onClick={handleGenerateSpeech}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {busy ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3 h-3 fill-current" />
              )}
              <span>
                {busy
                  ? isRunning
                    ? "Synthesizing…"
                    : "Loading & synthesizing…"
                  : "Generate Speech"}
              </span>
            </button>

            {busy && (
              <button
                type="button"
                onClick={handleCancel}
                className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-xs font-medium text-rose-200 transition-colors cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                <span>Cancel</span>
              </button>
            )}
          </div>

          <span className="text-[11px] text-[#687389]">
            <kbd className="px-1.5 py-0.5 rounded bg-[#18202e] border border-[#253044] text-[10px] font-mono text-[#9aa4b8]">
              Ctrl+Enter
            </kbd>{" "}
            to run
          </span>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-200 flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <span className="break-words">{error}</span>
        </div>
      )}

      {audioUrl && audioMeta && (
        <div className="rounded-xl bg-[#131822] border border-emerald-500/25 p-4 space-y-3">
          <audio
            ref={audioRef}
            src={audioUrl}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            onEnded={() => setIsPlaying(false)}
            onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
            onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
          />
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleTogglePlay}
              aria-label={isPlaying ? "Pause audio" : "Play audio"}
              className="w-8 h-8 rounded-full bg-[#f5a623] hover:bg-[#f7b643] text-[#0b0e14] flex items-center justify-center shrink-0 transition-colors cursor-pointer"
            >
              {isPlaying ? (
                <Pause className="w-3.5 h-3.5 fill-current" />
              ) : (
                <Play className="w-3.5 h-3.5 fill-current ml-0.5" />
              )}
            </button>

            <div className="flex-1 min-w-0 flex items-center gap-2.5">
              <input
                type="range"
                min={0}
                max={duration || 1}
                step={0.05}
                value={Math.min(currentTime, duration || 1)}
                onChange={(e) => {
                  const next = Number(e.target.value);
                  setCurrentTime(next);
                  if (audioRef.current) audioRef.current.currentTime = next;
                }}
                className="flex-1 accent-[#f5a623] h-1.5 cursor-pointer"
              />
              <span className="text-[11px] font-mono text-[#9aa4b8] shrink-0">
                {formatAudioClock(currentTime)} / {formatAudioClock(duration)}
              </span>
            </div>

            <button
              type="button"
              onClick={handleSaveWav}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#18202e] hover:bg-[#222c3f] border border-[#253044] text-[11px] text-[#cfd8e8] shrink-0 cursor-pointer transition-colors"
            >
              <Download className="w-3 h-3" />
              <span>Save WAV</span>
            </button>
          </div>

          <div className="flex items-center justify-between gap-2 text-[11px] font-mono text-[#7c879c]">
            <span className="text-emerald-400">
              {(audioMeta.latencyMs / 1000).toFixed(2)}s generation ·{" "}
              {formatBytes(audioMeta.sizeBytes)}
            </span>
            {savedPath && (
              <span className="text-emerald-300 truncate max-w-sm">
                Saved to {savedPath}
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
