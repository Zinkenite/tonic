import test from "node:test";
import assert from "node:assert/strict";
import {
  getCompatibleBackendSelectOptions,
  isBackendCompatibleWithModel,
} from "../src/lib/backendCompatibility.ts";

const CATALOG_OPTIONS = [
  { id: "llama.cpp", name: "llama.cpp", variants: ["cuda-12.4"] },
  { id: "ik_llama.cpp", name: "ik_llama.cpp", variants: ["cuda-12"] },
  { id: "rustingstrata", name: "RustingStrata", variants: ["win-x64"] },
  { id: "whisper.cpp", name: "whisper.cpp", variants: ["cpu"] },
  { id: "sherpa-onnx", name: "Sherpa-ONNX", variants: ["cpu"] },
  { id: "audio.cpp", name: "audio.cpp", variants: ["cuda-12"] },
  { id: "stable-diffusion.cpp", name: "stable-diffusion.cpp", variants: ["cuda-12"] },
];

const CUSTOM_GGUF = {
  id: "custom-gguf",
  name: "My GGUF Server",
  variants: [],
  isCustom: true,
  supportedExtensions: [".gguf"],
};

const CUSTOM_ONNX = {
  id: "custom-onnx",
  name: "My ONNX Server",
  variants: [],
  isCustom: true,
  supportedExtensions: ["onnx"],
};

const CUSTOM_ANY = {
  id: "custom-any",
  name: "Generic Server",
  variants: [],
  isCustom: true,
  supportedExtensions: [],
};

test("standard LLM GGUF with unsupported RustingStrata arch only shows llama.cpp and ik_llama.cpp", () => {
  const model = {
    format: "GGUF",
    filePath: "C:\\models\\Llama-3.1-8B-Q4_K_M.gguf",
    task: "chat",
    detectedAudioFamily: null,
    ggufMeta: { architecture: "llama", contextLength: 131072, blockCount: 32 },
  };
  const opts = getCompatibleBackendSelectOptions(model, CATALOG_OPTIONS, "llama.cpp");
  assert.deepEqual(
    opts.map((o) => o.value),
    ["llama.cpp", "ik_llama.cpp"],
  );
});

test("LLM GGUF with RustingStrata-supported arch includes RustingStrata", () => {
  const model = {
    format: "GGUF",
    filePath: "C:\\models\\Qwen3-30B-A3B-Q4_K_M.gguf",
    task: "chat",
    detectedAudioFamily: null,
    ggufMeta: { architecture: "qwen3moe", contextLength: 40960, blockCount: 48 },
  };
  const opts = getCompatibleBackendSelectOptions(model, CATALOG_OPTIONS, "llama.cpp");
  assert.deepEqual(
    opts.map((o) => o.value),
    ["llama.cpp", "ik_llama.cpp", "rustingstrata"],
  );
});

test("GGML Whisper model only shows whisper.cpp", () => {
  const model = {
    format: "GGML",
    filePath: "C:\\models\\ggml-large-v3.bin",
    task: "stt",
    detectedAudioFamily: null,
    ggufMeta: null,
  };
  const opts = getCompatibleBackendSelectOptions(model, CATALOG_OPTIONS, "whisper.cpp");
  assert.deepEqual(
    opts.map((o) => o.value),
    ["whisper.cpp"],
  );
});

test("Sherpa-ONNX directory only shows sherpa-onnx", () => {
  const model = {
    format: "ONNX (Sherpa)",
    filePath: "C:\\models\\sherpa-onnx-parakeet",
    task: "stt",
    detectedAudioFamily: null,
    ggufMeta: null,
  };
  const opts = getCompatibleBackendSelectOptions(model, CATALOG_OPTIONS, "sherpa-onnx");
  assert.deepEqual(
    opts.map((o) => o.value),
    ["sherpa-onnx"],
  );
});

test("audio.cpp Safetensors and GGUF models only show audio.cpp", () => {
  const safetensorsModel = {
    format: "Safetensors (audio.cpp)",
    filePath: "C:\\models\\Qwen3-TTS-12Hz-1.7B",
    task: "tts",
    detectedAudioFamily: "qwen3_tts",
    ggufMeta: null,
  };
  assert.deepEqual(
    getCompatibleBackendSelectOptions(safetensorsModel, CATALOG_OPTIONS, "audio.cpp").map(
      (o) => o.value,
    ),
    ["audio.cpp"],
  );

  const ggufAudioModel = {
    format: "GGUF",
    filePath: "C:\\models\\kokoro-tts-q8_0.gguf",
    task: "tts",
    detectedAudioFamily: "kokoro_tts",
    ggufMeta: { architecture: "audiocpp", audiocppFamily: "kokoro_tts" },
  };
  assert.deepEqual(
    getCompatibleBackendSelectOptions(ggufAudioModel, CATALOG_OPTIONS, "audio.cpp").map(
      (o) => o.value,
    ),
    ["audio.cpp"],
  );
});

test("diffusion GGUF model only shows stable-diffusion.cpp", () => {
  const model = {
    format: "GGUF",
    filePath: "C:\\models\\flux1-dev-Q4_K_S.gguf",
    task: "image",
    detectedAudioFamily: null,
    ggufMeta: { architecture: "flux", contextLength: null, blockCount: null },
  };
  const opts = getCompatibleBackendSelectOptions(
    model,
    CATALOG_OPTIONS,
    "stable-diffusion.cpp",
  );
  assert.deepEqual(
    opts.map((o) => o.value),
    ["stable-diffusion.cpp"],
  );
});

test("custom backends filter by supportedExtensions", () => {
  const ggufModel = {
    format: "GGUF",
    filePath: "C:\\models\\Llama-3.1-8B-Q4_K_M.gguf",
    task: "chat",
    detectedAudioFamily: null,
    ggufMeta: { architecture: "llama", contextLength: 8192 },
  };
  assert.equal(isBackendCompatibleWithModel(ggufModel, CUSTOM_GGUF), true);
  assert.equal(isBackendCompatibleWithModel(ggufModel, CUSTOM_ONNX), false);
  assert.equal(isBackendCompatibleWithModel(ggufModel, CUSTOM_ANY), true);

  const sherpaModel = {
    format: "ONNX (Sherpa)",
    filePath: "C:\\models\\sherpa-onnx-parakeet",
    task: "stt",
    detectedAudioFamily: null,
    ggufMeta: null,
  };
  assert.equal(isBackendCompatibleWithModel(sherpaModel, CUSTOM_GGUF), false);
  assert.equal(isBackendCompatibleWithModel(sherpaModel, CUSTOM_ONNX), true);
  assert.equal(isBackendCompatibleWithModel(sherpaModel, CUSTOM_ANY), true);
});

test("keeps currently selected incompatible backend visible with hint so user can switch away", () => {
  const model = {
    format: "GGUF",
    filePath: "C:\\models\\Llama-3.1-8B-Q4_K_M.gguf",
    task: "chat",
    detectedAudioFamily: null,
    ggufMeta: { architecture: "llama", contextLength: 8192 },
  };
  const opts = getCompatibleBackendSelectOptions(model, CATALOG_OPTIONS, "whisper.cpp");
  assert.equal(opts[0].value, "whisper.cpp");
  assert.equal(opts[0].hint, "Not compatible with this model");
  assert.deepEqual(
    opts.slice(1).map((o) => o.value),
    ["llama.cpp", "ik_llama.cpp"],
  );
});
