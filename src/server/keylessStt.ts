import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import { env, pipeline, Tensor } from "@huggingface/transformers";
import {
  polishConversationalKhmerLine,
  sanitizeTranscriptText,
} from "../utils/nonVideoTextFilter.ts";
import {
  detectDetailedLanguage,
  getLanguageInfoMeta,
  normalizeKhmerOrthography,
  segmentSourceWords,
  segmentTextTokensPreserveAll,
} from "../utils/khmerOrthography.ts";

const execFileAsync = promisify(execFile);

// Store downloaded ONNX weights in /tmp so node_modules stays clean
env.cacheDir = path.join(os.tmpdir(), "apsaradub-hf-cache");
env.allowLocalModels = true;

export type SttLanguage = "auto" | "km" | "zh" | "en" | "th" | "vi" | "ja" | "ko";
export type SttModelMode = "fast" | "balanced" | "accurate" | "khmer";
export type SttTranslateTarget = "none" | "km" | "en" | "zh";

export interface SttSpeakerInfo {
  id: string;
  name: string;
  color: string;
  gender: "female" | "male";
  ageGroup: "child" | "teen" | "adult" | "senior";
}

export interface SttWordPair {
  src: string;
  km: string;
}

export interface SttSegment {
  id: string;
  startSec: number;
  endSec: number;
  speakerId: string;
  speakerName: string;
  speakerColor: string;
  speakerGender: "female" | "male";
  speakerAgeGroup: "child" | "teen" | "adult" | "senior";
  text: string;
  translatedText?: string;
  wordPairs?: SttWordPair[];
}

export interface SttTranscriptionResult {
  segments: SttSegment[];
  speakers: SttSpeakerInfo[];
  durationSec: number;
  modelUsed: string;
  languageUsed: string;
  waveformPeaks: number[];
  peaksPerSec: number;
}

const SPEAKER_COLORS = [
  "#f59e0b",
  "#38bdf8",
  "#10b981",
  "#a78bfa",
  "#fb7185",
  "#2dd4bf",
];

export type WhisperModelTier =
  | "auto"
  | "whisper-large-v3"
  | "whisper-turbo"
  | "whisper-base";

export interface OpenAiWhisperModelSpec {
  tier: Exclude<WhisperModelTier, "auto">;
  repoId: string;
  label: string;
  approxDownloadMb: number;
  minFreeRamMb: number;
  minFreeDiskMb: number;
  preferredDtype: "q4" | "q8";
  highMemDtype?: "q8";
}

export const OPENAI_WHISPER_SPECS: Record<
  Exclude<WhisperModelTier, "auto">,
  OpenAiWhisperModelSpec
> = {
  "whisper-large-v3": {
    tier: "whisper-large-v3",
    repoId: "onnx-community/whisper-large-v3-ONNX",
    label: "OpenAI Whisper Large-v3",
    approxDownloadMb: 1164,
    minFreeRamMb: 1750,
    minFreeDiskMb: 1700,
    preferredDtype: "q4",
    highMemDtype: "q8",
  },
  "whisper-turbo": {
    tier: "whisper-turbo",
    repoId: "onnx-community/whisper-large-v3-turbo",
    label: "OpenAI Whisper Turbo (large-v3-turbo)",
    approxDownloadMb: 724,
    minFreeRamMb: 1050,
    minFreeDiskMb: 1050,
    preferredDtype: "q4",
    highMemDtype: "q8",
  },
  "whisper-base": {
    tier: "whisper-base",
    repoId: "Xenova/whisper-base",
    label: "OpenAI Whisper Base",
    approxDownloadMb: 73,
    minFreeRamMb: 250,
    minFreeDiskMb: 150,
    preferredDtype: "q8",
  },
};

export interface SystemCapacitySnapshot {
  freeRamMb: number;
  totalRamMb: number;
  freeDiskMb: number | null;
}

export function getSystemCapacitySnapshot(): SystemCapacitySnapshot {
  const freeRamMb = Math.round(os.freemem() / (1024 * 1024));
  const totalRamMb = Math.round(os.totalmem() / (1024 * 1024));
  let freeDiskMb: number | null = null;
  try {
    const cacheRoot = env.cacheDir || path.join(os.tmpdir(), "apsaradub-hf-cache");
    fs.mkdirSync(cacheRoot, { recursive: true });
    if (typeof fs.statfsSync === "function") {
      const stat = fs.statfsSync(cacheRoot);
      freeDiskMb = Math.round((Number(stat.bavail) * Number(stat.bsize)) / (1024 * 1024));
    }
  } catch {
    freeDiskMb = null;
  }
  return { freeRamMb, totalRamMb, freeDiskMb };
}

export function isWhisperRepoCached(repoId: string): boolean {
  try {
    const cacheRoot = env.cacheDir || path.join(os.tmpdir(), "apsaradub-hf-cache");
    const onnxDir = path.join(cacheRoot, ...repoId.split("/"), "onnx");
    if (!fs.existsSync(onnxDir)) return false;
    const files = fs.readdirSync(onnxDir);
    return files.filter((f) => f.endsWith(".onnx")).length >= 2;
  } catch {
    return false;
  }
}

const CPU_CORE_COUNT = Math.max(1, os.cpus()?.length || 2);
export const WHISPER_INTRA_THREADS = Math.min(8, Math.max(2, CPU_CORE_COUNT));

export function getCachedWhisperDtypes(
  repoId: string,
  cacheRootOverride?: string
): Set<"q4" | "q8"> {
  const found = new Set<"q4" | "q8">();
  try {
    const cacheRoot =
      cacheRootOverride || env.cacheDir || path.join(os.tmpdir(), "apsaradub-hf-cache");
    const onnxDir = path.join(cacheRoot, ...repoId.split("/"), "onnx");
    if (!fs.existsSync(onnxDir)) return found;
    const files = fs.readdirSync(onnxDir);
    const hasQ4Encoder = files.some((f) => /^encoder_model_q4\.onnx$/i.test(f));
    const hasQ4Decoder = files.some((f) => /^decoder_model_merged_q4\.onnx$/i.test(f));
    if (
      (hasQ4Encoder && hasQ4Decoder) ||
      (!files.some((f) => /^encoder_model/i.test(f)) &&
        files.some((f) => f.endsWith(".onnx") && /_q4/i.test(f)))
    ) {
      found.add("q4");
    }
    const q8Regex = /_(quantized|q8|int8|uint8)\.onnx$/i;
    const hasQ8Encoder = files.some((f) => /^encoder_model/i.test(f) && q8Regex.test(f));
    const hasQ8Decoder = files.some((f) => /^decoder_model_merged/i.test(f) && q8Regex.test(f));
    if (
      (hasQ8Encoder && hasQ8Decoder) ||
      (!files.some((f) => /^encoder_model/i.test(f)) &&
        files.some((f) => f.endsWith(".onnx") && /_(quantized|q8|int8|uint8)/i.test(f)))
    ) {
      found.add("q8");
    }
  } catch {
    // ignore
  }
  return found;
}

export interface WhisperCandidate {
  tier: Exclude<WhisperModelTier, "auto">;
  repoId: string;
  dtype: "q4" | "q8";
  cached: boolean;
}

export function resolveWhisperCandidateOrder(params: {
  whisperModel?: WhisperModelTier;
  modelMode?: SttModelMode;
  language?: SttLanguage;
  capacity?: SystemCapacitySnapshot;
  cachedRepos?: Set<string>;
} = {}): WhisperCandidate[] {
  const {
    whisperModel = "auto",
    modelMode = "balanced",
    capacity = getSystemCapacitySnapshot(),
    cachedRepos,
  } = params;

  const isCached = (repoId: string) =>
    cachedRepos ? cachedRepos.has(repoId) : isWhisperRepoCached(repoId);

  const pickDtype = (spec: OpenAiWhisperModelSpec): "q4" | "q8" => {
    if (!cachedRepos) {
      const cachedDtypes = getCachedWhisperDtypes(spec.repoId);
      if (modelMode === "fast" && cachedDtypes.has(spec.preferredDtype)) {
        return spec.preferredDtype;
      }
      if (cachedDtypes.has("q4") && !cachedDtypes.has("q8")) return "q4";
      if (cachedDtypes.has("q8") && !cachedDtypes.has("q4")) {
        return modelMode === "fast" ? spec.preferredDtype : "q8";
      }
    }
    // In fast/lightning mode, always prefer fastest lightweight quantized weights (q4 for large-v3/turbo, q8 for base)
    if (modelMode === "fast") {
      return spec.preferredDtype;
    }
    if (
      spec.highMemDtype &&
      capacity.totalRamMb >= 7000 &&
      capacity.freeRamMb >= 3000 &&
      (capacity.freeDiskMb === null || capacity.freeDiskMb >= 2500)
    ) {
      return spec.highMemDtype;
    }
    return spec.preferredDtype;
  };

  const fitsCapacity = (spec: OpenAiWhisperModelSpec): boolean => {
    const cached = isCached(spec.repoId);
    const ramOk = capacity.freeRamMb >= spec.minFreeRamMb;
    const diskOk =
      cached || capacity.freeDiskMb === null || capacity.freeDiskMb >= spec.minFreeDiskMb;
    return ramOk && diskOk;
  };

  let orderedTiers: Array<Exclude<WhisperModelTier, "auto">>;
  if (whisperModel !== "auto") {
    if (whisperModel === "whisper-large-v3") {
      orderedTiers = ["whisper-large-v3", "whisper-turbo", "whisper-base"];
    } else if (whisperModel === "whisper-turbo") {
      orderedTiers = ["whisper-turbo", "whisper-base"];
    } else {
      orderedTiers = ["whisper-base", "whisper-turbo"];
    }
    return orderedTiers.map((tier) => {
      const spec = OPENAI_WHISPER_SPECS[tier];
      return {
        tier,
        repoId: spec.repoId,
        dtype: pickDtype(spec),
        cached: isCached(spec.repoId),
      };
    });
  }

  // Smart Auto selection across whisper-large-v3 / whisper-turbo / whisper-base (no API key)
  if (modelMode === "accurate") {
    orderedTiers = ["whisper-large-v3", "whisper-turbo", "whisper-base"];
  } else if (modelMode === "fast") {
    orderedTiers = ["whisper-base", "whisper-turbo"];
  } else {
    const largeSpec = OPENAI_WHISPER_SPECS["whisper-large-v3"];
    const preferLargeFirst =
      isCached(largeSpec.repoId) ||
      (capacity.totalRamMb >= 6144 && capacity.freeRamMb >= 2400);
    orderedTiers = preferLargeFirst
      ? ["whisper-large-v3", "whisper-turbo", "whisper-base"]
      : ["whisper-turbo", "whisper-base"];
  }

  const feasible = orderedTiers.filter((t) => fitsCapacity(OPENAI_WHISPER_SPECS[t]));
  if (!feasible.includes("whisper-base")) {
    feasible.push("whisper-base");
  }

  return feasible.map((tier) => {
    const spec = OPENAI_WHISPER_SPECS[tier];
    return {
      tier,
      repoId: spec.repoId,
      dtype: pickDtype(spec),
      cached: isCached(spec.repoId),
    };
  });
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const whisperPipelineCache = new Map<string, Promise<any>>();
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const whisperLoadedInstances = new Map<string, any>();

let activeWhisperState: {
  connected: boolean;
  tier: Exclude<WhisperModelTier, "auto"> | null;
  repoId: string | null;
  dtype: "q4" | "q8" | null;
  lastConnectedAt: number | null;
  lastError: string | null;
} = {
  connected: false,
  tier: null,
  repoId: null,
  dtype: null,
  lastConnectedAt: null,
  lastError: null,
};

// Serialize ONNX Runtime Whisper inference calls so parallel Studio chunks never contend/crash
let whisperMutexTail: Promise<void> = Promise.resolve();
async function runWithWhisperMutex<T>(fn: () => Promise<T>): Promise<T> {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const prev = whisperMutexTail;
  whisperMutexTail = prev.then(() => gate, () => gate);
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

export type WhisperDtypeConfig =
  | "q4"
  | "q8"
  | { model: "q4" | "q8"; decoder_model_merged: "q4" | "q8" };

export function resolveWhisperDtypeFallbacks(dtype: "q4" | "q8"): WhisperDtypeConfig[] {
  if (dtype === "q4") {
    return ["q4", { model: "q4", decoder_model_merged: "q8" }, "q8"];
  }
  return ["q8"];
}

export function isMissingOnnxFileError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err || "");
  return /could not locate file|404|not found|enoent/i.test(msg);
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
async function loadWhisperPipelineExact(modelId: string, dtype: WhisperDtypeConfig): Promise<any> {
  const dtypeKey = typeof dtype === "string" ? dtype : `${dtype.model}_${dtype.decoder_model_merged}`;
  const cacheKey = `${modelId}::${dtypeKey}`;
  const existing = whisperPipelineCache.get(cacheKey);
  if (existing) return existing;

  // Dispose any other loaded Whisper model instance before loading a new one so RAM stays bounded
  for (const [prevKey, prevInstance] of whisperLoadedInstances.entries()) {
    if (prevKey !== cacheKey) {
      whisperPipelineCache.delete(prevKey);
      whisperLoadedInstances.delete(prevKey);
      try {
        await prevInstance?.dispose?.();
      } catch {
        // ignore dispose errors
      }
    }
  }

  const loader = pipeline("automatic-speech-recognition", modelId, {
    dtype,
    session_options: {
      intraOpNumThreads: WHISPER_INTRA_THREADS,
      interOpNumThreads: 1,
      graphOptimizationLevel: "all",
      enableCpuMemArena: true,
      enableMemPattern: true,
    } as Record<string, unknown>,
  })
    .then((inst) => {
      whisperLoadedInstances.set(cacheKey, inst);
      return inst;
    })
    .catch((err) => {
      whisperPipelineCache.delete(cacheKey);
      whisperLoadedInstances.delete(cacheKey);
      throw err;
    });

  whisperPipelineCache.set(cacheKey, loader);
  return loader;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export async function getWhisperPipeline(modelId: string, dtype: "q4" | "q8" = "q8"): Promise<any> {
  const fallbacks = resolveWhisperDtypeFallbacks(dtype);
  let lastErr: unknown = null;
  for (let i = 0; i < fallbacks.length; i++) {
    try {
      return await loadWhisperPipelineExact(modelId, fallbacks[i]);
    } catch (err) {
      lastErr = err;
      if (!isMissingOnnxFileError(err) || i === fallbacks.length - 1) {
        throw err;
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr || "Whisper load failed"));
}

export async function getWhisperPipelineWithFallback(
  candidates: WhisperCandidate[]
): Promise<{
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  transcriber: any;
  tier: Exclude<WhisperModelTier, "auto">;
  repoId: string;
  dtype: "q4" | "q8";
}> {
  let lastErr: unknown = null;
  for (const cand of candidates) {
    try {
      const transcriber = await getWhisperPipeline(cand.repoId, cand.dtype);
      activeWhisperState = {
        connected: true,
        tier: cand.tier,
        repoId: cand.repoId,
        dtype: cand.dtype,
        lastConnectedAt: Date.now(),
        lastError: null,
      };
      return {
        transcriber,
        tier: cand.tier,
        repoId: cand.repoId,
        dtype: cand.dtype,
      };
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(`OpenAI Whisper load failed for ${cand.repoId} (${cand.dtype}): ${msg}`);
    }
  }
  const errMsg = lastErr instanceof Error ? lastErr.message : String(lastErr || "Whisper load failed");
  activeWhisperState = {
    ...activeWhisperState,
    lastError: errMsg,
  };
  throw lastErr instanceof Error ? lastErr : new Error(errMsg);
}

export function getKeylessWhisperStatus() {
  const capacity = getSystemCapacitySnapshot();
  const autoOrder = resolveWhisperCandidateOrder({ whisperModel: "auto", capacity });
  const models = (["whisper-large-v3", "whisper-turbo", "whisper-base"] as const).map((tier) => {
    const spec = OPENAI_WHISPER_SPECS[tier];
    return {
      tier,
      repoId: spec.repoId,
      label: spec.label,
      approxDownloadMb: spec.approxDownloadMb,
      cached: isWhisperRepoCached(spec.repoId),
      loaded:
        whisperLoadedInstances.has(`${spec.repoId}::q4`) ||
        whisperLoadedInstances.has(`${spec.repoId}::q8`),
      fitsCapacity:
        capacity.freeRamMb >= spec.minFreeRamMb &&
        (isWhisperRepoCached(spec.repoId) ||
          capacity.freeDiskMb === null ||
          capacity.freeDiskMb >= spec.minFreeDiskMb),
    };
  });
  return {
    requiresApiKey: false,
    provider: "openai-whisper-onnx-keyless",
    turboOptimized: true,
    threads: WHISPER_INTRA_THREADS,
    recommendedTier: autoOrder[0]?.tier || "whisper-base",
    active: activeWhisperState,
    capacity,
    models,
  };
}

export async function connectKeylessWhisper(
  whisperModel: WhisperModelTier = "auto",
  modelMode: SttModelMode = "balanced"
) {
  const candidates = resolveWhisperCandidateOrder({ whisperModel, modelMode });
  const loaded = await getWhisperPipelineWithFallback(candidates);
  return {
    ok: true,
    requiresApiKey: false,
    tier: loaded.tier,
    repoId: loaded.repoId,
    dtype: loaded.dtype,
    status: getKeylessWhisperStatus(),
  };
}

export function resolveWhisperModelId(
  language: SttLanguage,
  modelMode: SttModelMode,
  whisperModel: WhisperModelTier = "auto"
): string {
  if (whisperModel !== "auto") {
    return OPENAI_WHISPER_SPECS[whisperModel].repoId;
  }
  if (language === "km" || modelMode === "khmer") {
    return "uddompang/whisper-small-khmer-v2-onnx";
  }
  const autoOrder = resolveWhisperCandidateOrder({ whisperModel: "auto", modelMode, language });
  return autoOrder[0]?.repoId || OPENAI_WHISPER_SPECS["whisper-base"].repoId;
}

export function computeWaveformPeaksFromPcm(
  pcm: Float32Array,
  sampleRate = 16000,
  peaksPerSec = 35
): number[] {
  const durationSec = pcm.length / sampleRate;
  const totalPeaks = Math.max(40, Math.ceil(durationSec * peaksPerSec));
  const samplesPerPeak = Math.max(1, Math.floor(pcm.length / totalPeaks));
  const peaks = new Array<number>(totalPeaks);
  const stride = Math.max(1, Math.floor(samplesPerPeak / 16));
  for (let i = 0; i < totalPeaks; i++) {
    const start = i * samplesPerPeak;
    const end = Math.min(pcm.length, start + samplesPerPeak);
    let maxVal = 0;
    for (let j = start; j < end; j += stride) {
      const v = Math.abs(pcm[j]);
      if (v > maxVal) maxVal = v;
    }
    peaks[i] = Math.min(1, Math.max(0.02, Number(maxVal.toFixed(3))));
  }
  return peaks;
}

function resamplePcmLinear(
  input: Float32Array,
  fromRate: number,
  toRate = 16000
): Float32Array {
  if (fromRate === toRate || input.length === 0) return input;
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.min(input.length - 1, Math.floor(pos));
    const i1 = Math.min(input.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

function normalizeQuietPcmInPlace(pcm: Float32Array): void {
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i] < 0 ? -pcm[i] : pcm[i];
    if (v > peak) peak = v;
  }
  if (peak > 0.002 && peak < 0.25) {
    const gain = Math.min(6, 0.65 / peak);
    for (let i = 0; i < pcm.length; i++) {
      pcm[i] = Math.max(-1, Math.min(1, pcm[i] * gain));
    }
  }
}

export async function decodeMediaBufferTo16kPcm(
  inputBuffer: Buffer,
  extHint = ".wav",
  trimStartSec?: number,
  trimEndSec?: number
): Promise<{ pcm: Float32Array; durationSec: number; waveformPeaks: number[]; peaksPerSec: number }> {
  // Zero-spawn fast path: decode PCM WAV buffers directly in RAM (<1ms instead of spawning ffmpeg + disk I/O)
  if (
    inputBuffer.length >= 44 &&
    inputBuffer.toString("ascii", 0, 4) === "RIFF" &&
    inputBuffer.toString("ascii", 8, 12) === "WAVE"
  ) {
    const startSec =
      typeof trimStartSec === "number" && Number.isFinite(trimStartSec) && trimStartSec > 0
        ? trimStartSec
        : 0;
    const endSec =
      typeof trimEndSec === "number" && Number.isFinite(trimEndSec) && trimEndSec > startSec + 0.2
        ? trimEndSec
        : 1e9;
    const direct = extractPcmWindowFromWavBuffer(inputBuffer, startSec, endSec);
    if (direct && direct.pcm.length > 0) {
      const pcm =
        direct.sampleRate === 16000
          ? direct.pcm
          : resamplePcmLinear(direct.pcm, direct.sampleRate, 16000);
      normalizeQuietPcmInPlace(pcm);
      const durationSec = Number((pcm.length / 16000).toFixed(2));
      const peaksPerSec = 35;
      const waveformPeaks = computeWaveformPeaksFromPcm(pcm, 16000, peaksPerSec);
      return { pcm, durationSec, waveformPeaks, peaksPerSec };
    }
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "apsaradub-stt-"));
  const safeExt = /^\.[a-z0-9]{2,5}$/i.test(String(extHint || "").trim())
    ? String(extHint).trim().toLowerCase()
    : /^\.?[a-z0-9]{2,5}$/i.test(String(extHint || "").trim())
    ? `.${String(extHint).trim().replace(/^\./, "").toLowerCase()}`
    : ".wav";
  const inPath = path.join(tmpDir, `input${safeExt}`);
  const outPath = path.join(tmpDir, "audio16k.f32");

  try {
    fs.writeFileSync(inPath, inputBuffer);
    const baseArgs: string[] = ["-y"];
    if (typeof trimStartSec === "number" && Number.isFinite(trimStartSec) && trimStartSec > 0) {
      baseArgs.push("-ss", trimStartSec.toFixed(3));
    }
    if (
      typeof trimEndSec === "number" &&
      Number.isFinite(trimEndSec) &&
      trimEndSec > (trimStartSec || 0) + 0.2
    ) {
      baseArgs.push("-to", trimEndSec.toFixed(3));
    }
    baseArgs.push("-i", inPath, "-vn");

    const filteredArgs = [
      ...baseArgs,
      "-af",
      "highpass=f=85,lowpass=f=7600,dynaudnorm=f=100:g=11",
      "-ar",
      "16000",
      "-ac",
      "1",
      "-f",
      "f32le",
      "-acodec",
      "pcm_f32le",
      outPath,
    ];
    try {
      await execFileAsync("ffmpeg", filteredArgs, { timeout: 60000 });
    } catch {
      await execFileAsync(
        "ffmpeg",
        [
          ...baseArgs,
          "-ar",
          "16000",
          "-ac",
          "1",
          "-f",
          "f32le",
          "-acodec",
          "pcm_f32le",
          outPath,
        ],
        { timeout: 60000 }
      );
    }
    const rawPcm = fs.readFileSync(outPath);
    const sampleCount = Math.floor(rawPcm.byteLength / 4);
    const pcm = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      pcm[i] = rawPcm.readFloatLE(i * 4);
    }
    const durationSec = Number((pcm.length / 16000).toFixed(2));
    const peaksPerSec = 35;
    const waveformPeaks = computeWaveformPeaksFromPcm(pcm, 16000, peaksPerSec);
    return { pcm, durationSec, waveformPeaks, peaksPerSec };
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
}

export async function decodeMediaBufferToWavPreview(
  inputBuffer: Buffer,
  extHint = ".mp4"
): Promise<{ wavBuffer: Buffer; pcm: Float32Array; durationSec: number; waveformPeaks: number[]; peaksPerSec: number }> {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "apsaradub-stt-prev-"));
  const safeExt = /^\.[a-z0-9]{2,5}$/i.test(String(extHint || "").trim())
    ? String(extHint).trim().toLowerCase()
    : /^\.?[a-z0-9]{2,5}$/i.test(String(extHint || "").trim())
    ? `.${String(extHint).trim().replace(/^\./, "").toLowerCase()}`
    : ".mp4";
  const inPath = path.join(tmpDir, `input${safeExt}`);
  const wavPath = path.join(tmpDir, "preview.wav");
  const f32Path = path.join(tmpDir, "audio16k.f32");

  try {
    fs.writeFileSync(inPath, inputBuffer);
    await execFileAsync(
      "ffmpeg",
      ["-y", "-i", inPath, "-vn", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", wavPath],
      { timeout: 60000 }
    );
    await execFileAsync(
      "ffmpeg",
      ["-y", "-i", wavPath, "-ar", "16000", "-ac", "1", "-f", "f32le", "-acodec", "pcm_f32le", f32Path],
      { timeout: 45000 }
    );
    const wavBuffer = fs.readFileSync(wavPath);
    const rawPcm = fs.readFileSync(f32Path);
    const sampleCount = Math.floor(rawPcm.byteLength / 4);
    const pcm = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      pcm[i] = rawPcm.readFloatLE(i * 4);
    }
    const durationSec = Number((pcm.length / 16000).toFixed(2));
    const peaksPerSec = 35;
    const waveformPeaks = computeWaveformPeaksFromPcm(pcm, 16000, peaksPerSec);
    return { wavBuffer, pcm, durationSec, waveformPeaks, peaksPerSec };
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
}

export interface RawVadWindow {
  startSec: number;
  endSec: number;
  rms: number;
  medianPitchHz: number;
  zcr: number;
  lowBandRatio: number;
  spectralCentroidHz?: number;
  pitchJitterRatio?: number;
  speechCadence?: number;
}

function estimateFramePitchHz(
  pcm: Float32Array,
  startIdx: number,
  frameLen: number,
  sampleRate = 16000
): number {
  const minLag = Math.floor(sampleRate / 340); // ~340 Hz upper F0
  const maxLag = Math.min(Math.floor(frameLen / 2), Math.floor(sampleRate / 72)); // ~72 Hz lower F0
  let energy = 0;
  for (let i = 0; i < frameLen; i++) {
    const v = pcm[startIdx + i] || 0;
    energy += v * v;
  }
  const rms = Math.sqrt(energy / frameLen);
  if (rms < 0.012) return 0;

  const corrs = new Float32Array(maxLag + 1);
  let bestCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let num = 0;
    let denA = 0;
    let denB = 0;
    const limit = frameLen - lag;
    for (let i = 0; i < limit; i += 2) {
      const a = pcm[startIdx + i];
      const b = pcm[startIdx + i + lag];
      num += a * b;
      denA += a * a;
      denB += b * b;
    }
    const denom = Math.sqrt(denA * denB);
    if (denom > 1e-8) {
      const corr = num / denom;
      corrs[lag] = corr;
      if (corr > bestCorr) {
        bestCorr = corr;
      }
    }
  }
  if (bestCorr < 0.45) return 0;

  // Prefer the shortest-lag (fundamental) local peak within 92% of bestCorr to prevent octave-halving errors
  const peakCutoff = Math.max(0.45, bestCorr * 0.92);
  let bestLag = 0;
  for (let lag = minLag + 1; lag < maxLag; lag++) {
    const c = corrs[lag];
    if (c >= peakCutoff && c >= corrs[lag - 1] && c >= corrs[lag + 1]) {
      bestLag = lag;
      break;
    }
  }
  if (bestLag <= 0) {
    let maxIdx = minLag;
    for (let lag = minLag + 1; lag <= maxLag; lag++) {
      if (corrs[lag] > corrs[maxIdx]) maxIdx = lag;
    }
    bestLag = maxIdx;
  }
  if (bestLag <= 0) return 0;
  return sampleRate / bestLag;
}

function computeSpectralCentroidHz(
  pcm: Float32Array,
  startIdx: number,
  frameLen: number,
  sampleRate = 16000
): number {
  const N = 256;
  if (startIdx + N > pcm.length || frameLen < N) return 0;
  // Compact real-input DFT over speech band (80..5500 Hz) using precomputed step
  const maxBin = Math.min(N >> 1, Math.floor((5500 * N) / sampleRate));
  const minBin = Math.max(2, Math.floor((80 * N) / sampleRate));
  const binHz = sampleRate / N;
  let num = 0;
  let den = 0;
  for (let k = minBin; k <= maxBin; k++) {
    const w = (2 * Math.PI * k) / N;
    let re = 0;
    let im = 0;
    for (let n = 0; n < N; n++) {
      const hann = 0.5 * (1 - Math.cos((2 * Math.PI * n) / (N - 1)));
      const s = pcm[startIdx + n] * hann;
      re += s * Math.cos(w * n);
      im -= s * Math.sin(w * n);
    }
    const power = re * re + im * im;
    num += k * binHz * power;
    den += power;
  }
  return den > 1e-10 ? Math.round(num / den) : 0;
}

function analyzeAcousticFeatures(
  pcm: Float32Array,
  startSec: number,
  endSec: number,
  sampleRate = 16000
): {
  rms: number;
  medianPitchHz: number;
  zcr: number;
  lowBandRatio: number;
  spectralCentroidHz: number;
  pitchJitterRatio: number;
  speechCadence: number;
} {
  const s = Math.max(0, Math.floor(startSec * sampleRate));
  const e = Math.min(pcm.length, Math.floor(endSec * sampleRate));
  const len = e - s;
  if (len <= 160) {
    return {
      rms: 0,
      medianPitchHz: 0,
      zcr: 0,
      lowBandRatio: 0.5,
      spectralCentroidHz: 0,
      pitchJitterRatio: 0,
      speechCadence: 0,
    };
  }

  let sumSq = 0;
  let crossings = 0;
  let lowSumSq = 0;
  let lowAcc = 0;
  let lowCount = 0;
  const blockLen = 8; // 8-sample moving avg (~2kHz cutoff / low-frequency emphasis at 16kHz)

  for (let i = s; i < e; i++) {
    const v = pcm[i];
    sumSq += v * v;
    if (i > s && ((pcm[i - 1] >= 0 && v < 0) || (pcm[i - 1] < 0 && v >= 0))) {
      crossings++;
    }
    lowAcc += v;
    lowCount++;
    if (lowCount === blockLen) {
      const avg = lowAcc / blockLen;
      lowSumSq += avg * avg * blockLen;
      lowAcc = 0;
      lowCount = 0;
    }
  }
  const rms = Math.sqrt(sumSq / len);
  const zcr = crossings / len;
  const lowBandRatio = sumSq > 1e-10 ? Math.min(1, lowSumSq / sumSq) : 0.5;

  const frameLen = 640; // 40ms at 16kHz
  const hop = 480; // 30ms
  const rawPitches: number[] = [];
  const centroids: number[] = [];
  const frameRmsList: number[] = [];

  for (let pos = s; pos + frameLen <= e && frameRmsList.length < 60; pos += hop) {
    let fSq = 0;
    for (let k = 0; k < frameLen; k++) {
      const val = pcm[pos + k];
      fSq += val * val;
    }
    const fRms = Math.sqrt(fSq / frameLen);
    frameRmsList.push(fRms);

    if (rawPitches.length < 40) {
      const f0 = estimateFramePitchHz(pcm, pos, frameLen, sampleRate);
      if (f0 > 0) {
        rawPitches.push(f0);
        if (centroids.length < 8) {
          const c = computeSpectralCentroidHz(pcm, pos, frameLen, sampleRate);
          if (c > 0) centroids.push(c);
        }
      }
    }
  }

  // Chronological pitch jitter (frame-to-frame F0 perturbation ignoring octave jumps)
  let jitterSum = 0;
  let jitterCount = 0;
  for (let i = 1; i < rawPitches.length; i++) {
    const prev = rawPitches[i - 1];
    const curr = rawPitches[i];
    const rel = Math.abs(curr - prev) / Math.max(40, (curr + prev) * 0.5);
    if (rel < 0.35) {
      jitterSum += rel;
      jitterCount++;
    }
  }
  const pitchJitterRatio =
    jitterCount >= 2 ? Number((jitterSum / jitterCount).toFixed(4)) : 0;

  const sortedPitches = [...rawPitches].sort((a, b) => a - b);
  const medianPitchHz =
    sortedPitches.length > 0
      ? sortedPitches[Math.floor(sortedPitches.length / 2)]
      : 0;

  const spectralCentroidHz =
    centroids.length > 0
      ? Math.round(centroids.reduce((a, b) => a + b, 0) / centroids.length)
      : 0;

  // Syllable cadence (amplitude peaks per active second)
  let peaks = 0;
  const peakGate = Math.max(0.014, rms * 0.45);
  for (let i = 1; i < frameRmsList.length - 1; i++) {
    if (
      frameRmsList[i] > peakGate &&
      frameRmsList[i] > frameRmsList[i - 1] &&
      frameRmsList[i] >= frameRmsList[i + 1]
    ) {
      peaks++;
      i += 1;
    }
  }
  const activeFrames = frameRmsList.filter((r) => r >= peakGate * 0.55).length;
  const activeSec = (activeFrames * hop) / sampleRate;
  const speechCadence =
    activeSec >= 0.45 ? Number((peaks / activeSec).toFixed(2)) : 0;

  return {
    rms,
    medianPitchHz,
    zcr,
    lowBandRatio,
    spectralCentroidHz,
    pitchJitterRatio,
    speechCadence,
  };
}

export function extractPcmWindowFromWavBuffer(
  wavBuf: Buffer,
  startSec: number,
  endSec: number
): { pcm: Float32Array; sampleRate: number } | null {
  if (!wavBuf || wavBuf.length < 44) return null;
  if (wavBuf.toString("ascii", 0, 4) !== "RIFF") return null;

  let offset = 12;
  let sampleRate = 16000;
  let channels = 1;
  let bitsPerSample = 16;
  let audioFormat = 1;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= wavBuf.length) {
    const chunkId = wavBuf.toString("ascii", offset, offset + 4);
    const chunkSize = wavBuf.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;
    if (chunkId === "fmt " && bodyStart + 16 <= wavBuf.length) {
      audioFormat = wavBuf.readUInt16LE(bodyStart);
      channels = Math.max(1, wavBuf.readUInt16LE(bodyStart + 2));
      sampleRate = Math.max(8000, wavBuf.readUInt32LE(bodyStart + 4));
      bitsPerSample = wavBuf.readUInt16LE(bodyStart + 14);
    } else if (chunkId === "data") {
      dataOffset = bodyStart;
      dataSize = Math.min(chunkSize, Math.max(0, wavBuf.length - bodyStart));
      break;
    }
    offset = bodyStart + chunkSize + (chunkSize % 2);
  }

  if (dataOffset < 0 || dataSize <= 0 || (audioFormat !== 1 && audioFormat !== 3)) {
    return null;
  }

  const bytesPerSample = Math.max(1, Math.floor(bitsPerSample / 8));
  const blockAlign = bytesPerSample * channels;
  const totalFrames = Math.floor(dataSize / blockAlign);
  if (totalFrames <= 0) return null;

  const sFrame = Math.max(0, Math.floor(startSec * sampleRate));
  const eFrame = Math.min(totalFrames, Math.ceil(endSec * sampleRate));
  const count = eFrame - sFrame;
  if (count <= 0) return null;

  const pcm = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const framePos = dataOffset + (sFrame + i) * blockAlign;
    let sum = 0;
    for (let ch = 0; ch < channels; ch++) {
      const samplePos = framePos + ch * bytesPerSample;
      if (samplePos + bytesPerSample > wavBuf.length) break;
      if (audioFormat === 3 && bitsPerSample === 32) {
        sum += wavBuf.readFloatLE(samplePos);
      } else if (bitsPerSample === 16) {
        sum += wavBuf.readInt16LE(samplePos) / 32768;
      } else if (bitsPerSample === 24) {
        const b0 = wavBuf[samplePos];
        const b1 = wavBuf[samplePos + 1];
        const b2 = wavBuf[samplePos + 2];
        let val = b0 | (b1 << 8) | (b2 << 16);
        if (val & 0x800000) val |= ~0xffffff;
        sum += val / 8388608;
      } else if (bitsPerSample === 32) {
        sum += wavBuf.readInt32LE(samplePos) / 2147483648;
      } else if (bitsPerSample === 8) {
        sum += (wavBuf[samplePos] - 128) / 128;
      }
    }
    pcm[i] = sum / channels;
  }
  return { pcm, sampleRate };
}

export function inferAcousticSpeakerTraits(w: RawVadWindow): {
  gender: "female" | "male";
  ageGroup: SttSpeakerInfo["ageGroup"];
  confidence: number;
} {
  const f0 = w.medianPitchHz || 0;
  const lowBand = typeof w.lowBandRatio === "number" ? w.lowBandRatio : 0.55;
  const zcr = typeof w.zcr === "number" ? w.zcr : 0.06;
  const centroid = typeof w.spectralCentroidHz === "number" ? w.spectralCentroidHz : 0;
  const jitter = typeof w.pitchJitterRatio === "number" ? w.pitchJitterRatio : 0;
  const cadence = typeof w.speechCadence === "number" ? w.speechCadence : 0;

  if (f0 <= 0) {
    const isMale = lowBand >= 0.72 && zcr < 0.085;
    return {
      gender: isMale ? "male" : "female",
      ageGroup: "adult",
      confidence: 0.35,
    };
  }

  // 1. Children (< 12y): clear high F0 (>= 268 Hz, or 248-267 Hz with bright timbre & thin low-band)
  if (
    f0 >= 268 ||
    (f0 >= 248 && lowBand <= 0.62 && (centroid >= 520 || zcr >= 0.085))
  ) {
    // Distinguish young boys vs young girls via spectral brightness & lower formant warmth
    const childMaleBias =
      f0 < 285 &&
      lowBand >= 0.56 &&
      (centroid === 0 || centroid < 525) &&
      zcr < 0.095;
    return {
      gender: childMaleBias ? "male" : "female",
      ageGroup: "child",
      confidence: f0 >= 285 ? 0.9 : 0.72,
    };
  }

  // 2. Senior Female check BEFORE naive adult-male F0 cutoff:
  //    Elderly women frequently have vocal-fold thickening lowering F0 (142–182 Hz)
  //    while showing vocal tremor/jitter or weathered cadence without deep male chest resonance.
  const seniorTremorOrSlow = jitter >= 0.055 || (cadence > 0 && cadence <= 5.6);
  if (f0 >= 142 && f0 <= 182 && seniorTremorOrSlow && lowBand < 0.70) {
    return { gender: "female", ageGroup: "senior", confidence: 0.78 };
  }
  if (
    f0 > 182 &&
    f0 <= 218 &&
    (jitter >= 0.06 ||
      (cadence > 0 && cadence <= 5.4 && (centroid === 0 || centroid <= 430)))
  ) {
    return { gender: "female", ageGroup: "senior", confidence: 0.75 };
  }

  // 3. Senior Male: very low bass F0 (< 106 Hz) OR male F0 with tremor/slow weathered cadence
  if (f0 < 106) {
    return {
      gender: "male",
      ageGroup: "senior",
      confidence: f0 < 98 ? 0.88 : 0.76,
    };
  }
  if (
    f0 < 162 &&
    (jitter >= 0.058 || (cadence > 0 && cadence <= 5.4 && lowBand >= 0.7))
  ) {
    return { gender: "male", ageGroup: "senior", confidence: 0.75 };
  }

  // 4. Teenager: high-pitch female teen (~242–267 Hz) or brisk adolescent male (~142–162 Hz lighter resonance)
  if (f0 >= 242 && (centroid >= 470 || lowBand < 0.58 || cadence >= 7.8)) {
    return { gender: "female", ageGroup: "teen", confidence: 0.72 };
  }
  if (
    f0 >= 140 &&
    f0 < 162 &&
    lowBand < 0.62 &&
    centroid >= 480 &&
    cadence >= 7.5
  ) {
    return { gender: "male", ageGroup: "teen", confidence: 0.68 };
  }

  // 5. Standard Adult Male vs Female
  let gender: "female" | "male";
  let confidence = 0.82;
  if (f0 < 162) {
    gender = "male";
    confidence = f0 < 145 ? 0.92 : 0.75;
  } else if (f0 > 184) {
    gender = "female";
    confidence = f0 > 195 ? 0.92 : 0.76;
  } else {
    gender = lowBand >= 0.72 && zcr < 0.12 ? "male" : "female";
    confidence = 0.6;
  }

  return { gender, ageGroup: "adult", confidence };
}

export function analyzeWavWindowAcoustics(
  wavBuf: Buffer,
  startSec: number,
  endSec: number
): {
  gender: "female" | "male";
  ageGroup: SttSpeakerInfo["ageGroup"];
  confidence: number;
  medianPitchHz: number;
  spectralCentroidHz: number;
  pitchJitterRatio: number;
  speechCadence: number;
} | null {
  const extracted = extractPcmWindowFromWavBuffer(wavBuf, startSec, endSec);
  if (!extracted || extracted.pcm.length < extracted.sampleRate * 0.35) return null;
  const feat = analyzeAcousticFeatures(
    extracted.pcm,
    0,
    extracted.pcm.length / extracted.sampleRate,
    extracted.sampleRate
  );
  if (feat.rms < 0.004 || feat.medianPitchHz <= 0) return null;
  const traits = inferAcousticSpeakerTraits({
    startSec,
    endSec,
    ...feat,
  });
  return {
    ...traits,
    medianPitchHz: feat.medianPitchHz,
    spectralCentroidHz: feat.spectralCentroidHz,
    pitchJitterRatio: feat.pitchJitterRatio,
    speechCadence: feat.speechCadence,
  };
}

function pitchSemitoneDistance(pitchA: number, pitchB: number): number {
  if (pitchA <= 0 || pitchB <= 0) return 0;
  return 12 * Math.abs(Math.log2(pitchA / pitchB));
}

export function detectVadWindows(
  pcm: Float32Array,
  sampleRate = 16000,
  options: { meticulous?: boolean; longPhraseMode?: boolean } = {}
): RawVadWindow[] {
  const totalDur = pcm.length / sampleRate;
  if (totalDur < 0.25) return [];
  const meticulous = Boolean(options.meticulous);
  const longPhraseMode = Boolean(options.longPhraseMode);

  // Compute global RMS peak to adapt to quiet or loud recordings
  const frameSize = Math.floor(sampleRate * 0.04); // 40ms frames
  const frameCount = Math.floor(pcm.length / frameSize);
  const frameRms = new Float32Array(frameCount);
  let maxFrameRms = 0;
  for (let f = 0; f < frameCount; f++) {
    const base = f * frameSize;
    let sumSq = 0;
    for (let i = 0; i < frameSize; i++) {
      const v = pcm[base + i];
      sumSq += v * v;
    }
    const r = Math.sqrt(sumSq / frameSize);
    frameRms[f] = r;
    if (r > maxFrameRms) maxFrameRms = r;
  }

  if (maxFrameRms < (meticulous ? 0.0012 : 0.002)) {
    return [];
  }

  const threshold = meticulous
    ? Math.max(0.002, Math.min(0.015, maxFrameRms * 0.045))
    : Math.max(0.0035, Math.min(0.025, maxFrameRms * 0.08));
  const minSilenceFrames = longPhraseMode ? 24 : 7; // ~960ms vs ~280ms pause
  const maxSegFrames = Math.floor((longPhraseMode ? 28 : 12) / 0.04);
  const prePadFrames = 2;
  const postPadFrames = meticulous ? 3 : 2;

  const rawWindows: Array<{ startFrame: number; endFrame: number }> = [];
  let inSpeech = false;
  let segStart = 0;
  let silenceRun = 0;
  let lastActive = 0;

  for (let f = 0; f < frameCount; f++) {
    const active = frameRms[f] >= threshold;
    if (active) {
      if (!inSpeech) {
        inSpeech = true;
        segStart = Math.max(0, f - prePadFrames);
      }
      lastActive = f;
      silenceRun = 0;
      if (f - segStart >= maxSegFrames) {
        rawWindows.push({ startFrame: segStart, endFrame: Math.min(frameCount, f + 1) });
        inSpeech = false;
        silenceRun = 0;
      }
    } else if (inSpeech) {
      silenceRun++;
      if (silenceRun >= minSilenceFrames) {
        const endF = Math.min(frameCount, lastActive + postPadFrames);
        if ((endF - segStart) * 0.04 >= 0.32) {
          rawWindows.push({ startFrame: segStart, endFrame: endF });
        }
        inSpeech = false;
        silenceRun = 0;
      }
    }
  }
  if (inSpeech) {
    const endF = Math.min(frameCount, lastActive + postPadFrames);
    if ((endF - segStart) * 0.04 >= 0.32) {
      rawWindows.push({ startFrame: segStart, endFrame: endF });
    }
  }

  if (rawWindows.length === 0 && maxFrameRms >= 0.003) {
    rawWindows.push({ startFrame: 0, endFrame: frameCount });
  }

  // Sub-split continuous windows (>= 2.2s) if speaker pitch/gender/timbre shifts mid-window.
  // Supports MULTIPLE speaker turns inside a single continuous audio region (1 phrase = 1 character).
  const speakerSplitWindows: Array<{ startFrame: number; endFrame: number }> = [];
  for (const w of rawWindows) {
    const durSec = (w.endFrame - w.startFrame) * 0.04;
    if (durSec < 2.2) {
      speakerSplitWindows.push(w);
      continue;
    }

    const probeFrames = Math.max(10, Math.floor(0.56 / 0.04)); // ~0.56s acoustic window
    const stepFrames = Math.max(6, Math.floor(0.28 / 0.04)); // ~0.28s hop for tight turn boundaries
    const probes: Array<{
      midFrame: number;
      pitch: number;
      gender: "male" | "female";
      lowBandRatio: number;
      spectralCentroidHz: number;
      zcr: number;
    }> = [];
    for (
      let sf = w.startFrame;
      sf + probeFrames <= w.endFrame;
      sf += stepFrames
    ) {
      const f = analyzeAcousticFeatures(pcm, sf * 0.04, (sf + probeFrames) * 0.04, sampleRate);
      if (f.rms >= 0.004 && f.medianPitchHz > 0) {
        const traits = inferAcousticSpeakerTraits({
          startSec: sf * 0.04,
          endSec: (sf + probeFrames) * 0.04,
          ...f,
        });
        probes.push({
          midFrame: sf + Math.floor(probeFrames / 2),
          pitch: f.medianPitchHz,
          gender: traits.gender,
          lowBandRatio: f.lowBandRatio,
          spectralCentroidHz: f.spectralCentroidHz,
          zcr: f.zcr,
        });
      }
    }

    const splitBoundaries: number[] = [];
    let lastAnchorIdx = 0;
    let lastSplitFrame = w.startFrame;

    for (let p = 1; p < probes.length; p++) {
      const prev = probes[lastAnchorIdx];
      const curr = probes[p];
      const semitones = pitchSemitoneDistance(prev.pitch, curr.pitch);
      const genderFlip = prev.gender !== curr.gender && semitones >= 2.2;
      const centroidRatio =
        prev.spectralCentroidHz > 0 && curr.spectralCentroidHz > 0
          ? Math.max(
              prev.spectralCentroidHz / curr.spectralCentroidHz,
              curr.spectralCentroidHz / prev.spectralCentroidHz
            )
          : 1;
      const sameGenderShift =
        semitones >= 3.2 &&
        (Math.abs(prev.lowBandRatio - curr.lowBandRatio) >= 0.14 ||
          centroidRatio >= 1.24 ||
          Math.abs(prev.zcr - curr.zcr) >= 0.032);

      if (semitones >= 4.4 || genderFlip || sameGenderShift) {
        // Find quietest valley frame between previous probe and current probe
        const lo = Math.max(lastSplitFrame + 12, probes[Math.max(0, p - 1)].midFrame);
        const hi = Math.min(w.endFrame - 12, curr.midFrame);
        if (hi >= lo) {
          let minF = Math.floor((lo + hi) / 2);
          let minE = Infinity;
          for (let f = lo; f <= hi && f < frameCount; f++) {
            if (frameRms[f] < minE) {
              minE = frameRms[f];
              minF = f;
            }
          }
          if ((minF - lastSplitFrame) * 0.04 >= 0.65 && (w.endFrame - minF) * 0.04 >= 0.65) {
            splitBoundaries.push(minF);
            lastSplitFrame = minF;
            lastAnchorIdx = p;
          }
        }
      }
    }

    if (splitBoundaries.length > 0) {
      let curStart = w.startFrame;
      for (const b of splitBoundaries) {
        speakerSplitWindows.push({ startFrame: curStart, endFrame: b });
        curStart = b;
      }
      speakerSplitWindows.push({ startFrame: curStart, endFrame: w.endFrame });
    } else {
      speakerSplitWindows.push(w);
    }
  }

  // Merge tiny same-speaker breath fragments ONLY when gap is brief AND pitch/gender/ZCR match tightly
  const windows: Array<{ startFrame: number; endFrame: number }> = [];
  for (const w of speakerSplitWindows) {
    const prev = windows[windows.length - 1];
    if (prev) {
      const gapSec = (w.startFrame - prev.endFrame) * 0.04;
      const mergedDurSec = (w.endFrame - prev.startFrame) * 0.04;
      const prevDurSec = (prev.endFrame - prev.startFrame) * 0.04;
      const curDurSec = (w.endFrame - w.startFrame) * 0.04;
      const shouldConsiderMerge = longPhraseMode
        ? gapSec <= 1.8 && mergedDurSec <= 28
        : gapSec <= 0.30 && mergedDurSec <= 7.5 && (prevDurSec < 0.95 || curDurSec < 0.95);
      if (shouldConsiderMerge) {
        const fPrev = analyzeAcousticFeatures(pcm, prev.startFrame * 0.04, prev.endFrame * 0.04, sampleRate);
        const fCur = analyzeAcousticFeatures(pcm, w.startFrame * 0.04, w.endFrame * 0.04, sampleRate);
        const tPrev = inferAcousticSpeakerTraits({
          startSec: prev.startFrame * 0.04,
          endSec: prev.endFrame * 0.04,
          ...fPrev,
        });
        const tCur = inferAcousticSpeakerTraits({
          startSec: w.startFrame * 0.04,
          endSec: w.endFrame * 0.04,
          ...fCur,
        });
        const pitchCompatible =
          fPrev.medianPitchHz === 0 ||
          fCur.medianPitchHz === 0 ||
          pitchSemitoneDistance(fPrev.medianPitchHz, fCur.medianPitchHz) < 2.6;
        const zcrCompatible = Math.abs(fPrev.zcr - fCur.zcr) < 0.05;
        const genderCompatible = tPrev.gender === tCur.gender;
        if (pitchCompatible && zcrCompatible && genderCompatible) {
          prev.endFrame = w.endFrame;
          continue;
        }
      }
    }
    windows.push({ ...w });
  }

  return windows.map((w) => {
    const startSec = Number((w.startFrame * 0.04).toFixed(2));
    const endSec = Number(Math.min(totalDur, w.endFrame * 0.04).toFixed(2));
    const feat = analyzeAcousticFeatures(pcm, startSec, endSec, sampleRate);
    return { startSec, endSec, ...feat };
  });
}

function buildKhmerSpeakerName(
  gender: "female" | "male",
  ageGroup: SttSpeakerInfo["ageGroup"],
  idx: number,
  dramaNaming: boolean,
  roleCounter: Map<string, number>
): string {
  const khDigits = ["១", "២", "៣", "៤", "៥", "៦", "៧", "៨"];
  const baseLabel =
    ageGroup === "child"
      ? gender === "female"
        ? "ក្មេងស្រី"
        : "ក្មេងប្រុស"
      : ageGroup === "teen"
      ? gender === "female"
        ? "យុវតី"
        : "យុវជន"
      : ageGroup === "senior"
      ? gender === "female"
        ? "លោកយាយ"
        : "លោកតា"
      : dramaNaming
      ? gender === "female"
        ? "តួស្រី"
        : "តួប្រុស"
      : gender === "female"
      ? "តួអង្គស្រី"
      : "តួអង្គប្រុស";
  const count = (roleCounter.get(baseLabel) || 0) + 1;
  roleCounter.set(baseLabel, count);
  return `${baseLabel} ${khDigits[count - 1] || count || idx + 1}`;
}

export interface ExistingSpeakerHint {
  speakerId?: string;
  speakerLabel?: string;
  gender?: string;
  ageGroup?: string;
}

interface AcousticClusterState {
  info: SttSpeakerInfo;
  pitchSum: number;
  pitchCount: number;
  zcrSum: number;
  lowBandSum: number;
  centroidSum: number;
  centroidCount: number;
  count: number;
}

function createClusterFromTraits(
  idx: number,
  traits: { gender: "female" | "male"; ageGroup: SttSpeakerInfo["ageGroup"] },
  dramaNaming: boolean,
  roleCounter: Map<string, number>,
  existingSpeakers?: ExistingSpeakerHint[],
  usedHintIds?: Set<string>
): AcousticClusterState {
  let reusedHint: ExistingSpeakerHint | undefined;
  if (Array.isArray(existingSpeakers) && existingSpeakers.length > 0 && usedHintIds) {
    reusedHint = existingSpeakers.find((h) => {
      const hid = String(h.speakerId || h.speakerLabel || "").trim();
      if (!hid || usedHintIds.has(hid)) return false;
      const hg = String(h.gender || "").toLowerCase();
      const gOk = !hg || hg === "unknown" || hg === traits.gender;
      const ha = String(h.ageGroup || "").toLowerCase();
      const aOk = !ha || ha === traits.ageGroup;
      return gOk && aOk;
    });
    if (!reusedHint) {
      reusedHint = existingSpeakers.find((h) => {
        const hid = String(h.speakerId || h.speakerLabel || "").trim();
        if (!hid || usedHintIds.has(hid)) return false;
        const hg = String(h.gender || "").toLowerCase();
        return !hg || hg === "unknown" || hg === traits.gender;
      });
    }
    if (reusedHint) {
      const hid = String(reusedHint.speakerId || reusedHint.speakerLabel || "").trim();
      if (hid) usedHintIds.add(hid);
    }
  }

  const assignedId =
    reusedHint?.speakerId && String(reusedHint.speakerId).trim()
      ? String(reusedHint.speakerId).trim()
      : `spk_${idx + 1}`;
  const generatedName = buildKhmerSpeakerName(
    traits.gender,
    traits.ageGroup,
    idx,
    dramaNaming,
    roleCounter
  );
  const assignedName =
    reusedHint?.speakerLabel && String(reusedHint.speakerLabel).trim()
      ? String(reusedHint.speakerLabel).trim()
      : generatedName;

  const info: SttSpeakerInfo = {
    id: assignedId,
    name: assignedName,
    color: SPEAKER_COLORS[idx % SPEAKER_COLORS.length],
    gender: traits.gender,
    ageGroup: traits.ageGroup,
  };
  return {
    info,
    pitchSum: 0,
    pitchCount: 0,
    zcrSum: 0,
    lowBandSum: 0,
    centroidSum: 0,
    centroidCount: 0,
    count: 0,
  };
}

function addWindowToCluster(cl: AcousticClusterState, w: RawVadWindow): void {
  if (w.medianPitchHz > 0) {
    cl.pitchSum += w.medianPitchHz;
    cl.pitchCount++;
  }
  cl.zcrSum += w.zcr;
  cl.lowBandSum += w.lowBandRatio;
  if (typeof w.spectralCentroidHz === "number" && w.spectralCentroidHz > 0) {
    cl.centroidSum += w.spectralCentroidHz;
    cl.centroidCount++;
  }
  cl.count++;
}

function scoreWindowAgainstCluster(
  w: RawVadWindow,
  wTraits: { gender: "female" | "male"; ageGroup: SttSpeakerInfo["ageGroup"] },
  cl: AcousticClusterState
): number | null {
  const avgPitch = cl.pitchCount > 0 ? cl.pitchSum / cl.pitchCount : 0;
  const avgZcr = cl.zcrSum / Math.max(1, cl.count);
  const avgLowBand = cl.lowBandSum / Math.max(1, cl.count);
  const avgCentroid = cl.centroidCount > 0 ? cl.centroidSum / cl.centroidCount : 0;

  let dist =
    Math.abs(w.zcr - avgZcr) * 34 +
    Math.abs(w.lowBandRatio - avgLowBand) * 5.2;

  if (w.medianPitchHz > 0 && avgPitch > 0) {
    const stDist = pitchSemitoneDistance(w.medianPitchHz, avgPitch);
    // Never merge voices separated by >= 4.4 semitones (~clear speaker/gender jump)
    if (stDist >= 4.4) return null;
    if (
      (w.medianPitchHz < 142 || w.medianPitchHz > 188) &&
      wTraits.gender !== cl.info.gender
    ) {
      return null;
    }
    // Keep distinct same-gender voices separate when both pitch and timbre/formant diverge
    const centroidRatio =
      typeof w.spectralCentroidHz === "number" && w.spectralCentroidHz > 0 && avgCentroid > 0
        ? Math.max(w.spectralCentroidHz / avgCentroid, avgCentroid / w.spectralCentroidHz)
        : 1;
    if (
      stDist >= 3.0 &&
      (Math.abs(w.lowBandRatio - avgLowBand) >= 0.14 ||
        centroidRatio >= 1.24 ||
        Math.abs(w.zcr - avgZcr) >= 0.032)
    ) {
      return null;
    }
    // Keep distinct age tiers separate when pitch/timbre clearly diverges (e.g., child vs adult/senior)
    if (
      wTraits.ageGroup !== cl.info.ageGroup &&
      (wTraits.ageGroup === "child" ||
        cl.info.ageGroup === "child" ||
        wTraits.ageGroup === "senior" ||
        cl.info.ageGroup === "senior") &&
      stDist >= 2.6
    ) {
      return null;
    }
    dist += stDist * 1.2;
    if (centroidRatio > 1.1) {
      dist += (centroidRatio - 1) * 4.5;
    }
  } else {
    if (wTraits.gender !== cl.info.gender) return null;
  }

  return dist < 5.8 ? dist : null;
}

export function clusterSpeakersFromWindows(
  windows: RawVadWindow[],
  diarize: boolean,
  dramaNaming = false,
  existingSpeakers?: ExistingSpeakerHint[]
): {
  assignments: SttSpeakerInfo[];
  speakers: SttSpeakerInfo[];
} {
  if (!diarize || windows.length === 0) {
    const soloTraits =
      windows.length > 0
        ? inferAcousticSpeakerTraits(windows[0])
        : { gender: "female" as const, ageGroup: "adult" as const, confidence: 0.5 };
    const soloCounter = new Map<string, number>();
    const soloHint = Array.isArray(existingSpeakers) ? existingSpeakers[0] : undefined;
    const solo: SttSpeakerInfo = {
      id: soloHint?.speakerId?.trim() || "spk_1",
      name:
        soloHint?.speakerLabel?.trim() ||
        buildKhmerSpeakerName(
          soloTraits.gender,
          soloTraits.ageGroup,
          0,
          dramaNaming,
          soloCounter
        ),
      color: SPEAKER_COLORS[0],
      gender: soloTraits.gender,
      ageGroup: soloTraits.ageGroup,
    };
    return {
      assignments: windows.map(() => solo),
      speakers: [solo],
    };
  }

  const clusters: AcousticClusterState[] = [];
  const assignments: SttSpeakerInfo[] = [];
  const roleCounter = new Map<string, number>();
  const usedHintIds = new Set<string>();

  for (const w of windows) {
    let matched: AcousticClusterState | null = null;
    let bestScore = Infinity;
    const wTraits = inferAcousticSpeakerTraits(w);

    for (const cl of clusters) {
      const score = scoreWindowAgainstCluster(w, wTraits, cl);
      if (score !== null && score < bestScore) {
        bestScore = score;
        matched = cl;
      }
    }

    if (!matched) {
      if (clusters.length >= 8) {
        let fallback = clusters[0];
        let minDist = Infinity;
        for (const cl of clusters) {
          const avgPitch = cl.pitchCount > 0 ? cl.pitchSum / cl.pitchCount : 160;
          const stDist =
            w.medianPitchHz > 0 && avgPitch > 0
              ? pitchSemitoneDistance(w.medianPitchHz, avgPitch)
              : Math.abs(w.lowBandRatio - cl.lowBandSum / Math.max(1, cl.count)) * 10;
          if (stDist < minDist) {
            minDist = stDist;
            fallback = cl;
          }
        }
        matched = fallback;
      } else {
        matched = createClusterFromTraits(
          clusters.length,
          wTraits,
          dramaNaming,
          roleCounter,
          existingSpeakers,
          usedHintIds
        );
        clusters.push(matched);
      }
    }

    addWindowToCluster(matched, w);
    assignments.push(matched.info);
  }

  return {
    assignments,
    speakers: clusters.map((c) => c.info),
  };
}

export interface PhraseSpeakerRefinable {
  startSec: number;
  endSec: number;
  speakerId?: string;
  speakerLabel?: string;
  gender?: "male" | "female" | "unknown";
  ageGroup?: SttSpeakerInfo["ageGroup"];
}

/**
 * Verifies every phrase against raw WAV PCM acoustics so consecutive sub-phrases split from
 * a longer turn NEVER keep the wrong character when another speaker chimes in.
 */
export function refinePhraseSpeakersWithWavAcoustics<T extends PhraseSpeakerRefinable>(
  wavBuf: Buffer,
  phrases: T[],
  baseOffsetSec = 0,
  existingSpeakers?: ExistingSpeakerHint[],
  dramaNaming = false
): T[] {
  if (!wavBuf || phrases.length === 0) return phrases;

  const clusters: AcousticClusterState[] = [];
  const keyToCluster = new Map<string, AcousticClusterState>();
  const roleCounter = new Map<string, number>();
  const usedHintIds = new Set<string>();

  // Seed role counts from existingSpeakers so newly spawned characters don't reuse occupied generic numbers
  if (Array.isArray(existingSpeakers)) {
    for (const h of existingSpeakers) {
      const hg = h.gender === "male" || h.gender === "female" ? h.gender : "female";
      const ha = h.ageGroup || "adult";
      const rk = `${hg}:${ha}`;
      roleCounter.set(rk, (roleCounter.get(rk) || 0) + 1);
    }
  }

  const out: T[] = [];
  for (let i = 0; i < phrases.length; i++) {
    const p = phrases[i];
    const localStart = Math.max(0, p.startSec - baseOffsetSec);
    const localEnd = Math.max(localStart + 0.35, p.endSec - baseOffsetSec);
    const extracted = extractPcmWindowFromWavBuffer(wavBuf, localStart, localEnd);
    const key = String(p.speakerId || p.speakerLabel || `S${i + 1}`).trim() || `S${i + 1}`;

    if (!extracted || extracted.pcm.length < extracted.sampleRate * 0.38) {
      out.push(p);
      continue;
    }

    const feat = analyzeAcousticFeatures(
      extracted.pcm,
      0,
      extracted.pcm.length / extracted.sampleRate,
      extracted.sampleRate
    );
    if (feat.rms < 0.004 || feat.medianPitchHz <= 0) {
      out.push(p);
      continue;
    }

    const w: RawVadWindow = { startSec: localStart, endSec: localEnd, ...feat };
    const wTraits = inferAcousticSpeakerTraits(w);
    const anchorCluster = keyToCluster.get(key);

    if (!anchorCluster) {
      // First phrase seen for this LLM/STT speaker key: register acoustic signature
      const initGender =
        p.gender === "male" || p.gender === "female" ? p.gender : wTraits.gender;
      const initAge = p.ageGroup || wTraits.ageGroup;
      const candidateId = p.speakerId?.trim() || key;
      const newCluster: AcousticClusterState = {
        info: {
          id: candidateId,
          name:
            p.speakerLabel?.trim() ||
            buildKhmerSpeakerName(initGender, initAge, clusters.length, dramaNaming, roleCounter),
          color: SPEAKER_COLORS[clusters.length % SPEAKER_COLORS.length],
          gender: initGender,
          ageGroup: initAge,
        },
        pitchSum: 0,
        pitchCount: 0,
        zcrSum: 0,
        lowBandSum: 0,
        centroidSum: 0,
        centroidCount: 0,
        count: 0,
      };
      // Mark matching existingSpeaker hint as claimed by this active cluster so diverged voices don't reuse it
      if (Array.isArray(existingSpeakers)) {
        const normLabel = newCluster.info.name.trim().toLowerCase();
        for (const h of existingSpeakers) {
          const hid = String(h.speakerId || h.speakerLabel || "").trim();
          const hLabel = String(h.speakerLabel || "").trim().toLowerCase();
          if (
            (h.speakerId && h.speakerId.trim() === candidateId) ||
            (hLabel && hLabel === normLabel)
          ) {
            if (hid) usedHintIds.add(hid);
          }
        }
      }
      addWindowToCluster(newCluster, w);
      clusters.push(newCluster);
      keyToCluster.set(key, newCluster);
      out.push({
        ...p,
        speakerId: newCluster.info.id,
        speakerLabel: newCluster.info.name,
        gender: newCluster.info.gender,
        ageGroup: newCluster.info.ageGroup,
      });
      continue;
    }

    // Check if this phrase still matches the anchor acoustic profile of its labeled speaker
    const anchorScore = scoreWindowAgainstCluster(w, wTraits, anchorCluster);
    if (anchorScore !== null) {
      addWindowToCluster(anchorCluster, w);
      out.push({
        ...p,
        speakerId: anchorCluster.info.id,
        speakerLabel: anchorCluster.info.name,
        gender: anchorCluster.info.gender,
        ageGroup: anchorCluster.info.ageGroup,
      });
      continue;
    }

    // Diverged! Look for another cluster in this clip that matches cleanly
    let bestOther: AcousticClusterState | null = null;
    let bestOtherScore = Infinity;
    for (const cl of clusters) {
      const sc = scoreWindowAgainstCluster(w, wTraits, cl);
      if (sc !== null && sc < bestOtherScore) {
        bestOtherScore = sc;
        bestOther = cl;
      }
    }

    if (!bestOther && clusters.length < 8) {
      // Spawn a distinct character speaker because this phrase clearly came from a different voice
      const existingIds = new Set(clusters.map((c) => c.info.id));
      bestOther = createClusterFromTraits(
        clusters.length,
        wTraits,
        dramaNaming,
        roleCounter,
        existingSpeakers,
        usedHintIds
      );
      if (!bestOther.info.id || existingIds.has(bestOther.info.id) || /^spk_\d+$/i.test(bestOther.info.id)) {
        // Keep matched existing speakerId (e.g. "S2"), only normalize auto-generated "spk_*" IDs to non-colliding "S*"
        const matchedExistingId =
          bestOther.info.id && !/^spk_\d+$/i.test(bestOther.info.id) && !existingIds.has(bestOther.info.id);
        if (!matchedExistingId) {
          let bump = clusters.length + 1;
          let nextId = `S${bump}`;
          while (existingIds.has(nextId)) {
            bump++;
            nextId = `S${bump}`;
          }
          bestOther.info.id = nextId;
        }
      }
      clusters.push(bestOther);
    }

    if (bestOther) {
      addWindowToCluster(bestOther, w);
      out.push({
        ...p,
        speakerId: bestOther.info.id,
        speakerLabel: bestOther.info.name,
        gender: bestOther.info.gender,
        ageGroup: bestOther.info.ageGroup,
      });
    } else {
      out.push({
        ...p,
        speakerId: anchorCluster.info.id,
        speakerLabel: anchorCluster.info.name,
        gender: anchorCluster.info.gender,
        ageGroup: anchorCluster.info.ageGroup,
      });
    }
  }

  return out;
}

function cleanWhisperTranscriptText(raw: string): string {
  return sanitizeTranscriptText(raw);
}

function segmentSafeUnits(text: string): string[] {
  return segmentTextTokensPreserveAll(text);
}

export function splitTextByWordsLimit(
  text: string,
  startSec: number,
  endSec: number,
  maxWordsPerLine: number,
  options?: { keepMultiSentence?: boolean }
): Array<{ startSec: number; endSec: number; text: string }> {
  const clean = text.trim();
  if (!clean) return [];

  if (options?.keepMultiSentence && (!maxWordsPerLine || maxWordsPerLine <= 0)) {
    return [{ startSec, endSec, text: clean }];
  }

  // Always split explicit multi-sentence output at sentence boundaries unless keepMultiSentence is set
  const sentenceParts = options?.keepMultiSentence
    ? [clean]
    : clean
        .replace(/([។៕。！？]+)/g, "$1\n")
        .replace(/([.!?]+)\s+/g, "$1\n")
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean);

  const chunks: string[] = [];
  for (const part of sentenceParts) {
    if (!maxWordsPerLine || maxWordsPerLine <= 0) {
      chunks.push(part);
      continue;
    }

    const isCjkOrKhmer = /[\u1780-\u17FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]/.test(part);
    if (!isCjkOrKhmer && /\s/.test(part)) {
      const words = part.split(/\s+/).filter(Boolean);
      if (words.length <= maxWordsPerLine) {
        chunks.push(part);
        continue;
      }
      for (let i = 0; i < words.length; i += maxWordsPerLine) {
        chunks.push(words.slice(i, i + maxWordsPerLine).join(" "));
      }
      continue;
    }

    const charCap = /[\u1780-\u17FF]/.test(part)
      ? Math.max(24, maxWordsPerLine * 5)
      : Math.max(12, maxWordsPerLine * 3);
    if (part.length <= charCap) {
      chunks.push(part);
      continue;
    }

    const units = segmentSafeUnits(part);
    let current = "";
    for (const unit of units) {
      if (!current) {
        current = unit.trimStart();
      } else if (current.length + unit.length <= charCap) {
        current += unit;
      } else {
        if (current.trim()) chunks.push(current.trim());
        current = unit.trimStart();
      }
    }
    if (current.trim()) chunks.push(current.trim());
  }

  if (chunks.length <= 1) {
    const safeStart = Number(Math.max(0, startSec).toFixed(2));
    const safeEnd = Number(Math.max(safeStart + 0.3, endSec).toFixed(2));
    return [{ startSec: safeStart, endSec: safeEnd, text: chunks[0] || clean }];
  }

  const gapSec = 0.04;
  const totalGaps = gapSec * (chunks.length - 1);
  const rawSpan = Math.max(0.4 * chunks.length, endSec - startSec);
  const dur = Math.max(0.35 * chunks.length, rawSpan - totalGaps);
  const totalChars = Math.max(1, chunks.reduce((s, c) => s + c.length, 0));
  let cursor = Math.max(0, startSec);
  return chunks.map((chunk, idx) => {
    const share = (chunk.length / totalChars) * dur;
    const segStart = Number(cursor.toFixed(2));
    const targetEnd =
      idx === chunks.length - 1
        ? Math.max(segStart + 0.3, endSec)
        : cursor + share;
    const segEnd = Number(Math.max(segStart + 0.3, targetEnd).toFixed(2));
    cursor = Number((segEnd + gapSec).toFixed(2));
    return { startSec: segStart, endSec: segEnd, text: chunk };
  });
}

/**
 * Guarantees sequential STT phrase segments never overlap on timestamps.
 */
export function enforceNonOverlappingSttSegments<
  T extends { startSec: number; endSec: number }
>(segments: T[], minGapSec = 0.06, minDurationSec = 0.35): T[] {
  if (segments.length === 0) return [];
  const indexed = segments.map((seg, idx) => ({ seg, idx }));
  indexed.sort((a, b) => a.seg.startSec - b.seg.startSec || a.idx - b.idx);
  const out: T[] = [];
  for (const { seg } of indexed) {
    const rawDur = Math.max(minDurationSec, seg.endSec - seg.startSec);
    let start = Math.max(0, seg.startSec);
    if (out.length > 0) {
      const prev = out[out.length - 1];
      const minStart = Number((prev.endSec + minGapSec).toFixed(2));
      if (start < minStart) {
        start = minStart;
      }
    }
    const safeStart = Number(start.toFixed(2));
    const safeEnd = Number((safeStart + rawDur).toFixed(2));
    out.push({
      ...seg,
      startSec: safeStart,
      endSec: safeEnd,
    });
  }
  return out;
}

const translationCache = new Map<string, string>();
const BROWSER_UA =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36";

function mapGoogleLangCode(code: string): string {
  switch (code) {
    case "auto":
      return "auto";
    case "zh":
    case "zh-CN":
      return "zh-CN";
    case "zh-TW":
      return "zh-TW";
    case "km":
      return "km";
    case "en":
      return "en";
    case "th":
      return "th";
    case "vi":
      return "vi";
    case "ja":
      return "ja";
    case "ko":
      return "ko";
    case "tl":
    case "fil":
      return "tl";
    case "id":
      return "id";
    case "ms":
      return "ms";
    case "hi":
      return "hi";
    case "fr":
      return "fr";
    case "es":
      return "es";
    default:
      return "auto";
  }
}

function mapMyMemoryLang(code: string): string {
  switch (code) {
    case "zh":
    case "zh-CN":
      return "zh-CN";
    case "km":
      return "km";
    case "en":
      return "en";
    case "th":
      return "th";
    case "vi":
      return "vi";
    case "ja":
      return "ja";
    case "ko":
      return "ko";
    case "tl":
    case "fil":
      return "tl";
    case "id":
      return "id";
    case "ms":
      return "ms";
    case "hi":
      return "hi";
    case "fr":
      return "fr";
    case "es":
      return "es";
    default:
      return "en";
  }
}

export function detectTextLanguageHint(
  text: string
): "km" | "zh" | "en" | "th" | "vi" | "ja" | "ko" {
  const det = detectDetailedLanguage(text);
  if (
    det.code === "km" ||
    det.code === "zh" ||
    det.code === "en" ||
    det.code === "th" ||
    det.code === "vi" ||
    det.code === "ja" ||
    det.code === "ko"
  ) {
    return det.code;
  }
  return "en";
}

function cleanTranslatedOutput(raw: string, targetLang: string): string {
  const text = String(raw || "").trim();
  if (!text) return "";
  if (targetLang === "km") {
    return normalizeKhmerOrthography(text);
  }
  return text.replace(/\s{2,}/g, " ").trim();
}

function isUntranslatedTargetOutput(
  sourceText: string,
  translatedText: string,
  targetLang: string
): boolean {
  const cleanSrc = sourceText.trim();
  const cleanOut = translatedText.trim();
  if (!cleanOut) return true;
  const srcLang = detectTextLanguageHint(cleanSrc);
  if (srcLang === targetLang) return false;
  // Numeric / symbolic tokens stay valid even without Khmer letters
  if (/^[\d\s.,:%$€£¥+-]+$/.test(cleanSrc)) return false;
  if (targetLang === "km" && !/[\u1780-\u17FF]/.test(cleanOut)) {
    return true;
  }
  if (cleanOut.toLowerCase() === cleanSrc.toLowerCase()) {
    return true;
  }
  return false;
}

function stripArtificialTerminalPunctuation(source: string, translated: string): string {
  const hadTerminal = /[.!?。！？។]$/.test(source.trim());
  if (hadTerminal) return translated;
  return translated.replace(/[។.]+$/, "").trim();
}

const EXACT_FAITHFUL_KHMER_MAP: Record<string, string> = {
  // High-frequency Chinese affirmations, pronouns, and short spoken expressions (no extra words)
  是的: "បាទ",
  是: "បាទ",
  对: "ត្រូវ",
  对的: "ត្រូវ",
  好的: "បាទ",
  好: "ល្អ",
  嗯: "អឹម",
  我: "ខ្ញុំ",
  你: "អ្នក",
  您: "លោកអ្នក",
  他: "គាត់",
  她: "នាង",
  它: "វា",
  我们: "ពួកយើង",
  咱们: "ពួកយើង",
  你们: "ពួកអ្នក",
  他们: "ពួកគេ",
  她们: "ពួកគេ",
  不是: "មិនមែនទេ",
  不对: "មិនត្រូវទេ",
  没有: "គ្មាន",
  没: "គ្មាន",
  有: "មាន",
  知道: "ដឹង",
  不知道: "មិនដឹងទេ",
  明白: "យល់",
  不明白: "មិនយល់ទេ",
  谢谢: "អរគុណ",
  多谢: "អរគុណ",
  对不起: "សុំទោស",
  抱歉: "សុំទោស",
  没关系: "មិនអីទេ",
  你好: "សួស្តី",
  您好: "សួស្តី",
  再见: "លាហើយ",
  可以: "បាន",
  不可以: "មិនបានទេ",
  行: "បាន",
  不行: "មិនបានទេ",
  什么: "អ្វី",
  谁: "អ្នកណា",
  哪儿: "ឯណា",
  哪里: "ឯណា",
  为什么: "ហេតុអ្វី",
  怎么: "យ៉ាងម៉េច",
  等一下: "ចាំបន្តិច",
  等等: "ចាំសិន",
  走吧: "តោះទៅ",
  过来: "មកនេះ",
  快点: "លឿនឡើង",
  真的吗: "ពិតមែនឬ",
  真的: "ពិតមែន",
  当然: "ពិតណាស់",
  为什么不: "ហេតុអ្វីមិន",
  不要: "កុំ",
  别: "កុំ",
  是吗: "មែនឬ",
  // English equivalents
  yes: "បាទ",
  yeah: "បាទ",
  yep: "បាទ",
  no: "ទេ",
  nope: "ទេ",
  i: "ខ្ញុំ",
  me: "ខ្ញុំ",
  you: "អ្នក",
  we: "ពួកយើង",
  they: "ពួកគេ",
  he: "គាត់",
  she: "នាង",
  ok: "យល់ព្រម",
  okay: "យល់ព្រម",
  thanks: "អរគុណ",
  "thank you": "អរគុណ",
  sorry: "សុំទោស",
  hello: "សួស្តី",
  hi: "សួស្តី",
  goodbye: "លាហើយ",
  bye: "លាហើយ",
  why: "ហេតុអ្វី",
  what: "អ្វី",
  who: "អ្នកណា",
  where: "ឯណា",
  wait: "ចាំសិន",
};

export function resolveExactFaithfulKhmer(sourceText: string): string | null {
  const raw = String(sourceText || "").trim();
  if (!raw) return null;
  const hasQuestion = /[?？]$/.test(raw);
  const stripped = raw
    .replace(/^[「『"'\s（(]+/, "")
    .replace(/[」』"'\s）)。！？.!?,，、；;]+$/g, "")
    .trim();
  if (!stripped) return null;

  const lookup = /^[a-zA-Z\s]+$/.test(stripped)
    ? stripped.toLowerCase().replace(/\s+/g, " ")
    : stripped;
  const matched = EXACT_FAITHFUL_KHMER_MAP[lookup];
  if (!matched) return null;
  if (hasQuestion && !matched.endsWith("?")) {
    return normalizeKhmerOrthography(`${matched}?`);
  }
  return normalizeKhmerOrthography(matched);
}

/**
 * Keeps faithful Khmer translations faithful to original spoken words without MT padding,
 * slash alternatives ("បាទ/ចាស"), or unstated honorific prefixes ("ខ្ញុំបាទ").
 */
export function normalizeFaithfulKhmerTranslation(
  sourceText: string,
  translatedText: string,
  targetLang = "km"
): string {
  const cleanSrc = String(sourceText || "").trim();
  const cleanOut = String(translatedText || "").trim();
  if (targetLang !== "km") return cleanOut;

  const exact = resolveExactFaithfulKhmer(cleanSrc);
  if (exact) return exact;

  if (!cleanOut) return "";
  let out = stripArtificialTerminalPunctuation(cleanSrc, cleanOut);

  // Remove Google Translate slash alternatives when the source had no slash
  if (!cleanSrc.includes("/") && !/还是|或者|\bor\b/i.test(cleanSrc)) {
    out = out.replace(/([\u1780-\u17FF]+)\s*\/\s*[\u1780-\u17FF]+/g, "$1");
  }

  // Keep simple first-person pronoun "ខ្ញុំ" without MT honorific padding when source has bare 我 / I / me
  if (
    (/我/.test(cleanSrc) && !/(?:先生|大人|在下|鄙人|草民|奴才|属下|末将|臣)/.test(cleanSrc)) ||
    /^(?:i|me)(?:\b|[\s,.!?])/i.test(cleanSrc)
  ) {
    out = out.replace(/(?:ខ្ញុំបាទ|នាងខ្ញុំ)/g, "ខ្ញុំ");
  }

  return normalizeKhmerOrthography(out);
}

function parseClients5BatchResponse(json: unknown, expectedCount: number): string[] | null {
  if (!Array.isArray(json) || json.length !== expectedCount) return null;
  const results: string[] = [];
  for (const item of json) {
    if (typeof item === "string") {
      results.push(item.trim());
    } else if (Array.isArray(item) && typeof item[0] === "string") {
      results.push(item[0].trim());
    } else {
      return null;
    }
  }
  return results;
}

function prepareTextForTranslation(raw: string): string {
  const clean = raw.trim();
  if (!clean) return "";
  if (/[.!?。！？។]$/.test(clean)) return clean;
  // Do not inject artificial sentence-ending punctuation on short words/phrases (e.g. "是的", "我")
  if (clean.length <= 12) return clean;
  if (/[\u4E00-\u9FFF\u3040-\u30FF]/.test(clean)) return `${clean}。`;
  if (/[\u1780-\u17FF]/.test(clean)) return `${clean}។`;
  return `${clean}.`;
}

/**
 * Splits long passages into <= maxChars chunks along sentence and word boundaries
 * so long speech-to-text transcripts never lose trailing words.
 */
function chunkTextForTranslation(text: string, maxChars: number): string[] {
  const clean = text.trim();
  if (!clean) return [];
  if (clean.length <= maxChars) return [clean];

  const tokens = segmentTextTokensPreserveAll(clean);
  const chunks: string[] = [];
  let current = "";
  for (const tok of tokens) {
    if (current.length + tok.length > maxChars && current.trim()) {
      chunks.push(current.trim());
      current = tok.trimStart();
    } else {
      current += tok;
    }
  }
  if (current.trim()) chunks.push(current.trim());
  return chunks.length > 0 ? chunks : [clean];
}

async function translateBatchViaClients5(
  texts: string[],
  srcCode: string,
  dstCode: string
): Promise<string[] | null> {
  if (texts.length === 0) return [];
  const url = `https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl=${encodeURIComponent(
    srcCode
  )}&tl=${encodeURIComponent(dstCode)}`;
  const prepared = texts.map(prepareTextForTranslation);
  const body = prepared.map((q) => `q=${encodeURIComponent(q)}`).join("&");
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
        "User-Agent": BROWSER_UA,
      },
      body,
      signal: AbortSignal.timeout(5500),
    });
    if (!res.ok) return null;
    const json = await res.json();
    const parsed = parseClients5BatchResponse(json, texts.length);
    if (!parsed) return null;
    return parsed.map((line, i) => {
      const cleaned = normalizeFaithfulKhmerTranslation(
        texts[i],
        cleanTranslatedOutput(line, dstCode),
        dstCode
      );
      if (isUntranslatedTargetOutput(texts[i], cleaned, dstCode)) {
        return "";
      }
      return cleaned;
    });
  } catch {
    return null;
  }
}

async function translateSingleViaGtxRaw(
  chunk: string,
  srcCode: string,
  dstCode: string
): Promise<string | null> {
  try {
    const url = `https://translate.googleapis.com/translate_a/single?client=gtx&sl=${encodeURIComponent(
      srcCode
    )}&tl=${encodeURIComponent(dstCode)}&dt=t&q=${encodeURIComponent(chunk)}`;
    const res = await fetch(url, {
      headers: { "User-Agent": BROWSER_UA },
      signal: AbortSignal.timeout(5500),
    });
    if (!res.ok) return null;
    const json = (await res.json()) as unknown[];
    if (!Array.isArray(json) || !Array.isArray(json[0])) return null;
    const parts = (json[0] as unknown[])
      .map((row) => (Array.isArray(row) && typeof row[0] === "string" ? row[0] : ""))
      .join("");
    const cleaned = normalizeFaithfulKhmerTranslation(
      chunk,
      cleanTranslatedOutput(parts, dstCode),
      dstCode
    );
    if (isUntranslatedTargetOutput(chunk, cleaned, dstCode)) return null;
    return cleaned || null;
  } catch {
    return null;
  }
}

async function translateSingleViaGtx(
  clean: string,
  srcCode: string,
  dstCode: string
): Promise<string | null> {
  const chunks = chunkTextForTranslation(clean, 1400);
  if (chunks.length === 1) {
    return translateSingleViaGtxRaw(chunks[0], srcCode, dstCode);
  }
  const outParts: string[] = [];
  for (const ch of chunks) {
    const tr = await translateSingleViaGtxRaw(ch, srcCode, dstCode);
    if (!tr) return null;
    outParts.push(tr);
  }
  return cleanTranslatedOutput(outParts.join(" "), dstCode) || null;
}

async function translateSingleViaMyMemoryRaw(
  chunk: string,
  srcPair: string,
  dstPair: string,
  targetLang: string
): Promise<string | null> {
  try {
    const url = `https://api.mymemory.translated.net/get?q=${encodeURIComponent(
      chunk
    )}&langpair=${encodeURIComponent(`${srcPair}|${dstPair}`)}`;
    const res = await fetch(url, { signal: AbortSignal.timeout(5000) });
    if (!res.ok) return null;
    const json = (await res.json()) as {
      responseData?: { translatedText?: string };
    };
    const translated = String(json?.responseData?.translatedText || "").trim();
    if (!translated || /MYMEMORY WARNING/i.test(translated)) return null;
    const cleaned = normalizeFaithfulKhmerTranslation(
      chunk,
      cleanTranslatedOutput(translated, targetLang),
      targetLang
    );
    if (isUntranslatedTargetOutput(chunk, cleaned, targetLang)) return null;
    return cleaned;
  } catch {
    return null;
  }
}

async function translateSingleViaMyMemory(
  clean: string,
  effectiveSrc: string,
  targetLang: string
): Promise<string | null> {
  const srcPair = mapMyMemoryLang(effectiveSrc);
  const dstPair = mapMyMemoryLang(targetLang);
  if (srcPair === dstPair) return clean;
  const chunks = chunkTextForTranslation(clean, 420);
  if (chunks.length === 1) {
    return translateSingleViaMyMemoryRaw(chunks[0], srcPair, dstPair, targetLang);
  }
  const outParts: string[] = [];
  for (const ch of chunks) {
    const tr = await translateSingleViaMyMemoryRaw(ch, srcPair, dstPair, targetLang);
    if (!tr) return null;
    outParts.push(tr);
  }
  return cleanTranslatedOutput(outParts.join(" "), targetLang) || null;
}

function storeTranslationCache(cacheKey: string, value: string): void {
  if (!value) return;
  if (translationCache.size > 4000) {
    const first = translationCache.keys().next().value;
    if (first) translationCache.delete(first);
  }
  translationCache.set(cacheKey, value);
}

export async function translateSingleKeyless(
  text: string,
  sourceLang: string,
  targetLang: string
): Promise<string> {
  const clean = text.trim();
  if (!clean) return "";
  if (targetLang === "km") {
    const exact = resolveExactFaithfulKhmer(clean);
    if (exact) return exact;
  }
  const effectiveSrc =
    sourceLang === "auto" ? detectTextLanguageHint(clean) : sourceLang;
  if (effectiveSrc === targetLang) {
    return targetLang === "km" ? normalizeKhmerOrthography(clean) : clean;
  }

  const srcGoogle = mapGoogleLangCode(sourceLang === "auto" ? "auto" : effectiveSrc);
  const dstGoogle = mapGoogleLangCode(targetLang);
  const cacheKey = `${srcGoogle}|${dstGoogle}|${clean}`;
  const cached = translationCache.get(cacheKey);
  if (cached) return cached;

  // Chunk long inputs (>1400 chars) so every sentence and word is translated completely
  if (clean.length > 1400) {
    const chunks = chunkTextForTranslation(clean, 1200);
    const translatedChunks = await Promise.all(
      chunks.map((c) => translateSingleKeyless(c, sourceLang, targetLang))
    );
    const joined = cleanTranslatedOutput(translatedChunks.join(" "), targetLang);
    if (joined) storeTranslationCache(cacheKey, joined);
    return joined || clean;
  }

  const viaClients5 = await translateBatchViaClients5([clean], srcGoogle, dstGoogle);
  if (viaClients5?.[0]) {
    const normalized = normalizeFaithfulKhmerTranslation(clean, viaClients5[0], targetLang);
    storeTranslationCache(cacheKey, normalized);
    return normalized;
  }

  const viaGtx = await translateSingleViaGtx(clean, srcGoogle, dstGoogle);
  if (viaGtx) {
    const normalized = normalizeFaithfulKhmerTranslation(clean, viaGtx, targetLang);
    storeTranslationCache(cacheKey, normalized);
    return normalized;
  }

  const viaMm = await translateSingleViaMyMemory(clean, effectiveSrc, targetLang);
  if (viaMm) {
    const normalized = normalizeFaithfulKhmerTranslation(clean, viaMm, targetLang);
    storeTranslationCache(cacheKey, normalized);
    return normalized;
  }

  return clean;
}

export async function translateLinesKeylessBatch(
  items: Array<{ id: string; text: string }>,
  sourceLang = "auto",
  targetLang = "km"
): Promise<Map<string, string>> {
  const out = new Map<string, string>();
  if (items.length === 0) return out;

  const dstGoogle = mapGoogleLangCode(targetLang);
  const pending: Array<{ id: string; text: string; srcGoogle: string; cacheKey: string }> = [];

  for (const item of items) {
    const clean = item.text.trim();
    if (!clean) {
      out.set(item.id, "");
      continue;
    }
    if (targetLang === "km") {
      const exact = resolveExactFaithfulKhmer(clean);
      if (exact) {
        out.set(item.id, exact);
        continue;
      }
    }
    const hint = sourceLang === "auto" ? detectTextLanguageHint(clean) : sourceLang;
    if (hint === targetLang) {
      out.set(item.id, targetLang === "km" ? normalizeKhmerOrthography(clean) : clean);
      continue;
    }
    // Chunk very long single lines directly so clients5 never silently truncates them
    if (clean.length > 1200) {
      const fullTr = await translateSingleKeyless(clean, sourceLang, targetLang);
      out.set(item.id, fullTr);
      continue;
    }
    const srcGoogle = mapGoogleLangCode(sourceLang === "auto" ? "auto" : hint);
    const cacheKey = `${srcGoogle}|${dstGoogle}|${clean}`;
    const cached = translationCache.get(cacheKey);
    if (cached) {
      out.set(item.id, cached);
      continue;
    }
    pending.push({ id: item.id, text: clean, srcGoogle, cacheKey });
  }

  if (pending.length === 0) return out;

  // Group into batches of up to 14 lines for multi-q clients5 Google Translate (single HTTP call per batch)
  const BATCH_SIZE = 14;
  const fallbackSingles: typeof pending = [];
  const srcForBatch = sourceLang === "auto" ? "auto" : mapGoogleLangCode(sourceLang);

  for (let i = 0; i < pending.length; i += BATCH_SIZE) {
    const slice = pending.slice(i, i + BATCH_SIZE);
    const translatedSlice = await translateBatchViaClients5(
      slice.map((s) => s.text),
      srcForBatch,
      dstGoogle
    );
    if (translatedSlice && translatedSlice.length === slice.length) {
      for (let j = 0; j < slice.length; j++) {
        const val = translatedSlice[j];
        if (val) {
          const normalized = normalizeFaithfulKhmerTranslation(slice[j].text, val, targetLang);
          out.set(slice[j].id, normalized);
          storeTranslationCache(slice[j].cacheKey, normalized);
        } else {
          // Force fallback to GTX / MyMemory when clients5 left text untranslated
          fallbackSingles.push(slice[j]);
        }
      }
    } else {
      fallbackSingles.push(...slice);
    }
  }

  if (fallbackSingles.length > 0) {
    let cursor = 0;
    const workers = Math.min(5, fallbackSingles.length);
    await Promise.all(
      Array.from({ length: workers }, async () => {
        while (cursor < fallbackSingles.length) {
          const entry = fallbackSingles[cursor++];
          const translated = await translateSingleKeyless(
            entry.text,
            sourceLang,
            targetLang
          );
          out.set(entry.id, translated);
        }
      })
    );
  }

  return out;
}

/**
 * Generates COMPLETE 1:1 word translation pairs in exact source order
 * without truncating or cutting any words.
 */
export async function translateWordPairsKeyless(
  items: Array<{ id: string; text: string }>,
  sourceLang = "auto",
  targetLang = "km"
): Promise<Map<string, SttWordPair[]>> {
  const out = new Map<string, SttWordPair[]>();
  if (items.length === 0 || targetLang !== "km") return out;

  const uniqueTokens = new Set<string>();
  const tokenizedById = new Map<string, string[]>();
  for (const item of items) {
    const tokens = segmentSourceWords(item.text);
    tokenizedById.set(item.id, tokens);
    for (const tok of tokens) {
      if (tok && tok.length <= 64) {
        uniqueTokens.add(tok);
      }
    }
  }
  if (uniqueTokens.size === 0) return out;

  const allTokens = Array.from(uniqueTokens);
  const dict = new Map<string, string>();
  const tokensToTranslate: string[] = [];
  for (const tok of allTokens) {
    const exact = resolveExactFaithfulKhmer(tok);
    if (exact) {
      dict.set(tok, exact);
    } else {
      tokensToTranslate.push(tok);
    }
  }

  const TOKEN_BATCH = 48;

  for (let start = 0; start < tokensToTranslate.length; start += TOKEN_BATCH) {
    const batch = tokensToTranslate.slice(start, start + TOKEN_BATCH);
    const tokenMap = await translateLinesKeylessBatch(
      batch.map((tok, idx) => ({ id: `w_${start + idx}`, text: tok })),
      sourceLang,
      targetLang
    );
    batch.forEach((tok, idx) => {
      const rawKm = tokenMap.get(`w_${start + idx}`) || "";
      const normalizedKm = normalizeFaithfulKhmerTranslation(tok, rawKm, "km");
      if (normalizedKm && /[\u1780-\u17FF]/.test(normalizedKm)) {
        dict.set(tok, normalizedKm);
      } else if (/^[\d.,:%$€£¥+-]+$/.test(tok)) {
        dict.set(tok, tok);
      } else if (normalizedKm) {
        dict.set(tok, normalizedKm);
      } else {
        dict.set(tok, tok);
      }
    });
  }

  for (const item of items) {
    const tokens = tokenizedById.get(item.id) || [];
    const pairs: SttWordPair[] = [];
    for (const tok of tokens) {
      const km = dict.get(tok) || tok;
      pairs.push({ src: tok, km });
    }
    if (pairs.length > 0) {
      out.set(item.id, pairs);
    }
  }
  return out;
}

export interface WordByWordKeylessResult {
  originalText: string;
  detectedLanguage: string;
  detectedLanguageLabel: string;
  detectedLanguageNative: string;
  languageConfidence: number;
  scripts: string[];
  segmentedWords: string[];
  wordPairs: SttWordPair[];
  khmerText: string;
}

/**
 * Full-meaning keyless transcription/translation pipeline:
 * 1) Clearly identifies language + scripts
 * 2) Segments all spoken words without dropping any token
 * 3) Translates full passage preserving 100% of original meaning (never summarizing or cutting words)
 * 4) Builds complete 1:1 source-to-Khmer wordPairs in exact spoken order
 */
export async function segmentAndTranslateWordByWordKeyless(
  text: string,
  sourceLang = "auto",
  targetLang = "km"
): Promise<WordByWordKeylessResult> {
  const clean = String(text || "").trim();
  const det = detectDetailedLanguage(clean);
  const resolvedLang =
    sourceLang && sourceLang !== "auto" ? sourceLang.split("-")[0] : det.code;
  const resolvedMeta = getLanguageInfoMeta(resolvedLang);

  if (!clean) {
    return {
      originalText: "",
      detectedLanguage: resolvedLang,
      detectedLanguageLabel: resolvedMeta.labelKh,
      detectedLanguageNative: resolvedMeta.nativeLabel,
      languageConfidence: det.confidence,
      scripts: det.scripts,
      segmentedWords: [],
      wordPairs: [],
      khmerText: "",
    };
  }

  const segmentedWords = segmentSourceWords(clean);
  const sentenceParts = splitTextIntoSentenceBlocks(clean);
  const lineInputs = sentenceParts.map((part, idx) => ({
    id: `seg_${idx}`,
    text: part,
  }));

  const [translatedLinesMap, wordPairsMap] = await Promise.all([
    translateDialogueLinesKeyless(lineInputs, resolvedLang, targetLang, {
      wordByWordStrict: true,
      conversational: false,
    }),
    targetLang === "km"
      ? translateWordPairsKeyless([{ id: "full", text: clean }], resolvedLang, "km")
      : Promise.resolve(new Map<string, SttWordPair[]>()),
  ]);

  const joinedTranslation = lineInputs
    .map((l) => translatedLinesMap.get(l.id) || l.text)
    .filter(Boolean)
    .join(" ");

  const khmerText =
    targetLang === "km"
      ? normalizeKhmerOrthography(joinedTranslation)
      : joinedTranslation.trim();

  return {
    originalText: clean,
    detectedLanguage: resolvedLang,
    detectedLanguageLabel: resolvedMeta.labelKh,
    detectedLanguageNative: resolvedMeta.nativeLabel,
    languageConfidence: det.confidence,
    scripts: det.scripts,
    segmentedWords,
    wordPairs: wordPairsMap.get("full") || [],
    khmerText,
  };
}

function splitTextIntoSentenceBlocks(text: string): string[] {
  const clean = String(text || "").trim();
  if (!clean) return [];
  // Keep each sentence separate so exact short phrases ("是的", "我") never get merged into surrounding prose
  const parts: string[] = [];
  const rawSplits = clean.split(/(?<=[.!?。！？។\n])\s*/u);
  for (const s of rawSplits) {
    const trimmed = s.trim();
    if (!trimmed) continue;
    if (trimmed.length > 280) {
      parts.push(...chunkTextForTranslation(trimmed, 240));
    } else {
      parts.push(trimmed);
    }
  }
  return parts.length > 0 ? parts : [clean];
}

/**
 * Translates sequential dialogue lines while keeping recent preceding phrases in the same
 * request window so pronouns, honorifics, and follow-up meaning carry across phrases even in Keyless mode.
 * When `wordByWordStrict` is true (default for Whisper), preserves exact 1:1 line translation
 * without conversational trimming/merging and enforces Khmer orthography.
 */
export async function translateDialogueLinesKeyless(
  items: Array<{ id: string; text: string }>,
  sourceLang = "auto",
  targetLang = "km",
  options: {
    precedingOriginalLines?: string[];
    previousTranslatedLine?: string;
    conversational?: boolean;
    wordByWordStrict?: boolean;
  } = {}
): Promise<Map<string, string>> {
  const out = new Map<string, string>();
  if (items.length === 0) return out;

  if (options.wordByWordStrict || options.conversational === false) {
    const exactMap = await translateLinesKeylessBatch(items, sourceLang, targetLang);
    if (targetLang === "km") {
      for (const item of items) {
        const val = exactMap.get(item.id) || "";
        exactMap.set(item.id, normalizeFaithfulKhmerTranslation(item.text, val, "km"));
      }
    }
    return exactMap;
  }

  const dstGoogle = mapGoogleLangCode(targetLang);
  const srcForBatch = sourceLang === "auto" ? "auto" : mapGoogleLangCode(sourceLang);
  const seedContext = (options.precedingOriginalLines || [])
    .map((l) => l.replace(/\r?\n+/g, " ").trim())
    .filter(Boolean)
    .slice(-2);

  // Translate in 10-line dialogue windows + 2-line preceding tail via GTX newline-preserving endpoint
  const WINDOW_SIZE = 10;
  let rollingOrigTail: string[] = [...seedContext];
  let prevTranslated = (options.previousTranslatedLine || "").trim();

  for (let i = 0; i < items.length; i += WINDOW_SIZE) {
    const slice = items.slice(i, i + WINDOW_SIZE);
    const cleanedTexts = slice.map((s) => s.text.replace(/\r?\n+/g, " ").trim());
    const needsTranslation = cleanedTexts.some((txt) => {
      if (!txt) return false;
      const hint = sourceLang === "auto" ? detectTextLanguageHint(txt) : sourceLang;
      return hint !== targetLang;
    });

    let sliceResolved: string[] | null = null;
    if (needsTranslation && (rollingOrigTail.length > 0 || slice.length > 1)) {
      const combined = [...rollingOrigTail, ...cleanedTexts];
      if (combined.every((c) => c.length > 0) && combined.join("\n").length <= 1650) {
        const joinedRaw = await translateSingleViaGtx(
          combined.map(prepareTextForTranslation).join("\n"),
          srcForBatch,
          dstGoogle
        );
        if (joinedRaw) {
          const splitLines = joinedRaw
            .split(/\r?\n/)
            .map((l) => cleanTranslatedOutput(l, targetLang))
            .filter(Boolean);
          if (splitLines.length === combined.length) {
            sliceResolved = splitLines.slice(rollingOrigTail.length);
          }
        }
      }
    }

    if (!sliceResolved) {
      const fallbackMap = await translateLinesKeylessBatch(
        slice.map((s, idx) => ({ id: s.id, text: cleanedTexts[idx] })),
        sourceLang,
        targetLang
      );
      sliceResolved = slice.map((s, idx) => fallbackMap.get(s.id) || cleanedTexts[idx]);
    }

    for (let j = 0; j < slice.length; j++) {
      let val = (sliceResolved[j] || cleanedTexts[j]).trim();
      if (targetLang === "km") {
        val = polishConversationalKhmerLine(val, prevTranslated) || val;
      }
      out.set(slice[j].id, val);
      if (val) prevTranslated = val;
    }

    rollingOrigTail = cleanedTexts.filter(Boolean).slice(-2);
  }

  return out;
}

const DETECTABLE_LANG_CANDIDATES: Array<{
  token: string;
  mapped: Exclude<SttLanguage, "auto">;
}> = [
  { token: "<|zh|>", mapped: "zh" },
  { token: "<|yue|>", mapped: "zh" },
  { token: "<|en|>", mapped: "en" },
  { token: "<|km|>", mapped: "km" },
  { token: "<|th|>", mapped: "th" },
  { token: "<|vi|>", mapped: "vi" },
  { token: "<|ja|>", mapped: "ja" },
  { token: "<|ko|>", mapped: "ko" },
];

const detectedLanguageSessionCache = new Map<
  string,
  { lang: Exclude<SttLanguage, "auto">; at: number }
>();

function getCachedSessionLanguage(
  sessionKey: string | undefined
): Exclude<SttLanguage, "auto"> | null {
  if (!sessionKey) return null;
  const entry = detectedLanguageSessionCache.get(sessionKey);
  if (!entry) return null;
  if (Date.now() - entry.at > 15 * 60_000) {
    detectedLanguageSessionCache.delete(sessionKey);
    return null;
  }
  return entry.lang;
}

function setCachedSessionLanguage(
  sessionKey: string | undefined,
  lang: Exclude<SttLanguage, "auto">
): void {
  if (!sessionKey) return;
  if (detectedLanguageSessionCache.size >= 120) {
    const first = detectedLanguageSessionCache.keys().next().value;
    if (first) detectedLanguageSessionCache.delete(first);
  }
  detectedLanguageSessionCache.set(sessionKey, { lang, at: Date.now() });
}

async function detectSpokenLanguageWithWhisper(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  transcriber: any,
  pcm: Float32Array,
  windows: RawVadWindow[]
): Promise<{ lang: Exclude<SttLanguage, "auto">; confident: boolean }> {
  try {
    const langToId = (
      transcriber?.model?.generation_config?.lang_to_id ??
      transcriber?.model?.config?.lang_to_id ??
      transcriber?.tokenizer?.lang_to_id
    ) as Record<string, number> | undefined;
    if (!transcriber?.processor || !transcriber?.model?.forward) {
      return { lang: "zh", confident: false };
    }

    // Pick diverse high-energy speech windows (loudest + earliest + middle) up to ~7.5s
    const sortedByRms = [...windows].sort((a, b) => b.rms - a.rms);
    const diverseSet: RawVadWindow[] = [];
    if (windows.length > 0) diverseSet.push(windows[0]);
    if (sortedByRms[0] && !diverseSet.includes(sortedByRms[0])) diverseSet.push(sortedByRms[0]);
    if (windows.length > 2) {
      const mid = windows[Math.floor(windows.length / 2)];
      if (mid && !diverseSet.includes(mid)) diverseSet.push(mid);
    }
    for (const w of sortedByRms) {
      if (!diverseSet.includes(w)) diverseSet.push(w);
    }

    const maxSamples = 16000 * 7.5;
    const probeChunks: Float32Array[] = [];
    let gathered = 0;
    for (const w of diverseSet) {
      if (gathered >= maxSamples) break;
      const s = Math.max(0, Math.floor(w.startSec * 16000));
      const e = Math.min(pcm.length, Math.floor(w.endSec * 16000));
      if (e - s < 3200) continue;
      const take = Math.min(e - s, maxSamples - gathered);
      probeChunks.push(pcm.subarray(s, s + take));
      gathered += take;
    }
    if (gathered < 3200) return { lang: "zh", confident: false };

    const probePcm = new Float32Array(gathered);
    let offset = 0;
    for (const ch of probeChunks) {
      probePcm.set(ch, offset);
      offset += ch.length;
    }

    const inputs = await transcriber.processor(probePcm);
    const startId = BigInt(
      transcriber.model?.generation_config?.decoder_start_token_id ??
        transcriber.model?.config?.decoder_start_token_id ??
        50258
    );
    const decoderInputIds = new Tensor("int64", BigInt64Array.from([startId]), [1, 1]);

    const out = (await runWithWhisperMutex(() =>
      transcriber.model.forward({
        input_features: inputs.input_features,
        decoder_input_ids: decoderInputIds,
      })
    )) as { logits?: { data?: Float32Array | number[] } } | null;
    const logits = out?.logits?.data;
    if (!logits) return { lang: "zh", confident: false };

    let bestLang: Exclude<SttLanguage, "auto"> = "zh";
    let bestScore = -Infinity;
    let secondScore = -Infinity;
    for (const cand of DETECTABLE_LANG_CANDIDATES) {
      let tid = langToId?.[cand.token] ?? langToId?.[cand.mapped];
      if (typeof tid !== "number" && typeof transcriber?.tokenizer?.convert_tokens_to_ids === "function") {
        const converted = transcriber.tokenizer.convert_tokens_to_ids([cand.token]);
        if (Array.isArray(converted) && typeof converted[0] === "number" && converted[0] >= 0) {
          tid = converted[0];
        }
      }
      if (typeof tid !== "number" || tid >= logits.length) continue;
      const score = Number(logits[tid]);
      if (Number.isFinite(score)) {
        if (score > bestScore) {
          secondScore = bestScore;
          bestScore = score;
          bestLang = cand.mapped;
        } else if (score > secondScore) {
          secondScore = score;
        }
      }
    }
    const confident = bestScore - secondScore >= 1.25;
    return { lang: bestLang, confident };
  } catch {
    return { lang: "zh", confident: false };
  }
}

export interface WhisperSpeakerTurn {
  startSec: number;
  endSec: number;
  spk: SttSpeakerInfo;
}

export interface WhisperInferenceSpan {
  startSec: number;
  endSec: number;
  turns: WhisperSpeakerTurn[];
}

/**
 * Groups consecutive speaker turns into <=28.5s spans so Whisper executes ONE single
 * 30s encoder pass per span instead of re-encoding every 1-3s turn separately.
 */
export function groupTurnsIntoInferenceSpans(
  turns: WhisperSpeakerTurn[],
  maxSpanSec = 28.5
): WhisperInferenceSpan[] {
  const spans: WhisperInferenceSpan[] = [];
  for (const turn of turns) {
    const prev = spans[spans.length - 1];
    if (prev && turn.endSec - prev.startSec <= maxSpanSec) {
      prev.endSec = Math.max(prev.endSec, turn.endSec);
      prev.turns.push(turn);
    } else {
      spans.push({
        startSec: turn.startSec,
        endSec: turn.endSec,
        turns: [turn],
      });
    }
  }
  return spans;
}

function splitTextAcrossTurnSlices(
  text: string,
  overlappingTurns: Array<{ startSec: number; endSec: number; spk: SttSpeakerInfo }>
): Array<{ startSec: number; endSec: number; text: string; spk: SttSpeakerInfo }> {
  if (overlappingTurns.length <= 1) {
    const only = overlappingTurns[0];
    return [{ startSec: only.startSec, endSec: only.endSec, text, spk: only.spk }];
  }
  const clean = text.trim();
  const units = segmentSafeUnits(clean);
  if (units.length <= 1) {
    const longest = overlappingTurns.reduce((a, b) =>
      b.endSec - b.startSec > a.endSec - a.startSec ? b : a
    );
    return [{ startSec: longest.startSec, endSec: longest.endSec, text: clean, spk: longest.spk }];
  }

  const totalDur = Math.max(
    0.1,
    overlappingTurns.reduce((sum, t) => sum + Math.max(0.1, t.endSec - t.startSec), 0)
  );
  const out: Array<{ startSec: number; endSec: number; text: string; spk: SttSpeakerInfo }> = [];
  let unitCursor = 0;
  let consumedDur = 0;

  for (let i = 0; i < overlappingTurns.length; i++) {
    const turn = overlappingTurns[i];
    const turnDur = Math.max(0.1, turn.endSec - turn.startSec);
    consumedDur += turnDur;
    let targetEndIdx =
      i === overlappingTurns.length - 1
        ? units.length
        : Math.max(unitCursor + 1, Math.round((consumedDur / totalDur) * units.length));
    // Prefer snapping split to punctuation or whitespace boundary near targetEndIdx
    if (i < overlappingTurns.length - 1 && targetEndIdx < units.length) {
      const searchLo = Math.max(unitCursor + 1, targetEndIdx - 3);
      const searchHi = Math.min(units.length - 1, targetEndIdx + 3);
      for (let k = searchLo; k <= searchHi; k++) {
        if (/^[\s,，。！？.!?។]$/.test(units[k - 1] || "")) {
          targetEndIdx = k;
          break;
        }
      }
    }
    const piece = units.slice(unitCursor, targetEndIdx).join("").trim();
    unitCursor = targetEndIdx;
    if (piece) {
      out.push({
        startSec: turn.startSec,
        endSec: turn.endSec,
        text: piece,
        spk: turn.spk,
      });
    }
  }
  return out;
}

export type WhisperCustomBatchTranslator = (
  lines: Array<{
    id: string;
    text: string;
    speakerName?: string;
    speakerGender?: "female" | "male";
    speakerAgeGroup?: "child" | "teen" | "adult" | "senior";
    startSec?: number;
    endSec?: number;
  }>,
  sourceLang: string,
  targetLang: Exclude<SttTranslateTarget, "none">,
  context?: {
    precedingOriginalLines?: string[];
    previousTranslatedLine?: string;
  }
) => Promise<Map<string, { translatedText: string; wordPairs?: SttWordPair[] }>>;

const STT_CJK_END_RE = /[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]$/;
const STT_CJK_START_RE = /^[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]/;
const STT_CJK_PUNCT_END_RE = /[\u3002\uff0c\uff01\uff1f\u3001；：]$/;

function joinContinuousSttText(prevText: string, nextText: string): string {
  const a = String(prevText || "").trim();
  const b = String(nextText || "").trim();
  if (!a) return b;
  if (!b) return a;
  if (STT_CJK_PUNCT_END_RE.test(a) && STT_CJK_START_RE.test(b)) {
    return `${a}${b}`;
  }
  if (STT_CJK_END_RE.test(a) && /^[\u3002\uff0c\uff01\uff1f\u3001；：,.!?]/.test(b)) {
    return `${a}${b}`;
  }
  return `${a} ${b}`;
}

export function mergeConsecutiveSttSegments(
  segments: SttSegment[],
  options?: { maxGapSec?: number; maxDurationSec?: number }
): SttSegment[] {
  if (segments.length <= 1) return segments.map((s) => ({ ...s }));
  const maxGapSec = options?.maxGapSec ?? 3.5;
  const maxDurationSec = options?.maxDurationSec ?? 90;
  const sorted = [...segments].sort(
    (a, b) => a.startSec - b.startSec || a.endSec - b.endSec
  );
  const merged: SttSegment[] = [];
  for (const raw of sorted) {
    const cur: SttSegment = { ...raw };
    const prev = merged[merged.length - 1];
    if (prev) {
      const sameSpeaker =
        (prev.speakerId && cur.speakerId && prev.speakerId === cur.speakerId) ||
        (prev.speakerName.trim().toLowerCase() === cur.speakerName.trim().toLowerCase() &&
          prev.speakerGender === cur.speakerGender);
      const gapSec = cur.startSec - prev.endSec;
      const combinedEnd = Math.max(prev.endSec, cur.endSec);
      if (
        sameSpeaker &&
        prev.speakerGender === cur.speakerGender &&
        gapSec <= maxGapSec &&
        combinedEnd - prev.startSec <= maxDurationSec
      ) {
        prev.endSec = Number(combinedEnd.toFixed(2));
        prev.text = joinContinuousSttText(prev.text, cur.text);
        if (prev.translatedText || cur.translatedText) {
          prev.translatedText = joinContinuousSttText(
            prev.translatedText || "",
            cur.translatedText || ""
          );
        }
        const combinedPairs = [
          ...(Array.isArray(prev.wordPairs) ? prev.wordPairs : []),
          ...(Array.isArray(cur.wordPairs) ? cur.wordPairs : []),
        ];
        if (combinedPairs.length > 0) {
          prev.wordPairs = combinedPairs;
        }
        continue;
      }
    }
    merged.push(cur);
  }
  return merged;
}

export async function transcribeAudioKeyless(params: {
  pcm: Float32Array;
  durationSec: number;
  offsetSec?: number;
  language?: SttLanguage;
  languageHint?: SttLanguage;
  sessionKey?: string;
  modelMode?: SttModelMode;
  whisperModel?: WhisperModelTier;
  meticulous?: boolean;
  diarize?: boolean;
  dramaNaming?: boolean;
  translateTo?: SttTranslateTarget;
  maxWordsPerLine?: number;
  longPhraseMode?: boolean;
  previousContext?: string;
  previousTranslationContext?: string;
  existingSpeakers?: ExistingSpeakerHint[];
  waveformPeaks?: number[];
  peaksPerSec?: number;
  signal?: AbortSignal;
  onSegment?: (seg: SttSegment) => void;
  customBatchTranslator?: WhisperCustomBatchTranslator;
}): Promise<SttTranscriptionResult> {
  const {
    pcm,
    durationSec,
    offsetSec = 0,
    language = "auto",
    languageHint,
    sessionKey,
    modelMode = "balanced",
    whisperModel = "auto",
    meticulous = false,
    diarize = true,
    dramaNaming = false,
    translateTo = "none",
    maxWordsPerLine = 0,
    longPhraseMode = false,
    previousContext = "",
    previousTranslationContext = "",
    existingSpeakers,
    waveformPeaks = computeWaveformPeaksFromPcm(pcm, 16000, 35),
    peaksPerSec = 35,
    signal,
    onSegment,
    customBatchTranslator,
  } = params;

  const isMeticulous = meticulous || modelMode === "accurate";
  const isFastMode = modelMode === "fast";
  const windows = detectVadWindows(pcm, 16000, { meticulous: isMeticulous, longPhraseMode });
  const candidates = resolveWhisperCandidateOrder({
    whisperModel,
    modelMode,
    language,
  });
  let effectiveModelId = candidates[0]?.repoId || OPENAI_WHISPER_SPECS["whisper-base"].repoId;
  if (windows.length === 0) {
    return {
      segments: [],
      speakers: [],
      durationSec,
      modelUsed: effectiveModelId,
      languageUsed: language,
      waveformPeaks,
      peaksPerSec,
    };
  }

  let loaded = await getWhisperPipelineWithFallback(candidates);
  let transcriber = loaded.transcriber;
  effectiveModelId = loaded.repoId;
  let effectiveLang: string = language;

  // Reuse known/cached session language when language === "auto" to avoid redundant 30s encoder passes
  if (language === "auto" && !effectiveModelId.includes("khmer")) {
    const hinted =
      languageHint && languageHint !== "auto"
        ? languageHint
        : getCachedSessionLanguage(sessionKey);
    if (hinted) {
      effectiveLang = hinted;
    } else {
      const detected = await detectSpokenLanguageWithWhisper(transcriber, pcm, windows);
      if (detected.confident) {
        effectiveLang = detected.lang;
        setCachedSessionLanguage(sessionKey, detected.lang);
      } else {
        // Leave Whisper in true multilingual auto mode when confidence is marginal so mixed/switching speech works cleanly
        effectiveLang = "auto";
      }
      if (
        detected.lang === "km" &&
        detected.confident &&
        whisperModel === "auto" &&
        loaded.tier === "whisper-base"
      ) {
        try {
          effectiveModelId = "uddompang/whisper-small-khmer-v2-onnx";
          transcriber = await getWhisperPipeline(effectiveModelId, "q8");
        } catch {
          effectiveModelId = loaded.repoId;
        }
      }
    }
  }

  const isDedicatedKhmerModel = effectiveModelId.includes("khmer");
  const { assignments, speakers } = clusterSpeakersFromWindows(
    windows,
    diarize,
    dramaNaming,
    existingSpeakers
  );
  const clusterStates: AcousticClusterState[] = speakers.map((s) => ({
    info: s,
    pitchSum: 0,
    pitchCount: 0,
    zcrSum: 0,
    lowBandSum: 0,
    centroidSum: 0,
    centroidCount: 0,
    count: 0,
  }));
  const clusterById = new Map<string, AcousticClusterState>(
    clusterStates.map((cs) => [cs.info.id, cs])
  );
  for (let i = 0; i < windows.length; i++) {
    const cs = clusterById.get(assignments[i].id);
    if (cs) addWindowToCluster(cs, windows[i]);
  }
  const extraRoleCounter = new Map<string, number>();
  const usedHintIds = new Set<string>(
    (existingSpeakers || [])
      .map((h) => String(h.speakerId || h.speakerLabel || "").trim())
      .filter(Boolean)
  );

  const segments: SttSegment[] = [];
  const batchStamp = Date.now();
  let lastEmittedEndSec = -1;

  const whisperOpts: Record<string, unknown> = {
    return_timestamps: true,
    task: "transcribe",
    condition_on_prev_tokens: false,
    num_beams:
      isMeticulous ||
      (loaded.tier === "whisper-base" && (!isFastMode || pcm.length <= 16000 * 6))
        ? 2
        : 1,
    do_sample: false,
    temperature: 0,
  };
  if (isDedicatedKhmerModel) {
    whisperOpts.language = "km";
  } else {
    whisperOpts.no_repeat_ngram_size = isMeticulous ? 5 : 4;
    if (!isFastMode) {
      whisperOpts.repetition_penalty = isMeticulous ? 1.02 : 1.05;
    }
    if (effectiveLang !== "auto") {
      whisperOpts.language = effectiveLang;
    }
  }

  // Merge consecutive VAD windows belonging to the SAME speaker ONLY across brief breaths (<= 0.42s, <= 12s total)
  // so speaker boundaries stay crisp, then group turns into <=28.0s spans for 1x encoder pass per span.
  const speakerTurns: WhisperSpeakerTurn[] = [];
  for (let i = 0; i < windows.length; i++) {
    const win = windows[i];
    const spk = assignments[i];
    const prevTurn = speakerTurns[speakerTurns.length - 1];
    if (
      prevTurn &&
      prevTurn.spk.id === spk.id &&
      win.startSec - prevTurn.endSec <= (longPhraseMode ? 2.2 : 0.42) &&
      win.endSec - prevTurn.startSec <= (longPhraseMode ? 28 : 12)
    ) {
      prevTurn.endSec = win.endSec;
    } else {
      speakerTurns.push({
        startSec: win.startSec,
        endSec: win.endSec,
        spk,
      });
    }
  }

  const inferenceSpans = groupTurnsIntoInferenceSpans(speakerTurns, 28.0);

  let rollingOrigLines: string[] = previousContext.trim()
    ? previousContext
        .trim()
        .split(/\r?\n+/)
        .map((l) => l.trim())
        .filter(Boolean)
        .slice(-2)
    : [];
  let rollingTranslatedTail = previousTranslationContext.trim();

  for (let sPos = 0; sPos < inferenceSpans.length; sPos++) {
    if (signal?.aborted) break;
    const span = inferenceSpans[sPos];
    const sIdx = Math.max(0, Math.floor(span.startSec * 16000));
    const eIdx = Math.min(pcm.length, Math.floor(span.endSec * 16000));
    if (eIdx - sIdx < 3200) continue; // skip <0.2s micro blips

    const slice = pcm.subarray(sIdx, eIdx);
    const result = await runWithWhisperMutex(async () => {
      if (signal?.aborted) return null;
      try {
        return await transcriber(slice, whisperOpts);
      } catch {
        // Retry with minimal safe options if ngram constraints trigger decoder error
        return await transcriber(slice, {
          return_timestamps: true,
          task: "transcribe",
          num_beams: 1,
          do_sample: false,
          ...(whisperOpts.language ? { language: whisperOpts.language } : {}),
        });
      }
    });
    if (!result || signal?.aborted) break;

    const rawChunks: Array<{ timestamp?: [number, number | null]; text?: string }> =
      Array.isArray(result?.chunks) && result.chunks.length > 0
        ? result.chunks
        : [{ timestamp: [0, span.endSec - span.startSec], text: String(result?.text || "") }];

    const pendingWindowLines: Array<{
      id: string;
      startSec: number;
      endSec: number;
      text: string;
      spk: SttSpeakerInfo;
    }> = [];

    const spanDur = Math.max(0.35, span.endSec - span.startSec);
    let prevRelEnd = 0;

    for (let cIdx = 0; cIdx < rawChunks.length; cIdx++) {
      const ch = rawChunks[cIdx];
      const text = cleanWhisperTranscriptText(String(ch.text || ""));
      if (!text) continue;

      const rawStartVal = Number(ch.timestamp?.[0]);
      const relStart = Number.isFinite(rawStartVal)
        ? Math.max(prevRelEnd, Math.min(spanDur - 0.35, rawStartVal))
        : prevRelEnd;
      const rawRelEnd = ch.timestamp?.[1];

      let relEnd: number;
      if (typeof rawRelEnd === "number" && Number.isFinite(rawRelEnd) && rawRelEnd > relStart) {
        relEnd = Math.min(spanDur, rawRelEnd);
      } else {
        let nextBoundary = spanDur;
        let nextBoundaryIdx = rawChunks.length;
        for (let look = cIdx + 1; look < rawChunks.length; look++) {
          const nextTxt = cleanWhisperTranscriptText(String(rawChunks[look]?.text || ""));
          if (!nextTxt) continue;
          const nextStart = Number(rawChunks[look]?.timestamp?.[0]);
          if (Number.isFinite(nextStart) && nextStart > relStart + 0.15) {
            nextBoundary = Math.min(spanDur, nextStart);
            nextBoundaryIdx = look;
            break;
          }
        }
        const chunksInSpan = rawChunks
          .slice(cIdx, nextBoundaryIdx)
          .filter((r) => cleanWhisperTranscriptText(String(r?.text || "")).length > 0).length;
        const estSlice =
          chunksInSpan > 1
            ? Math.max(0.35, (nextBoundary - relStart) / chunksInSpan)
            : nextBoundary - relStart;
        relEnd = Math.min(nextBoundary, relStart + estSlice);
      }
      prevRelEnd = Math.max(relStart + 0.35, relEnd);

      const localChunkStart = span.startSec + relStart;
      const localChunkEnd = Math.max(
        localChunkStart + 0.35,
        Math.min(span.endSec, span.startSec + relEnd)
      );

      // Map Whisper chunk back onto overlapping speaker turns inside this span
      const overlappingTurns = span.turns
        .map((t) => {
          const ovStart = Math.max(localChunkStart, t.startSec);
          const ovEnd = Math.min(localChunkEnd, t.endSec);
          return {
            startSec: Number(ovStart.toFixed(2)),
            endSec: Number(ovEnd.toFixed(2)),
            dur: ovEnd - ovStart,
            spk: t.spk,
          };
        })
        .filter((ov) => ov.dur >= 0.3);

      const distinctSpeakers = new Set(overlappingTurns.map((o) => o.spk.id));
      const turnAllocatedPieces =
        diarize && distinctSpeakers.size > 1
          ? splitTextAcrossTurnSlices(text, overlappingTurns)
          : [
              {
                startSec: localChunkStart,
                endSec: localChunkEnd,
                text,
                spk:
                  overlappingTurns.length > 0
                    ? overlappingTurns.reduce((a, b) => (b.dur > a.dur ? b : a)).spk
                    : span.turns[0].spk,
              },
            ];

      for (const piece of turnAllocatedPieces) {
        const absStart = Number((offsetSec + piece.startSec).toFixed(2));
        const absEnd = Number(Math.max(absStart + 0.35, offsetSec + piece.endSec).toFixed(2));

        const effectiveLimit =
          maxWordsPerLine > 0
            ? maxWordsPerLine
            : longPhraseMode
            ? 0
            : absEnd - absStart > 7.2 || piece.text.length > 95
            ? 14
            : 0;
        const subLines = splitTextByWordsLimit(piece.text, absStart, absEnd, effectiveLimit, {
          keepMultiSentence: longPhraseMode && maxWordsPerLine <= 0,
        });
        for (const sub of subLines) {
          const segId = `stt_${batchStamp}_${segments.length + pendingWindowLines.length}`;
          let resolvedSpk = piece.spk;
          if (diarize && (subLines.length > 1 || rawChunks.length > 1 || span.turns.length > 1)) {
            const localS = Math.max(0, sub.startSec - offsetSec);
            const localE = Math.min(pcm.length / 16000, sub.endSec - offsetSec);
            if (localE - localS >= 0.42) {
              const subFeat = analyzeAcousticFeatures(pcm, localS, localE, 16000);
              if (subFeat.rms >= 0.004 && subFeat.medianPitchHz > 0) {
                const subWin: RawVadWindow = { startSec: localS, endSec: localE, ...subFeat };
                const subTraits = inferAcousticSpeakerTraits(subWin);
                const anchorCl = clusterById.get(piece.spk.id);
                if (anchorCl && scoreWindowAgainstCluster(subWin, subTraits, anchorCl) === null) {
                  let matchedCl: AcousticClusterState | null = null;
                  let bestSc = Infinity;
                  for (const cs of clusterStates) {
                    const sc = scoreWindowAgainstCluster(subWin, subTraits, cs);
                    if (sc !== null && sc < bestSc) {
                      bestSc = sc;
                      matchedCl = cs;
                    }
                  }
                  if (!matchedCl && clusterStates.length < 8) {
                    matchedCl = createClusterFromTraits(
                      clusterStates.length,
                      subTraits,
                      dramaNaming,
                      extraRoleCounter,
                      existingSpeakers,
                      usedHintIds
                    );
                    clusterStates.push(matchedCl);
                    clusterById.set(matchedCl.info.id, matchedCl);
                  }
                  if (matchedCl) {
                    addWindowToCluster(matchedCl, subWin);
                    resolvedSpk = matchedCl.info;
                  }
                }
              }
            }
          }
          pendingWindowLines.push({
            id: segId,
            startSec: sub.startSec,
            endSec: sub.endSec,
            text: sub.text,
            spk: resolvedSpk,
          });
        }
      }
    }

    if (longPhraseMode && maxWordsPerLine <= 0 && pendingWindowLines.length > 1) {
      const mergedPending: typeof pendingWindowLines = [];
      for (const line of pendingWindowLines) {
        const prev = mergedPending[mergedPending.length - 1];
        if (
          prev &&
          (prev.spk.id === line.spk.id ||
            (prev.spk.name.trim().toLowerCase() === line.spk.name.trim().toLowerCase() &&
              prev.spk.gender === line.spk.gender)) &&
          prev.spk.gender === line.spk.gender &&
          line.startSec - prev.endSec <= 3.5 &&
          Math.max(prev.endSec, line.endSec) - prev.startSec <= 28.5
        ) {
          prev.endSec = Number(Math.max(prev.endSec, line.endSec).toFixed(2));
          prev.text = joinContinuousSttText(prev.text, line.text);
        } else {
          mergedPending.push({ ...line });
        }
      }
      pendingWindowLines.splice(0, pendingWindowLines.length, ...mergedPending);
    }

    if (pendingWindowLines.length === 0) continue;

    const orderedWindowLines = enforceNonOverlappingSttSegments(pendingWindowLines, 0.06, 0.35);

    let translatedMap: Map<string, string> | null = null;
    let wordPairsMap: Map<string, SttWordPair[]> | null = null;
    const textByLineId = new Map(orderedWindowLines.map((l) => [l.id, l.text]));
    if (translateTo && translateTo !== "none") {
      if (customBatchTranslator) {
        try {
          const customRes = await customBatchTranslator(
            orderedWindowLines.map((l) => ({
              id: l.id,
              text: l.text,
              speakerName: l.spk.name,
              speakerGender: l.spk.gender,
              speakerAgeGroup: l.spk.ageGroup,
              startSec: l.startSec,
              endSec: l.endSec,
            })),
            effectiveLang,
            translateTo,
            {
              precedingOriginalLines: rollingOrigLines,
              previousTranslatedLine: rollingTranslatedTail,
            }
          );
          if (customRes && customRes.size > 0) {
            translatedMap = new Map<string, string>();
            wordPairsMap = new Map<string, SttWordPair[]>();
            for (const [id, entry] of customRes.entries()) {
              const origSrc = textByLineId.get(id) || "";
              if (entry?.translatedText) {
                translatedMap.set(
                  id,
                  translateTo === "km"
                    ? normalizeFaithfulKhmerTranslation(origSrc, entry.translatedText, "km")
                    : entry.translatedText
                );
              }
              if (Array.isArray(entry?.wordPairs) && entry.wordPairs.length > 0) {
                wordPairsMap.set(
                  id,
                  entry.wordPairs.map((wp) => ({
                    src: wp.src,
                    km: normalizeFaithfulKhmerTranslation(wp.src, wp.km, "km"),
                  }))
                );
              }
            }
          }
        } catch {
          // Fall back cleanly to keyless strict word-by-word translation below
        }
      }

      const missingLines = orderedWindowLines.filter((l) => !translatedMap?.get(l.id));
      if (missingLines.length > 0) {
        const keylessMap = await translateDialogueLinesKeyless(
          missingLines.map((l) => ({ id: l.id, text: l.text })),
          effectiveLang,
          translateTo,
          {
            precedingOriginalLines: rollingOrigLines,
            previousTranslatedLine: rollingTranslatedTail,
            wordByWordStrict: true,
          }
        );
        if (!translatedMap) translatedMap = new Map<string, string>();
        for (const [id, val] of keylessMap.entries()) {
          translatedMap.set(id, val);
        }
      }

      if (translateTo === "km") {
        const linesNeedingPairs = orderedWindowLines.filter(
          (l) => !wordPairsMap?.get(l.id)?.length
        );
        if (linesNeedingPairs.length > 0) {
          try {
            const keylessPairs = await translateWordPairsKeyless(
              linesNeedingPairs.map((l) => ({ id: l.id, text: l.text })),
              effectiveLang,
              translateTo
            );
            if (keylessPairs.size > 0) {
              if (!wordPairsMap) wordPairsMap = new Map<string, SttWordPair[]>();
              for (const [id, wp] of keylessPairs.entries()) {
                wordPairsMap.set(id, wp);
              }
            }
          } catch {
            // Word pairs are supplementary inspection metadata; never block STT
          }
        }
      }
    }

    for (const line of orderedWindowLines) {
      const translatedText = translatedMap?.get(line.id);
      const wordPairs = wordPairsMap?.get(line.id);
      const lineSpk = line.spk;
      const lineDur = Math.max(0.35, line.endSec - line.startSec);
      const nonOverlapStart =
        lastEmittedEndSec >= 0 && line.startSec < lastEmittedEndSec + 0.06
          ? Number((lastEmittedEndSec + 0.06).toFixed(2))
          : Number(Math.max(0, line.startSec).toFixed(2));
      const nonOverlapEnd = Number(
        Math.max(nonOverlapStart + lineDur, line.endSec).toFixed(2)
      );
      lastEmittedEndSec = nonOverlapEnd;

      const seg: SttSegment = {
        id: line.id,
        startSec: nonOverlapStart,
        endSec: nonOverlapEnd,
        speakerId: lineSpk.id,
        speakerName: lineSpk.name,
        speakerColor: lineSpk.color,
        speakerGender: lineSpk.gender,
        speakerAgeGroup: lineSpk.ageGroup,
        text: line.text,
        ...(translatedText ? { translatedText } : {}),
        ...(wordPairs && wordPairs.length > 0 ? { wordPairs } : {}),
      };
      segments.push(seg);
      onSegment?.(seg);
      if (translatedText) rollingTranslatedTail = translatedText;
    }
    rollingOrigLines = orderedWindowLines.map((l) => l.text).slice(-2);
  }

  // Re-verify languageUsed against decoded script so clear spoken languages are accurately labeled
  let finalLangUsed = effectiveLang;
  if ((finalLangUsed === "auto" || language === "auto") && segments.length > 0) {
    const combinedTranscript = segments.map((s) => s.text).join(" ");
    const det = detectDetailedLanguage(combinedTranscript);
    if (det.code && det.code !== "auto") {
      finalLangUsed = det.code;
      if (
        det.code === "km" ||
        det.code === "zh" ||
        det.code === "en" ||
        det.code === "th" ||
        det.code === "vi" ||
        det.code === "ja" ||
        det.code === "ko"
      ) {
        setCachedSessionLanguage(sessionKey, det.code);
      }
    }
  }

  const rawFinalSegments =
    longPhraseMode && maxWordsPerLine <= 0
      ? mergeConsecutiveSttSegments(segments, { maxGapSec: 3.5, maxDurationSec: 90 })
      : segments;
  const finalSegments = enforceNonOverlappingSttSegments(rawFinalSegments, 0.06, 0.35);

  return {
    segments: finalSegments,
    speakers: clusterStates.map((cs) => cs.info),
    durationSec,
    modelUsed: effectiveModelId,
    languageUsed: finalLangUsed,
    waveformPeaks,
    peaksPerSec,
  };
}
