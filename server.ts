import dotenv from "dotenv";
dotenv.config({ quiet: true });
import express from "express";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import {
  GoogleGenAI,
  InteractionStatus,
  Modality,
  ThinkingLevel,
  Type,
  type LiveServerMessage,
} from "@google/genai";
import { WebSocket, WebSocketServer } from "ws";
import { MsEdgeTTS, OUTPUT_FORMAT } from "msedge-tts";
import {
  connectKeylessWhisper,
  decodeMediaBufferTo16kPcm,
  enforceNonOverlappingSttSegments,
  getKeylessWhisperStatus,
  normalizeFaithfulKhmerTranslation,
  segmentAndTranslateWordByWordKeyless,
  transcribeAudioKeyless,
  translateDialogueLinesKeyless,
  translateLinesKeylessBatch,
  translateSingleKeyless,
  translateWordPairsKeyless,
  type SttLanguage,
  type SttWordPair,
  type WhisperCustomBatchTranslator,
  type WhisperModelTier,
} from "./src/server/keylessStt.ts";
import { splitIntoNonOverlappingPhrases } from "./src/utils/googleVoiceTyping.ts";
import {
  isGoogleVoiceTypingProfile,
  isPureGeminiProfile,
  isPureWhisperProfile,
  resolveServerAudioEngineRoute,
  resolveWhisperTierFromProfileKey,
  shouldAllowKeylessFallbackForProfile,
} from "./src/utils/listenEngineSeparation.ts";
import {
  executeWithModelAndKeylessFallback,
  GEMINI_FLASH_LITE_MODEL,
  GEMINI_HYDROGEN_MODEL,
  GEMINI_TRANSCRIBE_MODEL,
  isAuthKeyError,
  isDailyQuotaError,
  isMissingGeminiKeyError,
  isProjectTierUnavailableError,
  isQuotaOrUnavailableError,
  ModelQuotaTracker,
  resolveGeminiTtsModelOrder,
  resolveStudioFileModelRoute,
  shouldFallbackFromGeminiTtsError,
  type GeminiStudioModel,
} from "./src/server/geminiFallback.ts";
import { resolveEdgeAndGttsLanguage } from "./src/utils/ttsLanguageRouting.ts";
import {
  normalizeNeuralSteadyStyle,
  normalizeNeuralVoiceGenderMode,
  resolveServerNeuralVoiceOverride,
} from "./src/utils/neuralVoiceGender.ts";
import {
  buildStoryContextSummaryBlock,
  buildTranslationSystemInstruction,
  condenseTranslationPreserveMeaning,
  polishKhmerDramaPhrasing,
  type StoryContextInput,
} from "./src/utils/conciseTranslation.ts";
import {
  isWavWindowSilent,
  measureWavPcmWindowRms,
  sanitizeTranscriptText,
  stripPreviousContextEcho,
  stripStrayThaiFromKhmer,
} from "./src/utils/nonVideoTextFilter.ts";
import {
  detectDetailedLanguage,
  getLanguageInfoMeta,
  normalizeKhmerOrthography,
  segmentSourceWords,
} from "./src/utils/khmerOrthography.ts";
import {
  applySpeedAndPitchToWav,
  createCustomClonedVoice,
  deleteCustomVoice,
  getCustomVoiceById,
  getCustomVoicesDir,
  isValidCustomVoiceFilename,
  listCustomVoices,
  prepareCleanCloneSampleWav,
  resolveCustomVoicePath,
  sanitizeAudioExtHint,
  transcodeWavToMp3,
  updateCustomVoiceMetadata,
} from "./src/server/keylessVoiceClone.ts";
import {
  APSARA_MANIFEST_PATHS,
  APSARA_PRIMARY_RAW_BASE,
  APSARA_REPO_SLUG,
  APSARA_REPO_URL,
  buildApsaraAssetCandidateUrls,
  buildManifestCandidateUrls,
  enrichRemoteManifestWithCatalogSamples,
  pickGeminiPrebuiltVoice,
  sanitizeApsaraAssetFilename,
  validateLocalVoxBridgeUrl,
  type RemoteManifestVoice,
  type SyncedManifestResponse,
} from "./src/utils/apsaraRepoSync.ts";
import {
  APSARA_23_ACOUSTIC_PROFILES,
  analyzePcm16kAcoustics,
  buildAcousticClonePlan,
  concatenateHumanizedSpeechChunks,
  hasAudibleWavSignal,
  lookupBuiltinApsara23Profile,
  normalizeWavVoiceClarity,
  resolveTargetVoiceAcousticProfile,
  splitHumanizedSpeechSegments,
  type PcmAcousticStats,
  type VoiceAcousticProfile,
} from "./src/server/apsaraAcousticProfile.ts";

import {
  DEFAULT_VOXCPM2_KHMER_PRESETS,
  DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL,
  VOXCPM2_KHMER_DEFAULT_MODEL,
  VOXCPM2_KHMER_HF_API_TREE_URL,
  VOXCPM2_KHMER_HF_REPO_ID,
  VOXCPM2_KHMER_HF_TREE_URL,
  VOXCPM2_KHMER_RAW_BASE,
  VOXCPM2_KHMER_REPO_FILES,
  VOXCPM2_KHMER_REPO_SLUG,
  VOXCPM2_KHMER_REPO_URL,
  buildVoxCpm2HfResolveUrl,
  buildVoxCpm2RawFileUrl,
  concatenateWavBuffersWithPause,
  isSupportedVoxCpm2Model,
  isVoxCpm2KhmerModelComplete,
  parseVoxCpm2KhmerScriptMeta,
  resolveVoxCpm2LocalBridgeUrl,
  resolveVoxCpm2StyleParams,
  sanitizeHfModelFilePath,
  sanitizeVoxCpm2RepoFilePath,
  splitKhmerSentences,
  type VoxCpm2KhmerModelFileStatus,
  type VoxCpm2KhmerModelStatus,
  type VoxCpm2KhmerPresetEntry,
  type VoxCpm2KhmerSyncStatus,
  type VoxCpm2ModelId,
} from "./src/utils/voxcpm2KhmerRepo.ts";
import { handleApiRequest as handleSocialDownloaderApiRequest } from "./src/server/socialDownloader/downloader.ts";
import { handleAiThumbnail } from "./src/server/socialDownloader/aiThumbnail.ts";
import { handleTranslateRequest as handleSocialTranslateRequest } from "./src/server/socialDownloader/translation.ts";
import {
  assertSafeExternalUrl,
  resolveContainedFilePath,
  sanitizeExportTier,
  stripAudioBase64DataUriPrefix,
} from "./src/server/socialDownloader/urlSecurity.ts";

const execFileAsync = promisify(execFile);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === "production";

const APSARA_GITHUB_RAW_BASE = APSARA_PRIMARY_RAW_BASE;
const APSARAVOX_LOCAL_URL =
  validateLocalVoxBridgeUrl(process.env.APSARAVOX_LOCAL_URL) ||
  DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL;
const VOXCPM_PRIMARY_URL =
  process.env.VOXCPM_BASE_URL?.replace(/\/+$/, "") ||
  "https://openbmb-voxcpm-demo.hf.space";
const VOXCPM_KHMER_SPACE_URL =
  process.env.VOXCPM_KHMER_SPACE_URL?.replace(/\/+$/, "") ||
  "https://ravuthz-voxcpm-km.hf.space";
const VOXCPM2_VENDOR_DIR = path.join(__dirname, "vendor", "voxcpm2-khmer-tts");
const APSARA_KIRIVOX_VENDOR_DIR = path.join(__dirname, "vendor", "kirivox-apsara23");
const VOXCPM2_KHMER_LOCAL_MODEL_DIR = path.join(
  __dirname,
  "vendor",
  "models",
  "ravuthz-VoxCPM2-khmer"
);
const VOXCPM2_KHMER_MANIFEST_FILE = path.join(
  VOXCPM2_KHMER_LOCAL_MODEL_DIR,
  ".hf-tree-manifest.json"
);
let voxCpmZeroGpuCooldownUntil = 0;
let voxCpmBusyCooldownUntil = 0;

const KNOWN_VOXCPM2_KHMER_HF_FILES: Array<{ path: string; size: number }> = [
  { path: ".gitattributes", size: 1519 },
  { path: "README.md", size: 1493 },
  { path: "special_tokens_map.json", size: 1632 },
  { path: "tokenization_voxcpm2.py", size: 2895 },
  { path: "config.json", size: 4336 },
  { path: "tokenizer_config.json", size: 5059 },
  { path: "tokenizer.json", size: 3676772 },
  { path: "audiovae.pth", size: 376951122 },
  { path: "model.safetensors", size: 4580080592 },
];

let voxCpm2ModelState: VoxCpm2KhmerModelStatus = {
  modelId: VOXCPM2_KHMER_HF_REPO_ID,
  repoUrl: VOXCPM2_KHMER_HF_TREE_URL,
  localDir: VOXCPM2_KHMER_LOCAL_MODEL_DIR,
  status: "idle",
  ready: false,
  totalFiles: KNOWN_VOXCPM2_KHMER_HF_FILES.length,
  completedFiles: 0,
  totalBytes: KNOWN_VOXCPM2_KHMER_HF_FILES.reduce((sum, f) => sum + f.size, 0),
  downloadedBytes: 0,
  progressPct: 0,
  currentFile: null,
  speedMbps: null,
  autoActivated: false,
  startedAt: null,
  completedAt: null,
  error: null,
  files: KNOWN_VOXCPM2_KHMER_HF_FILES.map((f) => ({
    path: f.path,
    sizeBytes: f.size,
    downloadedBytes: 0,
    done: false,
  })),
};
let voxCpm2ModelDownloadAbort: AbortController | null = null;
let voxCpm2ModelDownloadPromise: Promise<VoxCpm2KhmerModelStatus> | null = null;

function readSavedHfModelManifest(): Array<{ path: string; size: number }> {
  try {
    if (fs.existsSync(VOXCPM2_KHMER_MANIFEST_FILE)) {
      const parsed = JSON.parse(fs.readFileSync(VOXCPM2_KHMER_MANIFEST_FILE, "utf-8"));
      if (Array.isArray(parsed) && parsed.length > 0) {
        const cleaned = parsed
          .map((item) => {
            const p = sanitizeHfModelFilePath(item?.path);
            const size = Number(item?.size) || 0;
            return p && size > 0 ? { path: p, size } : null;
          })
          .filter((x): x is { path: string; size: number } => Boolean(x));
        if (cleaned.length > 0) return cleaned;
      }
    }
  } catch {
    // ignore corrupt manifest
  }
  return KNOWN_VOXCPM2_KHMER_HF_FILES;
}

function inspectLocalVoxCpm2KhmerModel(
  treeEntries?: Array<{ path: string; size: number }>
): VoxCpm2KhmerModelStatus {
  const entries = (treeEntries && treeEntries.length > 0
    ? treeEntries
    : readSavedHfModelManifest()
  )
    .slice()
    .sort((a, b) => a.size - b.size);

  let totalBytes = 0;
  let downloadedBytes = 0;
  let completedFiles = 0;
  const files: VoxCpm2KhmerModelFileStatus[] = entries.map((entry) => {
    const finalPath = path.join(VOXCPM2_KHMER_LOCAL_MODEL_DIR, entry.path);
    const partPath = `${finalPath}.part`;
    let fileDone = false;
    let fileDownloaded = 0;
    try {
      if (fs.existsSync(finalPath)) {
        const st = fs.statSync(finalPath);
        if (st.isFile() && st.size >= entry.size) {
          fileDone = true;
          fileDownloaded = st.size;
        } else if (st.isFile()) {
          fileDownloaded = st.size;
        }
      } else if (fs.existsSync(partPath)) {
        const pst = fs.statSync(partPath);
        if (pst.isFile()) {
          fileDownloaded = Math.min(entry.size, pst.size);
        }
      }
    } catch {
      // ignore stat failure
    }
    totalBytes += entry.size;
    downloadedBytes += Math.min(entry.size, fileDownloaded);
    if (fileDone) completedFiles++;
    return {
      path: entry.path,
      sizeBytes: entry.size,
      downloadedBytes: fileDownloaded,
      done: fileDone,
    };
  });

  const ready = isVoxCpm2KhmerModelComplete(files);
  const progressPct =
    totalBytes > 0
      ? Number(Math.min(100, (downloadedBytes / totalBytes) * 100).toFixed(1))
      : 0;

  const activeDownloading = Boolean(voxCpm2ModelDownloadPromise);
  const status: VoxCpm2KhmerModelStatus["status"] = activeDownloading
    ? "downloading"
    : ready
    ? "ready"
    : voxCpm2ModelState.status === "error"
    ? "error"
    : "idle";

  voxCpm2ModelState = {
    ...voxCpm2ModelState,
    status,
    ready,
    totalFiles: files.length,
    completedFiles,
    totalBytes,
    downloadedBytes,
    progressPct: ready ? 100 : progressPct,
    autoActivated: ready || voxCpm2ModelState.autoActivated,
    completedAt: ready ? voxCpm2ModelState.completedAt || new Date().toISOString() : null,
    files,
  };
  voxCpm2SyncState = {
    ...voxCpm2SyncState,
    khmerModel: voxCpm2ModelState,
  };
  return voxCpm2ModelState;
}

async function fetchHfVoxCpm2KhmerTree(): Promise<Array<{ path: string; size: number }>> {
  try {
    const res = await fetch(VOXCPM2_KHMER_HF_API_TREE_URL, {
      headers: getHfHeaders({ Accept: "application/json" }),
      signal: AbortSignal.timeout(12000),
    });
    if (!res.ok) {
      return readSavedHfModelManifest();
    }
    const raw = (await res.json()) as Array<{ type?: string; path?: string; size?: number }>;
    if (!Array.isArray(raw)) return readSavedHfModelManifest();
    const parsed = raw
      .filter((item) => item?.type === "file")
      .map((item) => {
        const cleanPath = sanitizeHfModelFilePath(item.path);
        const size = Number(item.size) || 0;
        return cleanPath && size > 0 ? { path: cleanPath, size } : null;
      })
      .filter((x): x is { path: string; size: number } => Boolean(x))
      .sort((a, b) => a.size - b.size);
    if (parsed.length > 0) {
      fs.mkdirSync(VOXCPM2_KHMER_LOCAL_MODEL_DIR, { recursive: true });
      fs.writeFileSync(
        VOXCPM2_KHMER_MANIFEST_FILE,
        JSON.stringify(parsed, null, 2),
        "utf-8"
      );
      return parsed;
    }
  } catch {
    // fallback to known manifest
  }
  return readSavedHfModelManifest();
}

async function downloadSingleHfModelFile(
  relPath: string,
  expectedSize: number,
  alreadyBaseBytes: number,
  totalModelBytes: number,
  signal: AbortSignal
): Promise<number> {
  const destPath = path.join(VOXCPM2_KHMER_LOCAL_MODEL_DIR, relPath);
  const partPath = `${destPath}.part`;
  fs.mkdirSync(path.dirname(destPath), { recursive: true });

  if (fs.existsSync(destPath)) {
    const st = fs.statSync(destPath);
    if (st.isFile() && st.size >= expectedSize) {
      return st.size;
    }
  }

  let resumeOffset = 0;
  if (fs.existsSync(partPath)) {
    const pst = fs.statSync(partPath);
    if (pst.isFile() && pst.size > 0 && pst.size < expectedSize) {
      resumeOffset = pst.size;
    } else if (pst.isFile() && pst.size >= expectedSize) {
      fs.renameSync(partPath, destPath);
      return pst.size;
    }
  }

  const url = buildVoxCpm2HfResolveUrl(relPath);
  const headers = getHfHeaders(
    resumeOffset > 0 ? { Range: `bytes=${resumeOffset}-` } : {}
  );
  const res = await fetch(url, { headers, signal });
  if (!res.ok && res.status !== 206) {
    throw new Error(`HTTP ${res.status} downloading ${relPath}`);
  }
  if (!res.body) {
    throw new Error(`Empty response stream downloading ${relPath}`);
  }

  const appendMode = resumeOffset > 0 && res.status === 206;
  let writtenBytes = appendMode ? resumeOffset : 0;
  const writer = fs.createWriteStream(partPath, {
    flags: appendMode ? "a" : "w",
  });

  const startedWindowAt = Date.now();
  let windowBytes = 0;
  let lastReportAt = 0;

  try {
    const reader = res.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;

      if (!writer.write(value)) {
        await new Promise<void>((resolve, reject) => {
          const onDrain = () => {
            cleanup();
            resolve();
          };
          const onErr = (e: Error) => {
            cleanup();
            reject(e);
          };
          const cleanup = () => {
            writer.off("drain", onDrain);
            writer.off("error", onErr);
          };
          writer.once("drain", onDrain);
          writer.once("error", onErr);
        });
      }

      writtenBytes += value.byteLength;
      windowBytes += value.byteLength;
      const now = Date.now();
      if (now - lastReportAt >= 250) {
        const elapsedSec = Math.max(0.1, (now - startedWindowAt) / 1000);
        const speedMbps = Number(((windowBytes / (1024 * 1024)) / elapsedSec).toFixed(2));
        const totalDownloadedNow = Math.min(
          totalModelBytes,
          alreadyBaseBytes + writtenBytes
        );
        const pct =
          totalModelBytes > 0
            ? Number(Math.min(99.9, (totalDownloadedNow / totalModelBytes) * 100).toFixed(1))
            : 0;
        voxCpm2ModelState = {
          ...voxCpm2ModelState,
          status: "downloading",
          currentFile: relPath,
          downloadedBytes: totalDownloadedNow,
          progressPct: pct,
          speedMbps,
          files: voxCpm2ModelState.files.map((f) =>
            f.path === relPath ? { ...f, downloadedBytes: writtenBytes } : f
          ),
        };
        voxCpm2SyncState = { ...voxCpm2SyncState, khmerModel: voxCpm2ModelState };
        lastReportAt = now;
      }
    }

    await new Promise<void>((resolve, reject) => {
      writer.end(() => resolve());
      writer.once("error", reject);
    });
  } catch (err) {
    writer.destroy();
    throw err;
  }

  const finalStat = fs.statSync(partPath);
  if (expectedSize > 0 && finalStat.size < expectedSize) {
    throw new Error(
      `Incomplete download for ${relPath}: got ${finalStat.size} of ${expectedSize} bytes`
    );
  }
  fs.renameSync(partPath, destPath);
  return finalStat.size;
}

function startVoxCpm2KhmerModelDownload(): VoxCpm2KhmerModelStatus {
  // Always ensure standalone voxcpm2-khmer-tts repo is synced alongside model
  void syncVoxCpm2KhmerRepo(false).catch(() => undefined);

  const preCheck = inspectLocalVoxCpm2KhmerModel();
  if (preCheck.ready) {
    voxCpm2ModelState = {
      ...preCheck,
      status: "ready",
      ready: true,
      autoActivated: true,
      progressPct: 100,
      currentFile: null,
      speedMbps: null,
      error: null,
      completedAt: preCheck.completedAt || new Date().toISOString(),
    };
    voxCpm2SyncState = { ...voxCpm2SyncState, khmerModel: voxCpm2ModelState };
    return voxCpm2ModelState;
  }

  if (voxCpm2ModelDownloadPromise) {
    return voxCpm2ModelState;
  }

  const abortCtrl = new AbortController();
  voxCpm2ModelDownloadAbort = abortCtrl;
  voxCpm2ModelState = {
    ...preCheck,
    status: "downloading",
    autoActivated: true,
    error: null,
    startedAt: voxCpm2ModelState.startedAt || new Date().toISOString(),
  };
  voxCpm2SyncState = { ...voxCpm2SyncState, khmerModel: voxCpm2ModelState };

  voxCpm2ModelDownloadPromise = (async () => {
    try {
      const entries = await fetchHfVoxCpm2KhmerTree();
      let snapshot = inspectLocalVoxCpm2KhmerModel(entries);
      const totalModelBytes = snapshot.totalBytes;

      for (const fileEntry of entries) {
        if (abortCtrl.signal.aborted) {
          throw new Error("Download cancelled");
        }
        const existingItem = snapshot.files.find((f) => f.path === fileEntry.path);
        if (existingItem?.done) continue;

        const baseCompletedBytes = snapshot.files
          .filter((f) => f.done)
          .reduce((acc, f) => acc + f.sizeBytes, 0);

        voxCpm2ModelState = {
          ...snapshot,
          status: "downloading",
          currentFile: fileEntry.path,
          autoActivated: true,
          error: null,
        };
        voxCpm2SyncState = { ...voxCpm2SyncState, khmerModel: voxCpm2ModelState };

        await downloadSingleHfModelFile(
          fileEntry.path,
          fileEntry.size,
          baseCompletedBytes,
          totalModelBytes,
          abortCtrl.signal
        );
        snapshot = inspectLocalVoxCpm2KhmerModel(entries);
      }

      const finalStatus = inspectLocalVoxCpm2KhmerModel(entries);
      voxCpm2ModelState = {
        ...finalStatus,
        status: finalStatus.ready ? "ready" : "error",
        currentFile: null,
        speedMbps: null,
        autoActivated: true,
        completedAt: finalStatus.ready ? new Date().toISOString() : null,
        error: finalStatus.ready ? null : "Verification incomplete for VoxCPM2-khmer files.",
      };
      voxCpm2SyncState = { ...voxCpm2SyncState, khmerModel: voxCpm2ModelState };
      return voxCpm2ModelState;
    } catch (err) {
      const aborted = abortCtrl.signal.aborted;
      const snapshot = inspectLocalVoxCpm2KhmerModel();
      voxCpm2ModelState = {
        ...snapshot,
        status: aborted ? "idle" : "error",
        currentFile: null,
        speedMbps: null,
        error: aborted ? null : err instanceof Error ? err.message : String(err),
      };
      voxCpm2SyncState = { ...voxCpm2SyncState, khmerModel: voxCpm2ModelState };
      return voxCpm2ModelState;
    } finally {
      voxCpm2ModelDownloadPromise = null;
      if (voxCpm2ModelDownloadAbort === abortCtrl) {
        voxCpm2ModelDownloadAbort = null;
      }
    }
  })();

  return voxCpm2ModelState;
}

function cancelVoxCpm2KhmerModelDownload(): VoxCpm2KhmerModelStatus {
  if (voxCpm2ModelDownloadAbort) {
    voxCpm2ModelDownloadAbort.abort();
    voxCpm2ModelDownloadAbort = null;
  }
  voxCpm2ModelDownloadPromise = null;
  const snapshot = inspectLocalVoxCpm2KhmerModel();
  voxCpm2ModelState = {
    ...snapshot,
    status: snapshot.ready ? "ready" : "idle",
    currentFile: null,
    speedMbps: null,
    error: null,
  };
  voxCpm2SyncState = { ...voxCpm2SyncState, khmerModel: voxCpm2ModelState };
  return voxCpm2ModelState;
}

let voxCpm2SyncState: VoxCpm2KhmerSyncStatus = {
  connected: false,
  standalone: true,
  repoUrl: VOXCPM2_KHMER_REPO_URL,
  repoSlug: VOXCPM2_KHMER_REPO_SLUG,
  rawBaseUrl: VOXCPM2_KHMER_RAW_BASE,
  syncMethod: "bundled-fallback",
  commitSha: null,
  syncedAt: "",
  localDir: VOXCPM2_VENDOR_DIR,
  syncedFiles: [],
  presets: { ...DEFAULT_VOXCPM2_KHMER_PRESETS },
  scriptMeta: parseVoxCpm2KhmerScriptMeta(""),
  localPythonReady: false,
  localPythonPath: null,
  localBridgeReady: false,
  localBridgeUrl: APSARAVOX_LOCAL_URL,
  remoteSpaceUrl: VOXCPM_PRIMARY_URL,
  khmerSpaceUrl: VOXCPM_KHMER_SPACE_URL,
  khmerModel: voxCpm2ModelState,
};
let voxCpm2SyncInFlight: Promise<VoxCpm2KhmerSyncStatus> | null = null;

async function detectLocalVoxCpm2Python(): Promise<{
  ready: boolean;
  pythonPath: string | null;
}> {
  const candidates = Array.from(
    new Set(
      [
        process.env.VOXCPM2_PYTHON?.trim(),
        path.join(os.homedir(), "voxcpm2-khmer", ".venv", "bin", "python"),
        path.join(os.homedir(), "voxcpm2-khmer", ".venv", "Scripts", "python.exe"),
        "python3",
        "python",
      ].filter((p): p is string => Boolean(p))
    )
  );
  for (const bin of candidates) {
    try {
      const { stdout } = await execFileAsync(
        bin,
        ["-c", "import importlib.util; print('OK' if importlib.util.find_spec('voxcpm') else 'NO')"],
        { timeout: 3500 }
      );
      if (stdout.trim() === "OK") {
        return { ready: true, pythonPath: bin };
      }
    } catch {
      // candidate unavailable
    }
  }
  return { ready: false, pythonPath: null };
}

async function checkLocalBridgeReachable(urlStr: string | null): Promise<boolean> {
  if (!urlStr) return false;
  try {
    const res = await fetch(`${urlStr}/health`, {
      signal: AbortSignal.timeout(1200),
    });
    if (res.ok) return true;
    // Server responded (e.g. 404 for Gradio without /health) — verify root or gradio_api/info
    try {
      const infoRes = await fetch(`${urlStr}/gradio_api/info`, {
        signal: AbortSignal.timeout(1200),
      });
      if (infoRes.ok) return true;
    } catch {
      // ignore
    }
    try {
      const rootRes = await fetch(urlStr, { signal: AbortSignal.timeout(1200) });
      return rootRes.status < 500;
    } catch {
      return false;
    }
  } catch {
    // Fast fail on ECONNREFUSED / timeout
    return false;
  }
}

async function syncVoxCpm2KhmerRepo(
  forceSync = false,
  overrideLocalBridgeUrl?: string | null
): Promise<VoxCpm2KhmerSyncStatus> {
  if (!forceSync && voxCpm2SyncState.connected && voxCpm2SyncState.syncedFiles.length > 0) {
    const validBridge = resolveVoxCpm2LocalBridgeUrl(overrideLocalBridgeUrl || APSARAVOX_LOCAL_URL);
    const bridgeReady = await checkLocalBridgeReachable(validBridge);
    voxCpm2SyncState = {
      ...voxCpm2SyncState,
      localBridgeReady: bridgeReady,
      localBridgeUrl: validBridge,
    };
    return voxCpm2SyncState;
  }
  if (voxCpm2SyncInFlight) return voxCpm2SyncInFlight;

  voxCpm2SyncInFlight = (async () => {
    fs.mkdirSync(path.dirname(VOXCPM2_VENDOR_DIR), { recursive: true });
    let syncMethod: VoxCpm2KhmerSyncStatus["syncMethod"] = "bundled-fallback";
    let commitSha: string | null = null;
    let syncError: string | undefined;

    try {
      const gitDir = path.join(VOXCPM2_VENDOR_DIR, ".git");
      if (fs.existsSync(gitDir)) {
        await execFileAsync(
          "git",
          ["-C", VOXCPM2_VENDOR_DIR, "pull", "--ff-only", "origin", "main"],
          { timeout: 15000 }
        );
        syncMethod = "git-pull";
      } else {
        if (fs.existsSync(VOXCPM2_VENDOR_DIR)) {
          fs.rmSync(VOXCPM2_VENDOR_DIR, { recursive: true, force: true });
        }
        await execFileAsync(
          "git",
          ["clone", "--depth", "1", VOXCPM2_KHMER_REPO_URL, VOXCPM2_VENDOR_DIR],
          { timeout: 20000 }
        );
        syncMethod = "git-clone";
      }
      const { stdout: shaOut } = await execFileAsync(
        "git",
        ["-C", VOXCPM2_VENDOR_DIR, "rev-parse", "--short", "HEAD"],
        { timeout: 4000 }
      );
      commitSha = shaOut.trim() || null;
    } catch (gitErr) {
      // Fallback: pull all repo files over HTTPS raw GitHub directly
      try {
        fs.mkdirSync(VOXCPM2_VENDOR_DIR, { recursive: true });
        let fetchedCount = 0;
        await Promise.all(
          VOXCPM2_KHMER_REPO_FILES.map(async (relPath) => {
            const rawUrl = buildVoxCpm2RawFileUrl(relPath);
            const resp = await fetch(rawUrl, { signal: AbortSignal.timeout(10000) });
            if (!resp.ok) return;
            const text = await resp.text();
            const destPath = path.join(VOXCPM2_VENDOR_DIR, relPath);
            fs.mkdirSync(path.dirname(destPath), { recursive: true });
            fs.writeFileSync(destPath, text, "utf-8");
            fetchedCount++;
          })
        );
        if (fetchedCount > 0) {
          syncMethod = "raw-github";
        } else {
          syncError = gitErr instanceof Error ? gitErr.message : "Failed syncing voxcpm2-khmer-tts";
        }
      } catch (rawErr) {
        syncError = rawErr instanceof Error ? rawErr.message : String(rawErr);
      }
    }

    const syncedFiles: string[] = [];
    for (const relPath of VOXCPM2_KHMER_REPO_FILES) {
      if (fs.existsSync(path.join(VOXCPM2_VENDOR_DIR, relPath))) {
        syncedFiles.push(relPath);
      }
    }

    let presets: Record<string, VoxCpm2KhmerPresetEntry> = {
      ...DEFAULT_VOXCPM2_KHMER_PRESETS,
    };
    const presetsFile = path.join(VOXCPM2_VENDOR_DIR, "resources", "voice_presets.json");
    if (fs.existsSync(presetsFile)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(presetsFile, "utf-8"));
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          presets = { ...DEFAULT_VOXCPM2_KHMER_PRESETS, ...parsed };
        }
      } catch {
        // keep default presets
      }
    }

    const khmerTtsFile = path.join(VOXCPM2_VENDOR_DIR, "scripts", "khmer_tts.py");
    const pySource = fs.existsSync(khmerTtsFile)
      ? fs.readFileSync(khmerTtsFile, "utf-8")
      : "";
    const scriptMeta = parseVoxCpm2KhmerScriptMeta(pySource);

    const validBridge = resolveVoxCpm2LocalBridgeUrl(
      overrideLocalBridgeUrl || APSARAVOX_LOCAL_URL
    );
    const [pyCheck, bridgeReady] = await Promise.all([
      detectLocalVoxCpm2Python(),
      checkLocalBridgeReachable(validBridge),
    ]);

    voxCpm2SyncState = {
      connected: syncedFiles.length > 0 && !syncError,
      standalone: true,
      repoUrl: VOXCPM2_KHMER_REPO_URL,
      repoSlug: VOXCPM2_KHMER_REPO_SLUG,
      rawBaseUrl: VOXCPM2_KHMER_RAW_BASE,
      syncMethod,
      commitSha,
      syncedAt: new Date().toISOString(),
      localDir: VOXCPM2_VENDOR_DIR,
      syncedFiles,
      presets,
      scriptMeta,
      localPythonReady: pyCheck.ready,
      localPythonPath: pyCheck.pythonPath,
      localBridgeReady: bridgeReady,
      localBridgeUrl: validBridge,
      remoteSpaceUrl: VOXCPM_PRIMARY_URL,
      khmerSpaceUrl: VOXCPM_KHMER_SPACE_URL,
      khmerModel: inspectLocalVoxCpm2KhmerModel(),
      ...(syncError ? { error: syncError } : {}),
    };
    return voxCpm2SyncState;
  })().finally(() => {
    voxCpm2SyncInFlight = null;
  });

  return voxCpm2SyncInFlight;
}

function isZeroGpuQuotaError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /ZeroGPU|quota exceeded|runs limit/i.test(msg);
}

function isBackendBusyError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /backend is busy|wait for your turn|in the queue|SessionBusy|BackendBusy|concurrent generation/i.test(
    msg
  );
}

function getHfHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = process.env.HF_TOKEN?.trim();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra;
}

function getGeminiApiKey(): string {
  const direct = (process.env.GEMINI_API_KEY || "").trim();
  if (direct) return direct;
  try {
    dotenv.config({ override: false, quiet: true });
  } catch {
    // ignore missing .env
  }
  return (process.env.GEMINI_API_KEY || "").trim();
}

const MISSING_GEMINI_KEY_ERROR =
  "មិនទាន់បានកំណត់ GEMINI_API_KEY នៅក្នុង AI Studio ទេ។ សូមចូលទៅ AI Studio Settings (⚙️ ខាងលើស្តាំ) > Secrets > បន្ថែម GEMINI_API_KEY។ (GEMINI_API_KEY is not configured. Please add your Gemini API key in Settings > Secrets.)";

let cachedKey = "";
let cachedAi: GoogleGenAI | null = null;
let cachedTtsAi: GoogleGenAI | null = null;
let cachedLiveAi: GoogleGenAI | null = null;

function ensureClients(): { ai: GoogleGenAI; ttsAi: GoogleGenAI; liveAi: GoogleGenAI } {
  const key = getGeminiApiKey();
  if (!cachedAi || !cachedTtsAi || !cachedLiveAi || key !== cachedKey) {
    cachedKey = key;
    cachedAi = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
    cachedTtsAi = new GoogleGenAI({
      apiKey: key,
      apiVersion: "v1beta",
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
    cachedLiveAi = new GoogleGenAI({
      apiKey: key,
      apiVersion: "v1beta",
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return { ai: cachedAi, ttsAi: cachedTtsAi, liveAi: cachedLiveAi };
}

function getAi(): GoogleGenAI {
  return ensureClients().ai;
}
function getTtsAi(): GoogleGenAI {
  return ensureClients().ttsAi;
}
function getLiveAi(): GoogleGenAI {
  return ensureClients().liveAi;
}

interface GradioFileData {
  path: string;
  meta: { _type: "gradio.FileData" };
}

const uploadedRefCache = new Map<string, GradioFileData>();
const inFlightUploadCache = new Map<string, Promise<GradioFileData>>();
const inFlightAssetCache = new Map<string, Promise<string>>();

class AdaptiveVoxCpmSemaphore {
  private maxConcurrent = 1;
  private active = 0;
  private waiters: Array<() => void> = [];
  private throttledUntil = 0;
  private nextAllowedStartAt = 0;
  private consecutiveSuccesses = 0;

  async run<T>(task: () => Promise<T>): Promise<T> {
    await this.acquire();
    try {
      const waitMs = this.nextAllowedStartAt - Date.now();
      if (waitMs > 0) {
        await new Promise((r) => setTimeout(r, Math.min(waitMs, 4000)));
      }
      return await task();
    } finally {
      this.release();
    }
  }

  reportBusy(extraDelayMs = 2200) {
    const now = Date.now();
    this.throttledUntil = now + 30000;
    this.nextAllowedStartAt = Math.max(this.nextAllowedStartAt, now + extraDelayMs);
    this.consecutiveSuccesses = 0;
    this.maxConcurrent = 1;
  }

  reportSuccess() {
    this.consecutiveSuccesses++;
    if (
      Date.now() > this.throttledUntil &&
      this.consecutiveSuccesses >= 6 &&
      this.maxConcurrent < 2
    ) {
      this.maxConcurrent = 2;
    }
  }

  private acquire(): Promise<void> {
    if (this.active < this.maxConcurrent) {
      this.active++;
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      this.waiters.push(() => {
        this.active++;
        resolve();
      });
    });
  }

  private release() {
    this.active = Math.max(0, this.active - 1);
    while (this.active < this.maxConcurrent && this.waiters.length > 0) {
      const next = this.waiters.shift();
      if (next) next();
    }
  }
}

const voxCpmSemaphore = new AdaptiveVoxCpmSemaphore();

class SequentialEdgeTtsGate {
  private chain: Promise<void> = Promise.resolve();
  private nextAllowedAt = 0;

  async run<T>(task: () => Promise<T>): Promise<T> {
    let release!: () => void;
    const prev = this.chain;
    this.chain = new Promise<void>((resolve) => {
      release = resolve;
    });
    await prev;
    try {
      const waitMs = this.nextAllowedAt - Date.now();
      if (waitMs > 0) {
        await new Promise((r) => setTimeout(r, waitMs));
      }
      return await task();
    } finally {
      this.nextAllowedAt = Date.now() + 120;
      release();
    }
  }
}

const edgeTtsGate = new SequentialEdgeTtsGate();
let edgeWsCooldownUntil = 0;
let edgeConsecutiveConnErrors = 0;
let edgeConsecutiveStreamDrops = 0;
let geminiTtsCooldownUntil = 0;

const dubSynthCache = new Map<
  string,
  { audioBase64: string; durationSec: number; engineUsed: string }
>();
const MAX_DUB_CACHE_ITEMS = 250;
const activeTempDirs = new Set<string>();

function createManagedTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  activeTempDirs.add(dir);
  return dir;
}

function cleanupManagedTempDir(dir: string) {
  activeTempDirs.delete(dir);
  try {
    fs.rmSync(dir, { recursive: true, force: true });
  } catch {
    // ignore cleanup race
  }
}

function sweepStaleTempDirs(): number {
  let removed = 0;
  try {
    const tmpRoot = os.tmpdir();
    for (const entry of fs.readdirSync(tmpRoot)) {
      if (!entry.startsWith("apsaradub-")) continue;
      const fullPath = path.join(tmpRoot, entry);
      if (activeTempDirs.has(fullPath)) continue;
      try {
        fs.rmSync(fullPath, { recursive: true, force: true });
        removed++;
      } catch {
        // ignore locked files
      }
    }
  } catch {
    // ignore os.tmpdir read failure
  }
  return removed;
}

function setDubCache(
  key: string,
  val: { audioBase64: string; durationSec: number; engineUsed: string }
) {
  if (dubSynthCache.has(key)) dubSynthCache.delete(key);
  dubSynthCache.set(key, val);
  if (dubSynthCache.size > MAX_DUB_CACHE_ITEMS) {
    const oldestKey = dubSynthCache.keys().next().value;
    if (oldestKey) dubSynthCache.delete(oldestKey);
  }
}

const EMOTION_DIRECTIONS: Record<string, string> = {
  natural:
    "Speak in a relaxed, genuine everyday conversational Cambodian tone with warm human presence and soft audible breaths between phrases",
  happy_laugh:
    "Speak with genuine joy, bright audible smile, cheerful upbeat warmth, and natural light laughter",
  comedic_funny:
    "Speak with witty, lively comedic timing, playful pitch lifts, cheeky humor, and lighthearted chuckles",
  stern_firm:
    "Speak with firm, composed, authoritative sternness, measured commanding gravity, and crisp decisive pauses",
  sad_tearful:
    "Speak with deep sadness and heartache, low tender trembling tone, heavy audible sighs, and slow fragile pauses",
  crying_sobbing:
    "Speak with a breaking, tear-filled voice as if actively crying with quivering pitch, choked breath catches, and heartfelt grief",
  angry_intense:
    "Speak with sharp, intense genuine anger and frustration, forceful delivery, sharp audible exhales, and urgent emphasis",
  surprised_gasp:
    "Speak with sudden genuine astonishment, quick audible gasp, lifted expressive pitch, and spontaneous breathless reaction",
  whisper_secret:
    "Speak in a close-mic, airy, breathy whisper with delicate consonants, gentle audible breathiness, and hushed intimacy",
  empathetic_comfort:
    "Speak with deep tenderness, gentle compassion, and soothing reassurance with soft warm breaths",
  singing_sweet:
    "Sing softly and melodiously in a sweet, gentle, lyrical singing voice with smooth flowing pitch melody and delicate sustained vowel vibrato",
};

const BREATH_DIRECTIONS: Record<string, string> = {
  subtle: "Include light subtle natural breathing between clauses",
  natural:
    "Include realistic audible human breathing, soft inhales before phrases, and lifelike conversational micro-pauses",
  expressive:
    "Make human breath sounds vivid and emotionally expressive with audible inhales, sighs, and airy vocal texture",
};

function sanitizeTextForSpeech(input: string): string {
  const stripped = input
    .replace(/<(?:breath|sigh|cry|sob)>/gi, " ... ")
    .replace(/<(?:laugh|gasp)>/gi, ", ")
    .replace(/\|[^|]+\|/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
  if (/[\p{L}\p{N}]/u.test(stripped)) {
    return stripped;
  }
  return input
    .replace(/<(?:breath|sigh|cry|sob|laugh|gasp)>/gi, " ")
    .replace(/\|+/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function preserveVocalTagsForGemini(input: string): string {
  return input
    .replace(/<sigh>/gi, " <breath> ")
    .replace(/<(?:cry|sob)>/gi, " <gasp> ")
    .replace(/\|[^|]+\|/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function buildAgeVoiceDirection(
  ageGroup?: string,
  ageYears?: number,
  gender?: string
): string | null {
  const isFemale = gender === "female";
  if (
    typeof ageYears === "number" &&
    Number.isFinite(ageYears) &&
    ageYears >= 5 &&
    ageYears <= 18
  ) {
    if (ageYears <= 11) {
      return isFemale
        ? `Young ${ageYears}-year-old Cambodian girl voice, bright light youthful pitch`
        : `Young ${ageYears}-year-old Cambodian boy voice, clear youthful schoolboy timbre`;
    }
    return `${ageYears}-year-old Cambodian ${isFemale ? "teenage girl" : "teenage boy"} voice, vibrant adolescent cadence`;
  }
  if (
    typeof ageYears === "number" &&
    Number.isFinite(ageYears) &&
    ageYears >= 60 &&
    ageYears <= 100
  ) {
    return isFemale
      ? `Authentic ${ageYears}-year-old Cambodian elder grandmother voice, gentle warm aged vocal texture`
      : `Authentic ${ageYears}-year-old Cambodian elder grandfather voice, dignified seasoned aged vocal grain`;
  }
  if (ageGroup === "child") {
    return "High bright Cambodian child voice ages 5-12, innocent playful tone";
  }
  if (ageGroup === "teen") {
    return "Fresh vibrant Cambodian teenager voice ages 13-18, natural youth timbre";
  }
  if (ageGroup === "senior") {
    return "Authentic elderly Cambodian elder voice ages 60-100, dignified aged grain and unhurried drama cadence";
  }
  if (ageGroup === "singer") {
    return "Melodious, gentle, sweet Cambodian singing voice with smooth flowing musical pitch contour";
  }
  return null;
}

function buildControlInstruction(params: {
  style?: string;
  persona?: string;
  emotion?: string;
  breathLevel?: string;
  ageGroup?: string;
  ageYears?: number;
  gender?: string;
}): string {
  const parts: string[] = [];
  const ageDir = buildAgeVoiceDirection(params.ageGroup, params.ageYears, params.gender);
  if (ageDir) parts.push(ageDir);
  if (params.emotion && EMOTION_DIRECTIONS[params.emotion]) {
    parts.push(EMOTION_DIRECTIONS[params.emotion]);
  }
  if (params.breathLevel && BREATH_DIRECTIONS[params.breathLevel]) {
    parts.push(BREATH_DIRECTIONS[params.breathLevel]);
  } else {
    parts.push(BREATH_DIRECTIONS.natural);
  }
  if (params.persona?.trim()) parts.push(params.persona.trim());
  if (params.style?.trim()) parts.push(params.style.trim());
  parts.push(
    "Authentic spoken Cambodian Khmer drama dubbing with expressive character acting and clear pronunciation"
  );
  return parts.join(". ");
}

function computeCfgValue(preset?: string, emotion?: string): number {
  const baseByPreset: Record<string, number> = {
    natural_casual: 1.8,
    comedic: 1.95,
    stern_serious: 2.05,
    news_anchor: 2.0,
    storyteller: 1.85,
    short_reel: 1.95,
    teacher: 1.9,
    singing: 2.0,
  };
  const deltaByEmotion: Record<string, number> = {
    natural: 0,
    happy_laugh: 0.1,
    comedic_funny: 0.15,
    stern_firm: 0.18,
    sad_tearful: -0.1,
    crying_sobbing: -0.15,
    angry_intense: 0.2,
    surprised_gasp: 0.15,
    whisper_secret: -0.2,
    empathetic_comfort: -0.05,
    singing_sweet: 0.15,
  };
  const base = baseByPreset[preset ?? ""] ?? 1.9;
  const delta = deltaByEmotion[emotion ?? ""] ?? 0;
  return Math.min(3.5, Math.max(1.2, Number((base + delta).toFixed(2))));
}

function getWavDurationSec(wavBuffer: Buffer): number {
  try {
    if (wavBuffer.length > 44 && wavBuffer.toString("ascii", 0, 4) === "RIFF") {
      const byteRate = wavBuffer.readUInt32LE(28);
      if (byteRate > 0) {
        let offset = 12;
        while (offset + 8 <= wavBuffer.length) {
          const chunkId = wavBuffer.toString("ascii", offset, offset + 4);
          const chunkSize = wavBuffer.readUInt32LE(offset + 4);
          if (chunkId === "data") {
            return Number((chunkSize / byteRate).toFixed(3));
          }
          offset += 8 + chunkSize;
        }
        return Number(((wavBuffer.length - 44) / byteRate).toFixed(3));
      }
    }
  } catch {
    // fallback below
  }
  return 2.5;
}

function trimWavLeadingTrailingSilence(wavBuffer: Buffer): Buffer {
  try {
    if (wavBuffer.length <= 44 || wavBuffer.toString("ascii", 0, 4) !== "RIFF") {
      return wavBuffer;
    }
    let audioFormat = 1;
    let numChannels = 1;
    let sampleRate = 48000;
    let bitsPerSample = 16;
    let dataOffset = -1;
    let dataSize = 0;

    let offset = 12;
    while (offset + 8 <= wavBuffer.length) {
      const chunkId = wavBuffer.toString("ascii", offset, offset + 4);
      const chunkSize = wavBuffer.readUInt32LE(offset + 4);
      const payloadStart = offset + 8;
      if (chunkId === "fmt " && payloadStart + 16 <= wavBuffer.length) {
        audioFormat = wavBuffer.readUInt16LE(payloadStart);
        numChannels = wavBuffer.readUInt16LE(payloadStart + 2);
        sampleRate = wavBuffer.readUInt32LE(payloadStart + 4);
        bitsPerSample = wavBuffer.readUInt16LE(payloadStart + 14);
      } else if (chunkId === "data") {
        dataOffset = payloadStart;
        dataSize = Math.min(chunkSize, wavBuffer.length - payloadStart);
        break;
      }
      offset = payloadStart + chunkSize + (chunkSize % 2);
    }

    if (audioFormat !== 1 || bitsPerSample !== 16 || dataOffset < 0 || numChannels < 1) {
      return wavBuffer;
    }

    const frameBytes = numChannels * 2;
    const totalFrames = Math.floor(dataSize / frameBytes);
    const minFrames = Math.ceil(sampleRate * 0.25);
    if (totalFrames <= minFrames) return wavBuffer;

    const threshold = 140; // ~ -47 dBFS (gentle so soft Khmer initial consonants are preserved)
    let firstFrame = -1;
    for (let f = 0; f < totalFrames; f++) {
      const base = dataOffset + f * frameBytes;
      let peak = 0;
      for (let ch = 0; ch < numChannels; ch++) {
        const v = Math.abs(wavBuffer.readInt16LE(base + ch * 2));
        if (v > peak) peak = v;
      }
      if (peak >= threshold) {
        firstFrame = f;
        break;
      }
    }
    if (firstFrame === -1) return wavBuffer;

    let lastFrame = firstFrame;
    for (let f = totalFrames - 1; f >= firstFrame; f--) {
      const base = dataOffset + f * frameBytes;
      let peak = 0;
      for (let ch = 0; ch < numChannels; ch++) {
        const v = Math.abs(wavBuffer.readInt16LE(base + ch * 2));
        if (v > peak) peak = v;
      }
      if (peak >= threshold) {
        lastFrame = f;
        break;
      }
    }

    const startPad = Math.round(sampleRate * 0.045);
    const endPad = Math.round(sampleRate * 0.075);
    const trimStart = Math.max(0, firstFrame - startPad);
    const trimEnd = Math.min(totalFrames, lastFrame + 1 + endPad);
    const keptFrames = trimEnd - trimStart;
    if (keptFrames < minFrames || (trimStart === 0 && trimEnd === totalFrames)) {
      return wavBuffer;
    }

    const pcmBytes = keptFrames * frameBytes;
    const out = Buffer.allocUnsafe(44 + pcmBytes);
    out.write("RIFF", 0, "ascii");
    out.writeUInt32LE(36 + pcmBytes, 4);
    out.write("WAVE", 8, "ascii");
    out.write("fmt ", 12, "ascii");
    out.writeUInt32LE(16, 16);
    out.writeUInt16LE(1, 20);
    out.writeUInt16LE(numChannels, 22);
    out.writeUInt32LE(sampleRate, 24);
    out.writeUInt32LE(sampleRate * frameBytes, 28);
    out.writeUInt16LE(frameBytes, 32);
    out.writeUInt16LE(16, 34);
    out.write("data", 36, "ascii");
    out.writeUInt32LE(pcmBytes, 40);
    wavBuffer.copy(out, 44, dataOffset + trimStart * frameBytes, dataOffset + trimEnd * frameBytes);
    return out;
  } catch {
    return wavBuffer;
  }
}

let apsaraManifestCache: SyncedManifestResponse | null = null;
let apsaraSyncInFlight: Promise<SyncedManifestResponse> | null = null;

function copyDirAudioAssetsToCache(srcDir: string, destDir: string): number {
  if (!fs.existsSync(srcDir)) return 0;
  fs.mkdirSync(destDir, { recursive: true });
  let audioCount = 0;
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const lower = entry.name.toLowerCase();
    if (!/\.(mp3|wav|json|csv|srt)$/i.test(lower)) continue;
    const srcPath = path.join(srcDir, entry.name);
    const destPath = path.join(destDir, entry.name);
    try {
      const srcStat = fs.statSync(srcPath);
      const destExists = fs.existsSync(destPath);
      const destStat = destExists ? fs.statSync(destPath) : null;
      if (!destStat || destStat.size !== srcStat.size) {
        fs.copyFileSync(srcPath, destPath);
      }
      if (/\.(mp3|wav)$/i.test(lower)) {
        audioCount++;
      }
    } catch {
      // ignore single-file copy race
    }
  }
  return audioCount;
}

function findMatchingAssetInDir(dirPath: string, safeName: string): string | null {
  const directPath = path.join(dirPath, safeName);
  if (fs.existsSync(directPath) && fs.statSync(directPath).size > 44) {
    return directPath;
  }
  const ext = path.extname(safeName);
  const stem = path.basename(safeName, ext).toLowerCase();
  if (!stem || stem.includes("_") || !fs.existsSync(dirPath)) {
    return null;
  }
  const prefix = `${stem}_`;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const lower = entry.name.toLowerCase();
    if (lower.startsWith(prefix) && (!ext || lower.endsWith(ext.toLowerCase()))) {
      const candidatePath = path.join(dirPath, entry.name);
      if (fs.statSync(candidatePath).size > 44) {
        return candidatePath;
      }
    }
  }
  return null;
}

async function syncApsaraKiriVoxRepo(
  cacheDir: string,
  forceSync = false
): Promise<SyncedManifestResponse> {
  if (!forceSync && apsaraManifestCache?.synced) {
    return apsaraManifestCache;
  }
  if (apsaraSyncInFlight) return apsaraSyncInFlight;

  apsaraSyncInFlight = (async () => {
    fs.mkdirSync(path.dirname(APSARA_KIRIVOX_VENDOR_DIR), { recursive: true });
    let syncMethod: SyncedManifestResponse["syncMethod"] = "local-cache";
    let commitSha: string | null = null;

    try {
      const gitDir = path.join(APSARA_KIRIVOX_VENDOR_DIR, ".git");
      if (fs.existsSync(gitDir)) {
        await execFileAsync(
          "git",
          ["-C", APSARA_KIRIVOX_VENDOR_DIR, "pull", "--ff-only", "origin", "main"],
          { timeout: 25000 }
        );
        syncMethod = "git-pull";
      } else {
        if (fs.existsSync(APSARA_KIRIVOX_VENDOR_DIR)) {
          fs.rmSync(APSARA_KIRIVOX_VENDOR_DIR, { recursive: true, force: true });
        }
        await execFileAsync(
          "git",
          ["clone", "--depth", "1", APSARA_REPO_URL, APSARA_KIRIVOX_VENDOR_DIR],
          { timeout: 45000 }
        );
        syncMethod = "git-clone";
      }
      const { stdout: shaOut } = await execFileAsync(
        "git",
        ["-C", APSARA_KIRIVOX_VENDOR_DIR, "rev-parse", "--short", "HEAD"],
        { timeout: 4000 }
      );
      commitSha = shaOut.trim() || null;
    } catch (gitErr) {
      console.warn(
        "[ApsaraVox 23] git sync unavailable, falling back to HTTPS raw GitHub:",
        gitErr instanceof Error ? gitErr.message : String(gitErr)
      );
    }

    const vendorAistudioDir = path.join(APSARA_KIRIVOX_VENDOR_DIR, "public", "assets", "aistudio");
    const vendorSamplesDir = path.join(APSARA_KIRIVOX_VENDOR_DIR, "public", "assets", "samples");
    const cacheAistudioDir = path.join(cacheDir, "aistudio");
    const cacheSamplesDir = path.join(cacheDir, "samples");

    let cachedAudioFiles = copyDirAudioAssetsToCache(vendorAistudioDir, cacheAistudioDir);
    copyDirAudioAssetsToCache(vendorSamplesDir, cacheSamplesDir);

    const readJsonOrFetch = async <T>(relPath: string, label: string): Promise<T> => {
      const localVendorPath = path.join(APSARA_KIRIVOX_VENDOR_DIR, relPath);
      if (fs.existsSync(localVendorPath)) {
        return JSON.parse(fs.readFileSync(localVendorPath, "utf-8")) as T;
      }
      const urls = buildManifestCandidateUrls(relPath);
      for (const u of urls) {
        try {
          const resp = await fetch(u, { signal: AbortSignal.timeout(12000) });
          if (resp.ok) {
            if (syncMethod === "local-cache") syncMethod = "raw-github";
            return await readUpstreamJsonSafe<T>(resp, label);
          }
        } catch {
          // try next candidate
        }
      }
      throw new Error(`Unable to reach ${APSARA_REPO_SLUG} (${label}).`);
    };

    const readTextOrFetchOptional = async (relPath: string): Promise<string> => {
      const localVendorPath = path.join(APSARA_KIRIVOX_VENDOR_DIR, relPath);
      if (fs.existsSync(localVendorPath)) {
        return fs.readFileSync(localVendorPath, "utf-8");
      }
      const urls = buildManifestCandidateUrls(relPath);
      for (const u of urls) {
        try {
          const resp = await fetch(u, { signal: AbortSignal.timeout(10000) });
          if (resp.ok) return await resp.text();
        } catch {
          // try next candidate
        }
      }
      return "";
    };

    const [voicesManifestRaw, voicePresets, catalogSource] = await Promise.all([
      readJsonOrFetch<{ voices?: RemoteManifestVoice[] }>(
        APSARA_MANIFEST_PATHS.voicesManifest,
        "KiriVox-ApsaraVox manifest"
      ),
      readJsonOrFetch<Record<string, { style?: string; cfg_value?: number; inference_timesteps?: number; sentence_pause_ms?: number }>>(
        APSARA_MANIFEST_PATHS.voicePresets,
        "KiriVox-ApsaraVox presets"
      ),
      readTextOrFetchOptional(APSARA_MANIFEST_PATHS.unifiedCatalog),
    ]);

    const cacheFiles = fs.existsSync(cacheAistudioDir)
      ? fs.readdirSync(cacheAistudioDir)
      : [];
    if (cachedAudioFiles === 0) {
      cachedAudioFiles = cacheFiles.filter((f) => /\.(mp3|wav)$/i.test(f)).length;
    }

    const enrichedVoices = enrichRemoteManifestWithCatalogSamples(
      Array.isArray(voicesManifestRaw?.voices) ? voicesManifestRaw.voices : [],
      catalogSource,
      cacheFiles
    );

    // Ensure every voice's audio asset is pre-cached locally on disk from KiriVox GitHub
    const missingAssets = enrichedVoices
      .map((v) => {
        const sUrl = typeof v.sampleUrl === "string" ? v.sampleUrl.split("?")[0] : "";
        if (sUrl.includes("/assets/aistudio/")) {
          return path.basename(sUrl);
        }
        return typeof v.filePath === "string" ? path.basename(v.filePath) : "";
      })
      .filter((fname) => fname && !findMatchingAssetInDir(cacheAistudioDir, fname));

    if (missingAssets.length > 0) {
      await Promise.allSettled(
        missingAssets.map((fname) => ensureApsaraAssetCached(cacheDir, "aistudio", fname))
      );
      cachedAudioFiles = fs.existsSync(cacheAistudioDir)
        ? fs.readdirSync(cacheAistudioDir).filter((f) => /\.(mp3|wav)$/i.test(f)).length
        : cachedAudioFiles;
    }

    const result: SyncedManifestResponse = {
      synced: true,
      repo: APSARA_REPO_URL,
      repoSlug: APSARA_REPO_SLUG,
      rawBaseUrl: APSARA_GITHUB_RAW_BASE,
      syncMethod,
      commitSha,
      cachedAudioFiles,
      localDir: APSARA_KIRIVOX_VENDOR_DIR,
      voiceCount: enrichedVoices.length,
      totalCatalogVoices: enrichedVoices.length || 23,
      syncedAt: new Date().toISOString(),
      voicesManifest: { voices: enrichedVoices },
      voicePresets,
    };

    apsaraManifestCache = result;
    return result;
  })().finally(() => {
    apsaraSyncInFlight = null;
  });

  return apsaraSyncInFlight;
}

async function ensureApsaraAssetCached(
  cacheDir: string,
  subFolder: "aistudio" | "samples",
  filename: string
): Promise<string> {
  const safeName = sanitizeApsaraAssetFilename(filename);
  const targetDir = path.join(cacheDir, subFolder);
  fs.mkdirSync(targetDir, { recursive: true });
  const localPath = path.join(targetDir, safeName);

  const existingMatch = findMatchingAssetInDir(targetDir, safeName);
  if (existingMatch) {
    return existingMatch;
  }

  const vendorDir = path.join(APSARA_KIRIVOX_VENDOR_DIR, "public", "assets", subFolder);
  const vendorMatch = findMatchingAssetInDir(vendorDir, safeName);
  if (vendorMatch) {
    const destVendorCopy = path.join(targetDir, path.basename(vendorMatch));
    fs.copyFileSync(vendorMatch, destVendorCopy);
    return destVendorCopy;
  }

  const inflightKey = `${subFolder}::${safeName}`;
  const existing = inFlightAssetCache.get(inflightKey);
  if (existing) return existing;

  const job = (async () => {
    const candidateUrls = buildApsaraAssetCandidateUrls(subFolder, safeName);
    let lastStatus = 404;
    for (const remoteUrl of candidateUrls) {
      try {
        const res = await fetch(remoteUrl, { signal: AbortSignal.timeout(20000) });
        if (res.ok) {
          const buf = Buffer.from(await res.arrayBuffer());
          if (buf.length > 44) {
            fs.writeFileSync(localPath, buf);
            return localPath;
          }
        }
        lastStatus = res.status;
      } catch {
        // try fallback URL
      }
    }
    throw new Error(`Failed fetching ApsaraVox asset (${lastStatus}): ${safeName}`);
  })().finally(() => {
    inFlightAssetCache.delete(inflightKey);
  });

  inFlightAssetCache.set(inflightKey, job);
  return job;
}

async function readUpstreamJsonSafe<T = unknown>(
  res: Response,
  label: string
): Promise<T> {
  const ct = (res.headers.get("content-type") || "").toLowerCase();
  const text = await res.text();
  const trimmed = text.trimStart();
  if (trimmed.startsWith("<") || ct.includes("text/html")) {
    throw new Error(`${label} returned HTML instead of JSON (${res.status})`);
  }
  try {
    return (trimmed ? JSON.parse(text) : {}) as T;
  } catch {
    throw new Error(`${label} returned invalid JSON (${res.status})`);
  }
}

async function sendValidatedFileStream(
  res: express.Response,
  filePath: string,
  contentType: string,
  minBytes: number,
  disposition?: string
): Promise<void> {
  if (!fs.existsSync(filePath)) {
    throw new Error("Generated media output file is missing.");
  }
  const stat = fs.statSync(filePath);
  if (stat.size < minBytes) {
    throw new Error(`Generated media output is too small (${stat.size} bytes).`);
  }
  res.setHeader("Content-Type", contentType);
  res.setHeader("Content-Length", String(stat.size));
  res.setHeader("Cache-Control", "no-store");
  if (disposition) {
    res.setHeader("Content-Disposition", disposition);
  }
  await new Promise<void>((resolve, reject) => {
    const stream = fs.createReadStream(filePath);
    const cleanup = () => {
      stream.destroy();
    };
    res.once("close", cleanup);
    stream.on("error", (err) => {
      res.removeListener("close", cleanup);
      reject(err);
    });
    stream.on("end", () => {
      res.removeListener("close", cleanup);
      resolve();
    });
    stream.pipe(res);
  });
}

async function uploadAudioToGradioSpace(
  spaceUrl: string,
  absFilePath: string
): Promise<GradioFileData> {
  const cacheKey = `${spaceUrl}::${absFilePath}`;
  const cached = uploadedRefCache.get(cacheKey);
  if (cached) return cached;

  const inflight = inFlightUploadCache.get(cacheKey);
  if (inflight) return inflight;

  const job = (async () => {
    const bytes = fs.readFileSync(absFilePath);
    const ext = path.extname(absFilePath).toLowerCase();
    const mime = ext === ".mp3" ? "audio/mpeg" : "audio/wav";
    const form = new FormData();
    form.append("files", new Blob([bytes], { type: mime }), path.basename(absFilePath));

    const upRes = await fetch(`${spaceUrl}/gradio_api/upload`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(15000),
    });
    if (!upRes.ok) {
      throw new Error(`VoxCPM2 upload failed (${upRes.status})`);
    }
    const uploaded = await readUpstreamJsonSafe<string[]>(upRes, "VoxCPM2 upload");
    if (!Array.isArray(uploaded) || !uploaded[0]) {
      throw new Error("VoxCPM2 upload returned empty file reference.");
    }
    const fileData: GradioFileData = {
      path: uploaded[0],
      meta: { _type: "gradio.FileData" },
    };
    uploadedRefCache.set(cacheKey, fileData);
    return fileData;
  })().finally(() => {
    inFlightUploadCache.delete(cacheKey);
  });

  inFlightUploadCache.set(cacheKey, job);
  return job;
}

function parseGradioSseResult(sseText: string): { url?: string; path?: string } {
  const lines = sseText.split(/\r?\n/);
  let currentEvent = "";
  for (const line of lines) {
    if (line.startsWith("event:")) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const payload = line.slice(5).trim();
      if (currentEvent === "error") {
        throw new Error(`VoxCPM2 synthesis error: ${payload}`);
      }
      if (currentEvent === "complete") {
        let parsed: unknown;
        try {
          parsed = JSON.parse(payload);
        } catch {
          throw new Error("VoxCPM2 stream returned malformed JSON payload.");
        }
        const first = Array.isArray(parsed) ? parsed[0] : parsed;
        if (first && (first.url || first.path)) {
          return { url: first.url, path: first.path };
        }
      }
    }
  }
  throw new Error("VoxCPM2 stream ended without audio output.");
}

async function readGradioSseResultFast(
  sseRes: Response
): Promise<{ url?: string; path?: string }> {
  if (!sseRes.body || typeof sseRes.body.getReader !== "function") {
    return parseGradioSseResult(await sseRes.text());
  }
  const reader = sseRes.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: false });
  let buffer = "";
  let currentEvent = "";

  const processLine = (rawLine: string): { url?: string; path?: string } | null => {
    const line = rawLine.trimEnd();
    if (line.startsWith("event:")) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const payload = line.slice(5).trim();
      if (currentEvent === "error") {
        throw new Error(`VoxCPM2 synthesis error: ${payload}`);
      }
      if (currentEvent === "complete") {
        let parsed: unknown;
        try {
          parsed = JSON.parse(payload);
        } catch {
          throw new Error("VoxCPM2 stream returned malformed JSON payload.");
        }
        const first = Array.isArray(parsed) ? parsed[0] : parsed;
        if (first && (first.url || first.path)) {
          return { url: first.url, path: first.path };
        }
      }
    }
    return null;
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        buffer += decoder.decode(value, { stream: true });
        let nl = buffer.indexOf("\n");
        while (nl !== -1) {
          const line = buffer.slice(0, nl);
          buffer = buffer.slice(nl + 1);
          const found = processLine(line);
          if (found) {
            void reader.cancel().catch(() => {});
            return found;
          }
          nl = buffer.indexOf("\n");
        }
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      for (const line of buffer.split(/\r?\n/)) {
        const found = processLine(line);
        if (found) return found;
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore
    }
  }
  throw new Error("VoxCPM2 stream ended without audio output.");
}

function is16BitMonoPcmWav(buf: Buffer): boolean {
  try {
    if (buf.length <= 44) return false;
    if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
      return false;
    }
    let offset = 12;
    while (offset + 8 <= buf.length) {
      const chunkId = buf.toString("ascii", offset, offset + 4);
      const chunkSize = buf.readUInt32LE(offset + 4);
      const payloadStart = offset + 8;
      if (chunkId === "fmt " && payloadStart + 16 <= buf.length) {
        const audioFormat = buf.readUInt16LE(payloadStart);
        const numChannels = buf.readUInt16LE(payloadStart + 2);
        const bitsPerSample = buf.readUInt16LE(payloadStart + 14);
        return audioFormat === 1 && numChannels === 1 && bitsPerSample === 16;
      }
      offset = payloadStart + chunkSize + (chunkSize % 2);
    }
  } catch {
    return false;
  }
  return false;
}

async function convertAudioBufferTo48kWav(
  inputBuffer: Buffer,
  extHint: string
): Promise<Buffer> {
  const safeExt = sanitizeAudioExtHint(extHint, ".wav");
  if (safeExt === ".wav" && is16BitMonoPcmWav(inputBuffer)) {
    return inputBuffer;
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "apsaradub-"));
  const inPath = path.join(tmpDir, `in${safeExt}`);
  const outPath = path.join(tmpDir, "out.wav");
  try {
    fs.writeFileSync(inPath, inputBuffer);
    await execFileAsync(
      "ffmpeg",
      ["-y", "-i", inPath, "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", outPath],
      { timeout: 25000 }
    );
    return fs.readFileSync(outPath);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function isPromptTooLongError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /PromptTooLongError|Prompt too long|token budget|too long|exceeds.*budget|MAX_TARGET_TEXT_CHARS/i.test(
    msg
  );
}

function isVoxCpmRetryableError(err: unknown): boolean {
  if (isZeroGpuQuotaError(err)) return false;
  if (isBackendBusyError(err)) return true;
  const msg = err instanceof Error ? err.message : String(err);
  return /busy|queue|try again|502|503|504|timeout|ECONNRESET|404|not found|does not exist/i.test(
    msg
  );
}

function estimateTextTokensConservative(text: string): number {
  let total = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code < 128) total += 0.35;
    else if (code >= 0x1780 && code <= 0x17ff) total += 3.2; // Khmer ~2.98 + safety
    else total += 2.2;
  }
  return Math.ceil(total) + 2;
}

async function callVoxCpm2Primary(params: {
  text: string;
  controlInstruction: string;
  refAbsPath?: string;
  refText?: string;
  cfgValue: number;
}): Promise<Buffer> {
  return voxCpmSemaphore.run(async () => {
    let fileData: GradioFileData | null = params.refAbsPath
      ? await uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, params.refAbsPath)
      : null;
    const promptText = params.refText?.trim() || "";
    const estimatedUltimateTokens =
      estimateTextTokensConservative(promptText + params.text) + 240;
    let usePromptText =
      Boolean(fileData && promptText) && estimatedUltimateTokens <= 1850;
    const fixedCfg = Math.min(3.0, Math.max(1.2, Number(params.cfgValue) || 2.0));
    const cleanControl = params.controlInstruction?.trim() || "";

    const runPredict = async (
      refObj: GradioFileData | null,
      withPromptText: boolean
    ) => {
      const effectivePrompt = refObj && withPromptText ? promptText : "";
      const effectiveControl =
        refObj && withPromptText ? "" : cleanControl;
      const callRes = await fetch(`${VOXCPM_PRIMARY_URL}/gradio_api/call/generate`, {
        method: "POST",
        headers: getHfHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          data: [
            params.text,
            effectiveControl,
            refObj,
            Boolean(refObj && withPromptText && effectivePrompt),
            effectivePrompt,
            fixedCfg,
            false,
            false,
          ],
        }),
        signal: AbortSignal.timeout(25000),
      });
      if (!callRes.ok) {
        throw new Error(`VoxCPM2 primary request failed (${callRes.status})`);
      }
      const { event_id } = await readUpstreamJsonSafe<{ event_id?: string }>(
        callRes,
        "VoxCPM2 primary"
      );
      if (!event_id) {
        throw new Error("VoxCPM2 primary missing event_id.");
      }
      const sseRes = await fetch(
        `${VOXCPM_PRIMARY_URL}/gradio_api/call/generate/${event_id}`,
        { headers: getHfHeaders(), signal: AbortSignal.timeout(65000) }
      );
      if (!sseRes.ok) {
        throw new Error(`VoxCPM2 stream failed (${sseRes.status})`);
      }
      return readGradioSseResultFast(sseRes);
    };

    let result: { url?: string; path?: string } | null = null;
    let lastErr: unknown;

    for (let attempt = 1; attempt <= 5; attempt++) {
      try {
        result = await runPredict(fileData, usePromptText);
        voxCpmSemaphore.reportSuccess();
        break;
      } catch (err) {
        lastErr = err;
        if (isZeroGpuQuotaError(err)) {
          voxCpmZeroGpuCooldownUntil = Date.now() + 10 * 60 * 1000;
          throw err;
        }
        if (usePromptText && isPromptTooLongError(err)) {
          usePromptText = false;
          continue;
        }
        if (attempt === 5 || !isVoxCpmRetryableError(err)) {
          throw err;
        }
        const errMsg = err instanceof Error ? err.message : String(err);
        const isBusy = isBackendBusyError(err);
        if (isBusy) {
          voxCpmSemaphore.reportBusy(2400);
        }
        if (params.refAbsPath && /404|not found|does not exist|upload/i.test(errMsg)) {
          uploadedRefCache.delete(`${VOXCPM_PRIMARY_URL}::${params.refAbsPath}`);
          fileData = await uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, params.refAbsPath);
        }
        const backoffMs = isBusy
          ? Math.min(9000, 2600 * attempt + Math.floor(Math.random() * 600))
          : Math.min(5000, 900 * attempt + Math.floor(Math.random() * 450));
        await new Promise((r) => setTimeout(r, backoffMs));
      }
    }

    if (!result) {
      throw lastErr || new Error("VoxCPM2 primary failed.");
    }

    const audioUrl =
      result.url ||
      (result.path ? `${VOXCPM_PRIMARY_URL}/gradio_api/file=${result.path}` : "");
    if (!audioUrl) {
      throw new Error("VoxCPM2 returned no audio URL.");
    }
    const safeAudioUrl = (await assertSafeExternalUrl(audioUrl)).toString();
    const audioRes = await fetch(safeAudioUrl, { signal: AbortSignal.timeout(25000) });
    if (!audioRes.ok) {
      throw new Error(`Failed downloading VoxCPM2 audio (${audioRes.status})`);
    }
    const rawBuf = Buffer.from(await audioRes.arrayBuffer());
    if (rawBuf.length <= 44) {
      throw new Error("VoxCPM2 returned empty audio.");
    }
    const extHint = audioUrl.toLowerCase().includes(".mp3") ? ".mp3" : ".wav";
    return convertAudioBufferTo48kWav(rawBuf, extHint);
  });
}

async function callVoxCpm2KhmerSpace(params: {
  text: string;
  refAbsPath?: string;
  refText?: string;
  cfgValue: number;
  inferenceTimesteps: number;
}): Promise<Buffer> {
  return voxCpmSemaphore.run(async () => {
    let fileData: GradioFileData | null = params.refAbsPath
      ? await uploadAudioToGradioSpace(VOXCPM_KHMER_SPACE_URL, params.refAbsPath)
      : null;

    const runPredict = async (refObj: GradioFileData | null) => {
      const callRes = await fetch(`${VOXCPM_KHMER_SPACE_URL}/gradio_api/call/generate`, {
        method: "POST",
        headers: getHfHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          data: [
            params.text,
            refObj,
            refObj ? params.refText?.trim() || "" : "",
            Math.min(3.0, Math.max(1.0, Number(params.cfgValue) || 2.0)),
            Math.min(30, Math.max(4, Math.round(params.inferenceTimesteps || 10))),
            false,
            false,
          ],
        }),
        signal: AbortSignal.timeout(30000),
      });
      if (!callRes.ok) {
        throw new Error(`VoxCPM2-khmer space request failed (${callRes.status})`);
      }
      const { event_id } = await readUpstreamJsonSafe<{ event_id?: string }>(
        callRes,
        "VoxCPM2-khmer space"
      );
      if (!event_id) {
        throw new Error("VoxCPM2-khmer space missing event_id.");
      }
      const sseRes = await fetch(
        `${VOXCPM_KHMER_SPACE_URL}/gradio_api/call/generate/${event_id}`,
        { headers: getHfHeaders(), signal: AbortSignal.timeout(110000) }
      );
      if (!sseRes.ok) {
        throw new Error(`VoxCPM2-khmer stream failed (${sseRes.status})`);
      }
      return readGradioSseResultFast(sseRes);
    };

    let result: { url?: string; path?: string } | null = null;
    let lastErr: unknown;
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        result = await runPredict(fileData);
        voxCpmSemaphore.reportSuccess();
        break;
      } catch (err) {
        lastErr = err;
        if (isZeroGpuQuotaError(err)) {
          voxCpmZeroGpuCooldownUntil = Date.now() + 10 * 60 * 1000;
          throw err;
        }
        if (attempt === 3 || !isVoxCpmRetryableError(err)) {
          throw err;
        }
        const errMsg = err instanceof Error ? err.message : String(err);
        const isBusy = isBackendBusyError(err);
        if (isBusy) {
          voxCpmSemaphore.reportBusy(2400);
        }
        if (params.refAbsPath && /404|not found|does not exist|upload/i.test(errMsg)) {
          uploadedRefCache.delete(`${VOXCPM_KHMER_SPACE_URL}::${params.refAbsPath}`);
          fileData = await uploadAudioToGradioSpace(VOXCPM_KHMER_SPACE_URL, params.refAbsPath);
        }
        const backoffMs = isBusy
          ? Math.min(8000, 2400 * attempt + Math.floor(Math.random() * 500))
          : Math.min(4500, 900 * attempt + Math.floor(Math.random() * 400));
        await new Promise((r) => setTimeout(r, backoffMs));
      }
    }

    if (!result) {
      throw lastErr || new Error("VoxCPM2-khmer space failed.");
    }
    const audioUrl =
      result.url ||
      (result.path ? `${VOXCPM_KHMER_SPACE_URL}/gradio_api/file=${result.path}` : "");
    if (!audioUrl) {
      throw new Error("VoxCPM2-khmer returned no audio URL.");
    }
    const safeAudioUrl = (await assertSafeExternalUrl(audioUrl)).toString();
    const audioRes = await fetch(safeAudioUrl, { signal: AbortSignal.timeout(25000) });
    if (!audioRes.ok) {
      throw new Error(`Failed downloading VoxCPM2-khmer audio (${audioRes.status})`);
    }
    const rawBuf = Buffer.from(await audioRes.arrayBuffer());
    if (rawBuf.length <= 44) {
      throw new Error("VoxCPM2-khmer returned empty audio.");
    }
    const extHint = audioUrl.toLowerCase().includes(".mp3") ? ".mp3" : ".wav";
    return convertAudioBufferTo48kWav(rawBuf, extHint);
  });
}

async function callLocalKhmerTtsPython(params: {
  pythonPath: string;
  text: string;
  modelId: string;
  preset?: string;
  style?: string | null;
  refAbsPath?: string;
  refText?: string;
  cfgValue: number;
  inferenceTimesteps: number;
  sentencePauseMs: number;
}): Promise<Buffer> {
  const scriptPath = path.join(VOXCPM2_VENDOR_DIR, "scripts", "khmer_tts.py");
  if (!fs.existsSync(scriptPath)) {
    throw new Error("Local scripts/khmer_tts.py not found.");
  }
  const tmpDir = createManagedTempDir("apsaradub-voxcpm2-py-");
  try {
    const outPath = path.join(tmpDir, "out.wav");
    const args: string[] = [
      scriptPath,
      "--text",
      params.text,
      "--model",
      params.modelId,
      "--output",
      outPath,
      "--cfg-value",
      String(params.cfgValue),
      "--inference-timesteps",
      String(params.inferenceTimesteps),
      "--sentence-pause-ms",
      String(params.sentencePauseMs),
    ];
    if (params.preset) {
      args.push("--preset", params.preset);
    }
    if (params.style) {
      args.push("--style", params.style);
    }
    if (params.refAbsPath && fs.existsSync(params.refAbsPath)) {
      const refWavPath = path.join(tmpDir, "ref_48k.wav");
      const rawRef = fs.readFileSync(params.refAbsPath);
      const extHint = path.extname(params.refAbsPath).toLowerCase() || ".wav";
      const wav48 = await convertAudioBufferTo48kWav(rawRef, extHint);
      fs.writeFileSync(refWavPath, wav48);
      if (params.refText?.trim()) {
        args.push("--prompt-wav", refWavPath, "--prompt-text", params.refText.trim());
      } else {
        args.push("--reference-wav", refWavPath);
      }
    }
    await execFileAsync(params.pythonPath, args, { timeout: 120000 });
    const wavBuf = fs.readFileSync(outPath);
    if (wavBuf.length <= 44) {
      throw new Error("khmer_tts.py returned empty WAV output.");
    }
    return convertAudioBufferTo48kWav(wavBuf, ".wav");
  } finally {
    cleanupManagedTempDir(tmpDir);
  }
}

const geminiQuotaTracker = new ModelQuotaTracker();

function isTimeoutOrDeadlineError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /504|DEADLINE_EXCEEDED|Deadline expired|timeout|timed out|ETIMEDOUT/i.test(
    msg
  );
}

function markAllGeminiModelsUnavailable() {
  geminiQuotaTracker.markAllModelsCoolingDown(
    [
      GEMINI_FLASH_LITE_MODEL,
      GEMINI_HYDROGEN_MODEL,
      GEMINI_TRANSCRIBE_MODEL,
    ],
    Date.now(),
    undefined,
    "project_unavailable"
  );
}

function areAllGeminiStudioModelsCoolingDown(): boolean {
  return (
    geminiQuotaTracker.isCoolingDown(GEMINI_FLASH_LITE_MODEL) &&
    geminiQuotaTracker.isCoolingDown(GEMINI_HYDROGEN_MODEL)
  );
}

function isTransientError(err: unknown): boolean {
  if (isDailyQuotaError(err) || isAuthKeyError(err) || isProjectTierUnavailableError(err)) {
    return false;
  }
  const msg = err instanceof Error ? err.message : String(err);
  return /500|INTERNAL|503|UNAVAILABLE|high demand|429|RESOURCE_EXHAUSTED|502|504|DEADLINE_EXCEEDED|timeout|timed out|ETIMEDOUT|ECONNRESET|EPIPE|fetch failed|network|socket|UND_ERR|SyntaxError|JSON/i.test(
    msg
  );
}

function parseJsonArrayResilient<T = Record<string, unknown>>(rawText: string): T[] {
  let cleaned = (rawText || "[]").trim();
  if (cleaned.startsWith("```")) {
    cleaned = cleaned
      .replace(/^```(?:json)?\s*/i, "")
      .replace(/\s*```$/i, "")
      .trim();
  }
  if (!cleaned) return [];
  try {
    const parsed = JSON.parse(cleaned);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    const startIdx = cleaned.indexOf("[");
    if (startIdx >= 0) {
      const slice = cleaned.slice(startIdx);
      const lastCompleteObj = slice.lastIndexOf("}");
      if (lastCompleteObj > 0) {
        try {
          const recovered = JSON.parse(`${slice.slice(0, lastCompleteObj + 1)}]`);
          if (Array.isArray(recovered)) return recovered;
        } catch {
          // fall through to throw below
        }
      }
    }
    throw new SyntaxError("Invalid JSON array returned by AI model.");
  }
}

function parseJsonObjectResilient<T = Record<string, unknown>>(rawText: string): T {
  let cleaned = (rawText || "{}").trim();
  if (cleaned.startsWith("```")) {
    cleaned = cleaned
      .replace(/^```(?:json)?\s*/i, "")
      .replace(/\s*```$/i, "")
      .trim();
  }
  if (!cleaned) return {} as T;
  try {
    const parsed = JSON.parse(cleaned);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as T;
    }
  } catch {
    const firstBrace = cleaned.indexOf("{");
    const lastBrace = cleaned.lastIndexOf("}");
    if (firstBrace >= 0 && lastBrace > firstBrace) {
      try {
        const recovered = JSON.parse(cleaned.slice(firstBrace, lastBrace + 1));
        if (recovered && typeof recovered === "object" && !Array.isArray(recovered)) {
          return recovered as T;
        }
      } catch {
        // fall through to throw
      }
    }
  }
  throw new SyntaxError("Invalid JSON object returned by AI model.");
}

function resolveSafeThinkingLevel(
  modelName: string,
  preferredLevel?: ThinkingLevel
): ThinkingLevel {
  if (
    modelName === "gemini-3.5-flash-lite" ||
    modelName === "gemini-3.1-flash-lite" ||
    modelName === "gemini-4-live"
  ) {
    if (!preferredLevel) return ThinkingLevel.MINIMAL;
    if (preferredLevel === ThinkingLevel.XHIGH) return ThinkingLevel.HIGH;
    return preferredLevel;
  }
  // gemini-4-hydrogen, gemini-4-neon, gemini-4-argon, gemini-4-carbon do NOT support ThinkingLevel.MINIMAL
  if (!preferredLevel || preferredLevel === ThinkingLevel.MINIMAL) {
    return ThinkingLevel.LOW;
  }
  if (
    preferredLevel === ThinkingLevel.XHIGH &&
    modelName !== "gemini-4-hydrogen" &&
    modelName !== "gemini-4-neon"
  ) {
    return ThinkingLevel.HIGH;
  }
  return preferredLevel;
}

function parseFriendlyApiError(err: unknown): {
  statusCode: number;
  message: string;
} {
  const raw = err instanceof Error ? err.message : String(err);
  let code = 500;
  let innerMsg = raw;

  for (let depth = 0; depth < 3; depth++) {
    try {
      const jsonMatch = innerMsg.match(/\{[\s\S]*\}/);
      if (!jsonMatch) break;
      const parsed = JSON.parse(jsonMatch[0]);
      if (parsed?.error?.code) code = Number(parsed.error.code) || code;
      if (typeof parsed?.error?.message === "string" && parsed.error.message.trim()) {
        innerMsg = parsed.error.message.trim();
        continue;
      }
      if (typeof parsed?.error === "string" && parsed.error.trim()) {
        innerMsg = parsed.error.trim();
        continue;
      }
      if (typeof parsed?.message === "string" && parsed.message.trim()) {
        innerMsg = parsed.message.trim();
        continue;
      }
      break;
    } catch {
      break;
    }
  }

  if (isProjectTierUnavailableError(err)) {
    return {
      statusCode: 403,
      message:
        "គម្រោង Google AI នេះមិនទាន់បើកដំណើរការ Gemini API ឥតគិតថ្លៃទេ — សូមបើក Billing ក្នុង Google AI Studio ឬប្តូរទៅ OpenAI Whisper សុទ្ធ (គ្មាន API Key)។",
    };
  }
  if (/Quota Cooldown|មិនប្តូរទៅ Whisper ទេ/i.test(raw)) {
    return {
      statusCode: 429,
      message: raw.replace(/^429:\s*/i, ""),
    };
  }
  if (isMissingGeminiKeyError(err)) {
    return {
      statusCode: 400,
      message: MISSING_GEMINI_KEY_ERROR,
    };
  }
  if (isZeroGpuQuotaError(err)) {
    return {
      statusCode: 429,
      message:
        "កូតាឥតគិតថ្លៃរបស់ VoxCPM2 ZeroGPU អស់បណ្តោះអាសន្ន — សូមជ្រើសម៉ាស៊ីន ApsaraVox 23 (Auto) ឬ Neural ខ្មែរ។",
    };
  }
  if (isBackendBusyError(err)) {
    return {
      statusCode: 503,
      message:
        "ម៉ាស៊ីន VoxCPM2 កំពុងជាប់រវល់ (Queue Busy) បណ្តោះអាសន្ន — សូមរង់ចាំបន្តិច ហើយព្យាយាមម្តងទៀត ឬជ្រើស ApsaraVox 23 (Auto)។",
    };
  }
  if (code === 503 || /503|UNAVAILABLE|high demand/i.test(raw)) {
    return {
      statusCode: 503,
      message:
        "ម៉ាស៊ីន AI កំពុងមានអ្នកប្រើប្រាស់ច្រើនបណ្តោះអាសន្ន (503 High Demand) — សូមរង់ចាំបន្តិច ហើយចុចព្យាយាមម្តងទៀត។",
    };
  }
  if (code === 504 || isTimeoutOrDeadlineError(err)) {
    return {
      statusCode: 504,
      message:
        "ម៉ាស៊ីន AI ចំណាយពេលលើសកំណត់ (504 Deadline Exceeded) — សូមព្យាយាមម្តងទៀត ឬបន្ថយទំហំវីដេអូ។",
    };
  }
  if (code === 429 || /429|RESOURCE_EXHAUSTED/i.test(raw)) {
    return {
      statusCode: 429,
      message:
        "សំណើទៅកាន់ម៉ាស៊ីន AI លើសកម្រិតកំណត់បណ្តោះអាសន្ន (429) — សូមរង់ចាំបន្តិច ហើយព្យាយាមម្តងទៀត។",
    };
  }
  if (code === 403 || (code === 400 && /API_KEY_INVALID|PERMISSION_DENIED/i.test(raw))) {
    return {
      statusCode: code,
      message:
        "សូមពិនិត្យ GEMINI_API_KEY របស់អ្នកក្នុងផ្ទាំង Settings > Secrets។",
    };
  }
  return { statusCode: code >= 400 && code < 600 ? code : 500, message: innerMsg };
}

function logApiRouteError(
  label: string,
  err: unknown
): { statusCode: number; message: string } {
  const formatted = parseFriendlyApiError(err);
  if (
    formatted.statusCode === 400 ||
    formatted.statusCode === 401 ||
    formatted.statusCode === 403 ||
    formatted.statusCode === 429
  ) {
    console.warn(`${label} (${formatted.statusCode}): ${formatted.message}`);
  } else {
    console.error(`${label}:`, err);
  }
  return formatted;
}

function getPureGeminiPreflightBlockError(engineRoute: string): {
  statusCode: number;
  error: string;
} | null {
  if (engineRoute !== "gemini_pure") return null;
  if (!areAllGeminiStudioModelsCoolingDown()) return null;
  if (geminiQuotaTracker.isProjectUnavailable()) {
    return {
      statusCode: 403,
      error:
        "គម្រោង Google AI នេះមិនទាន់បើកដំណើរការ Gemini API ឥតគិតថ្លៃទេ — សូមបើក Billing ក្នុង Google AI Studio ឬប្តូរទៅ OpenAI Whisper សុទ្ធ (គ្មាន API Key)។",
    };
  }
  return {
    statusCode: 429,
    error:
      "ម៉ូដែល Gemini ទាំងអស់កំពុងជាប់ Quota Cooldown — មិនប្តូរទៅ Whisper ទេ ដោយសារអ្នកកំពុងជ្រើស Gemini សុទ្ធ។",
  };
}

async function callWithRetry<T>(
  fn: () => Promise<T>,
  maxAttempts = 3,
  baseDelayMs = 900,
  skipRetryOnTimeout = false
): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      if (
        isDailyQuotaError(err) ||
        isAuthKeyError(err) ||
        isProjectTierUnavailableError(err) ||
        (skipRetryOnTimeout && isTimeoutOrDeadlineError(err)) ||
        !isTransientError(err) ||
        attempt === maxAttempts
      ) {
        throw err;
      }
      const jitter = Math.floor(Math.random() * 450);
      const waitMs = baseDelayMs * Math.pow(2, attempt - 1) + jitter;
      await new Promise((r) => setTimeout(r, waitMs));
    }
  }
  throw lastErr;
}


function createSilent48kWav(durationSec = 0.45): Buffer {
  const sampleRate = 48000;
  const numSamples = Math.max(4800, Math.round(sampleRate * durationSec));
  const pcmBytes = numSamples * 2;
  const out = Buffer.alloc(44 + pcmBytes);
  out.write("RIFF", 0, "ascii");
  out.writeUInt32LE(36 + pcmBytes, 4);
  out.write("WAVE", 8, "ascii");
  out.write("fmt ", 12, "ascii");
  out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20);
  out.writeUInt16LE(1, 22);
  out.writeUInt32LE(sampleRate, 24);
  out.writeUInt32LE(sampleRate * 2, 28);
  out.writeUInt16LE(2, 32);
  out.writeUInt16LE(16, 34);
  out.write("data", 36, "ascii");
  out.writeUInt32LE(pcmBytes, 40);
  return out;
}

function escapeXmlForSsml(input: string): string {
  return input
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F]/g, " ")
    .replace(/&/g, " និង ")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;")
    .replace(/\s+/g, " ")
    .trim();
}

async function quickTranslateChineseCueToKhmer(chineseText: string): Promise<string> {
  if (!getGeminiApiKey() || areAllGeminiStudioModelsCoolingDown()) {
    return translateSingleKeyless(chineseText, "zh", "km");
  }
  for (const model of [GEMINI_FLASH_LITE_MODEL, GEMINI_HYDROGEN_MODEL] as const) {
    if (geminiQuotaTracker.isCoolingDown(model)) continue;
    try {
      const res = await getAi().models.generateContent({
        model,
        contents: chineseText,
        config: {
          httpOptions: { timeout: 15000 },
          systemInstruction:
            "Translate this single Chinese drama dialogue line into concise natural spoken Cambodian Khmer only. Return only the Khmer translation.",
          thinkingConfig: {
            thinkingLevel: resolveSafeThinkingLevel(model, ThinkingLevel.MINIMAL),
          },
        },
      });
      const out = (res.text || "").trim();
      if (out) return out;
    } catch (err) {
      if (isProjectTierUnavailableError(err)) {
        markAllGeminiModelsUnavailable();
        break;
      }
      if (isDailyQuotaError(err)) {
        geminiQuotaTracker.markDailyQuotaExhausted(model, err);
      }
      if (isAuthKeyError(err)) {
        break;
      }
    }
  }
  return translateSingleKeyless(chineseText, "zh", "km");
}

async function decodeFileTo16kPcmAcoustics(
  absPath: string
): Promise<PcmAcousticStats> {
  const { stdout } = await execFileAsync(
    "ffmpeg",
    [
      "-loglevel",
      "error",
      "-nostdin",
      "-i",
      absPath,
      "-t",
      "12",
      "-ar",
      "16000",
      "-ac",
      "1",
      "-f",
      "s16le",
      "pipe:1",
    ],
    { encoding: "buffer", maxBuffer: 12 * 1024 * 1024, timeout: 10000 }
  );
  const count = Math.floor(stdout.length / 2);
  const pcm = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    pcm[i] = stdout.readInt16LE(i * 2) / 32768;
  }
  return analyzePcm16kAcoustics(pcm, "auto", "TtsSource");
}

async function applyAcousticVoiceMatchingFilters(params: {
  inputBuffer: Buffer;
  extHint: string;
  targetProfile: VoiceAcousticProfile;
  targetPitchHz?: number;
  ageGroup?: string;
  ageYears?: number;
  emotion?: string;
  volAdjust?: number;
  preserveNaturalDelivery?: boolean;
  clausePitchScale?: number;
  clauseTempoScale?: number;
  clauseGainScale?: number;
  skipNormalize?: boolean;
}): Promise<Buffer> {
  const tmpDir = createManagedTempDir("apsaradub-clone-");
  const safeExt = sanitizeAudioExtHint(params.extHint, ".wav");
  const inPath = path.join(tmpDir, `in${safeExt}`);
  const outPath = path.join(tmpDir, "out.wav");
  try {
    fs.writeFileSync(inPath, params.inputBuffer);
    const sourceStats = await decodeFileTo16kPcmAcoustics(inPath);
    const plan = buildAcousticClonePlan({
      source: sourceStats,
      target: params.targetProfile,
      targetPitchHz: params.targetPitchHz,
      ageGroup: params.ageGroup,
      ageYears: params.ageYears,
      emotion: params.emotion,
      volAdjust: params.volAdjust,
      preserveNaturalDelivery: params.preserveNaturalDelivery,
      clausePitchScale: params.clausePitchScale,
      clauseTempoScale: params.clauseTempoScale,
      clauseGainScale: params.clauseGainScale,
    });

    await execFileAsync(
      "ffmpeg",
      [
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        inPath,
        "-af",
        plan.ffmpegFilterGraph,
        "-ar",
        "48000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        outPath,
      ],
      { timeout: 22000 }
    );
    const filteredWav = fs.readFileSync(outPath);
    return params.skipNormalize ? filteredWav : normalizeWavVoiceClarity(filteredWav);
  } finally {
    cleanupManagedTempDir(tmpDir);
  }
}

async function callLocalGradioVoxCpmServer(params: {
  localUrl: string;
  text: string;
  style?: string;
  cfgValue?: number;
  inferenceTimesteps?: number;
  refAbsPath?: string;
  refText?: string;
}): Promise<Buffer> {
  const safeOrigin = new URL(params.localUrl).origin;
  const fileData: GradioFileData | null = params.refAbsPath
    ? await uploadAudioToGradioSpace(params.localUrl, params.refAbsPath)
    : null;
  const callRes = await fetch(`${params.localUrl}/gradio_api/call/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      data: [
        params.text,
        fileData,
        fileData ? params.refText?.trim() || "" : "",
        Math.min(3.0, Math.max(1.0, Number(params.cfgValue) || 2.0)),
        Math.min(30, Math.max(4, Math.round(params.inferenceTimesteps || 10))),
        false,
        false,
      ],
    }),
    signal: AbortSignal.timeout(30000),
  });
  if (!callRes.ok) {
    throw new Error(`Local Gradio VoxCPM2-khmer failed (${callRes.status})`);
  }
  const { event_id } = await readUpstreamJsonSafe<{ event_id?: string }>(
    callRes,
    "Local Gradio VoxCPM2-khmer"
  );
  if (!event_id) {
    throw new Error("Local Gradio VoxCPM2-khmer missing event_id.");
  }
  const sseRes = await fetch(
    `${params.localUrl}/gradio_api/call/generate/${event_id}`,
    { signal: AbortSignal.timeout(90000) }
  );
  if (!sseRes.ok) {
    throw new Error(`Local Gradio VoxCPM2-khmer stream failed (${sseRes.status})`);
  }
  const result = await readGradioSseResultFast(sseRes);
  const rawAudioUrl =
    result.url ||
    (result.path ? `${params.localUrl}/gradio_api/file=${result.path}` : "");
  if (!rawAudioUrl) {
    throw new Error("Local Gradio VoxCPM2-khmer returned no audio URL.");
  }
  const resolvedUrl = new URL(rawAudioUrl, safeOrigin);
  if (resolvedUrl.origin !== safeOrigin) {
    throw new Error("Blocked cross-origin audio URL from local VoxCPM2-khmer bridge.");
  }
  const audioRes = await fetch(resolvedUrl.toString(), {
    signal: AbortSignal.timeout(25000),
  });
  if (!audioRes.ok) {
    throw new Error(`Failed downloading local Gradio audio (${audioRes.status})`);
  }
  const rawBuf = Buffer.from(await audioRes.arrayBuffer());
  if (rawBuf.length <= 44) {
    throw new Error("Local Gradio VoxCPM2-khmer returned empty audio.");
  }
  const extHint = rawAudioUrl.toLowerCase().includes(".mp3") ? ".mp3" : ".wav";
  return convertAudioBufferTo48kWav(rawBuf, extHint);
}

async function callLocalVoxCpmServer(params: {
  localUrl: string;
  text: string;
  voiceName: string;
  preset?: string;
  style?: string;
  cfgValue?: number;
  inferenceTimesteps?: number;
  modelId?: string;
  localModelPath?: string;
  refAbsPath?: string;
  refText?: string;
}): Promise<Buffer> {
  const referenceWavBase64 =
    params.refAbsPath && fs.existsSync(params.refAbsPath)
      ? fs.readFileSync(params.refAbsPath).toString("base64")
      : undefined;
  const res = await fetch(`${params.localUrl}/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text: params.text,
      voice: params.voiceName,
      preset: params.preset || "storyteller",
      clone_mode: params.refText ? "continuation" : "zeroshot",
      style: params.style || "",
      cfg_value: params.cfgValue ?? 2.0,
      inference_timesteps: params.inferenceTimesteps ?? 10,
      model: params.localModelPath || params.modelId || VOXCPM2_KHMER_HF_REPO_ID,
      ...(params.localModelPath ? { local_model_path: params.localModelPath } : {}),
      prompt_text: params.refText || "",
      ...(referenceWavBase64 ? { reference_wav_base64: referenceWavBase64 } : {}),
    }),
    signal: AbortSignal.timeout(60000),
  });
  if (res.status === 404 || res.status === 405) {
    return callLocalGradioVoxCpmServer({
      localUrl: params.localUrl,
      text: params.text,
      style: params.style,
      cfgValue: params.cfgValue,
      inferenceTimesteps: params.inferenceTimesteps,
      refAbsPath: params.refAbsPath,
      refText: params.refText,
    });
  }
  if (!res.ok) {
    throw new Error(`Local VoxCPM2-khmer server failed (${res.status})`);
  }
  const ct = (res.headers.get("content-type") || "").toLowerCase();
  if (ct.includes("application/json")) {
    const jsonPayload = (await res.json()) as {
      audio_base64?: string;
      audioBase64?: string;
      wav_base64?: string;
      audio?: string;
      url?: string;
      format?: string;
    };
    const b64Raw =
      jsonPayload.audio_base64 ||
      jsonPayload.audioBase64 ||
      jsonPayload.wav_base64 ||
      jsonPayload.audio ||
      "";
    if (b64Raw.trim()) {
      const cleanedB64 = stripAudioBase64DataUriPrefix(b64Raw);
      const rawBuf = Buffer.from(cleanedB64, "base64");
      if (rawBuf.length <= 44) {
        throw new Error("Local VoxCPM2-khmer server returned empty JSON audio.");
      }
      const extHint = String(jsonPayload.format || "").toLowerCase() === "mp3" ? ".mp3" : ".wav";
      return convertAudioBufferTo48kWav(rawBuf, extHint);
    }
    if (typeof jsonPayload.url === "string" && jsonPayload.url.trim()) {
      const safeOrigin = new URL(params.localUrl).origin;
      const resolvedUrl = new URL(jsonPayload.url.trim(), safeOrigin);
      if (resolvedUrl.origin !== safeOrigin) {
        throw new Error("Blocked cross-origin audio URL from local bridge.");
      }
      const audioRes = await fetch(resolvedUrl.toString(), {
        signal: AbortSignal.timeout(25000),
      });
      if (!audioRes.ok) {
        throw new Error(`Failed downloading local bridge audio (${audioRes.status})`);
      }
      const rawBuf = Buffer.from(await audioRes.arrayBuffer());
      const extHint = resolvedUrl.pathname.toLowerCase().endsWith(".mp3") ? ".mp3" : ".wav";
      return convertAudioBufferTo48kWav(rawBuf, extHint);
    }
    throw new Error("Local VoxCPM2-khmer server returned invalid JSON without audio.");
  }
  const rawBuf = Buffer.from(await res.arrayBuffer());
  if (rawBuf.length <= 44) {
    throw new Error("Local VoxCPM2-khmer server returned empty audio.");
  }
  const extHint = ct.includes("mpeg") || ct.includes("mp3") ? ".mp3" : ".wav";
  return convertAudioBufferTo48kWav(rawBuf, extHint);
}

async function synthesizeWithGeminiTtsDetailed(params: {
  text: string;
  gender: string;
  ageGroup?: string;
  ageYears?: number;
  emotion?: string;
  breathLevel?: string;
  preset?: string;
  style?: string;
  persona?: string;
  targetProfile: VoiceAcousticProfile;
  targetPitchHz?: number;
  geminiTtsModel?: string;
  listenModelProfile?: string;
  strictGemini?: boolean;
}): Promise<{
  wavBuffer: Buffer;
  modelUsed: string;
  linkedLiveProfile: string;
  linkedLiveLabel: string;
}> {
  if (!getGeminiApiKey()) {
    throw new Error(MISSING_GEMINI_KEY_ERROR);
  }
  if (!params.strictGemini && Date.now() < geminiTtsCooldownUntil) {
    throw new Error("Gemini TTS quota cooldown active.");
  }

  const ttsRoute = resolveGeminiTtsModelOrder({
    geminiTtsModelRaw: params.geminiTtsModel,
    listenModelProfileRaw: params.listenModelProfile,
  });

  const geminiVoice = pickGeminiPrebuiltVoice(params.gender, params.preset);
  const combinedStyle = [params.style, ttsRoute.liveStyleHint]
    .filter(Boolean)
    .join(". ");
  const cleanStyle = buildControlInstruction({
    style: combinedStyle,
    persona: params.persona,
    emotion: params.emotion,
    breathLevel: params.breathLevel,
    ageGroup: params.ageGroup,
    ageYears: params.ageYears,
    gender: params.gender,
  });
  const trimmedText = preserveVocalTagsForGemini(params.text).slice(0, 1500);
  const attempts: Array<{ model: string; delayMs: number }> = [
    { model: ttsRoute.primaryTtsModel, delayMs: 0 },
    { model: ttsRoute.backupTtsModel, delayMs: 250 },
  ];

  let lastErr: unknown = null;
  let wavBuf: Buffer | null = null;
  let modelUsed: string = ttsRoute.primaryTtsModel;
  let quotaFailures = 0;

  for (const attempt of attempts) {
    if (attempt.delayMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, attempt.delayMs));
    }
    try {
      const res = await getTtsAi().models.generateContent({
        model: attempt.model,
        contents: [
          {
            role: "user",
            parts: [
              {
                text: trimmedText,
                speechMetadata: { style: cleanStyle },
              },
            ],
          },
        ],
        config: {
          httpOptions: { timeout: 25000 },
          responseModalities: ["AUDIO"],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: geminiVoice },
            },
          },
        },
      });
      const parts = res.candidates?.[0]?.content?.parts ?? [];
      const audioPart = parts.find((p) => p.inlineData?.data);
      const base64Audio = audioPart?.inlineData?.data;
      if (!base64Audio) {
        lastErr = new Error(`Gemini TTS (${attempt.model}) returned empty audio.`);
        continue;
      }
      const candidateBuf = Buffer.from(base64Audio, "base64");
      if (candidateBuf.length <= 44) {
        lastErr = new Error(`Gemini TTS (${attempt.model}) returned empty buffer.`);
        continue;
      }
      wavBuf = candidateBuf;
      modelUsed = attempt.model;
      break;
    } catch (err) {
      lastErr = err;
      if (isAuthKeyError(err) || isProjectTierUnavailableError(err)) {
        if (!params.strictGemini) {
          geminiTtsCooldownUntil = Date.now() + 15 * 60 * 1000;
        }
        break;
      }
      if (isDailyQuotaError(err)) {
        quotaFailures++;
      }
    }
  }
  if (!wavBuf) {
    if (quotaFailures >= attempts.length) {
      geminiTtsCooldownUntil = Date.now() + 15 * 60 * 1000;
    }
    throw lastErr instanceof Error
      ? lastErr
      : new Error("Gemini TTS returned empty audio.");
  }
  const processedWav = await applyAcousticVoiceMatchingFilters({
    inputBuffer: wavBuf,
    extHint: ".wav",
    targetProfile: params.targetProfile,
    targetPitchHz: params.targetPitchHz,
    ageGroup: params.ageGroup,
    ageYears: params.ageYears,
    emotion: params.emotion,
    preserveNaturalDelivery: true,
  });
  return {
    wavBuffer: processedWav,
    modelUsed,
    linkedLiveProfile: ttsRoute.linkedLiveProfile,
    linkedLiveLabel: ttsRoute.linkedLiveLabel,
  };
}

async function synthesizeWithGeminiTtsFallback(params: {
  text: string;
  gender: string;
  ageGroup?: string;
  ageYears?: number;
  emotion?: string;
  breathLevel?: string;
  preset?: string;
  style?: string;
  persona?: string;
  targetProfile: VoiceAcousticProfile;
  targetPitchHz?: number;
  geminiTtsModel?: string;
  listenModelProfile?: string;
}): Promise<Buffer> {
  const res = await synthesizeWithGeminiTtsDetailed({
    ...params,
    strictGemini: false,
  });
  return res.wavBuffer;
}

function splitTextForGoogleTts(text: string, maxLen = 160): string[] {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return [];
  if (clean.length <= maxLen) return [clean];

  const clauses = clean
    .replace(/([។៕。！？.!?]+)/g, "$1\n")
    .split("\n")
    .map((c) => c.trim())
    .filter(Boolean);

  const chunks: string[] = [];
  for (const clause of clauses) {
    if (clause.length <= maxLen) {
      chunks.push(clause);
      continue;
    }
    const words = clause.split(/\s+/);
    let curr = "";
    for (const w of words) {
      if (w.length > maxLen) {
        if (curr) {
          chunks.push(curr);
          curr = "";
        }
        for (let i = 0; i < w.length; i += maxLen) {
          chunks.push(w.slice(i, i + maxLen));
        }
      } else if (!curr) {
        curr = w;
      } else if (curr.length + 1 + w.length <= maxLen) {
        curr += ` ${w}`;
      } else {
        chunks.push(curr);
        curr = w;
      }
    }
    if (curr) chunks.push(curr);
  }
  return chunks.filter((c) => /[\p{L}\p{N}]/u.test(c));
}

async function fetchGoogleTranslateMp3Buffer(
  text: string,
  lang: string
): Promise<Buffer> {
  const chunks = splitTextForGoogleTts(text, 160);
  if (chunks.length === 0) {
    return Buffer.alloc(0);
  }
  const fetchChunk = async (chunk: string): Promise<Buffer> => {
    const clients = ["tw-ob", "gtx"] as const;
    let lastErr: unknown;
    for (let attempt = 0; attempt < 2; attempt++) {
      for (const client of clients) {
        try {
          const url = `https://translate.google.com/translate_tts?ie=UTF-8&tl=${encodeURIComponent(
            lang
          )}&client=${client}&q=${encodeURIComponent(chunk)}`;
          const res = await fetch(url, {
            headers: {
              "User-Agent":
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            },
            signal: AbortSignal.timeout(9000),
          });
          if (!res.ok) {
            lastErr = new Error(`Google Translate TTS failed with status ${res.status}`);
            continue;
          }
          const buf = Buffer.from(await res.arrayBuffer());
          if (buf.length >= 128) {
            return buf;
          }
          lastErr = new Error("Google Translate TTS returned empty audio.");
        } catch (err) {
          lastErr = err;
        }
      }
      if (attempt === 0) {
        await new Promise((r) => setTimeout(r, 180 + Math.floor(Math.random() * 140)));
      }
    }
    throw lastErr instanceof Error
      ? lastErr
      : new Error("Google Translate TTS failed.");
  };

  const mp3Parts = await Promise.all(chunks.map((chunk) => fetchChunk(chunk)));
  const combinedMp3 = Buffer.concat(mp3Parts);
  if (combinedMp3.length < 128) {
    throw new Error("Google Translate TTS returned empty audio.");
  }
  return combinedMp3;
}

async function synthesizeWithGoogleTranslateTtsFallback(params: {
  text: string;
  lang: string;
  targetProfile: VoiceAcousticProfile;
  targetPitchHz?: number;
  ageGroup?: string;
  ageYears?: number;
  emotion?: string;
}): Promise<Buffer> {
  const combinedMp3 = await fetchGoogleTranslateMp3Buffer(params.text, params.lang);
  if (combinedMp3.length < 128) {
    throw new Error("Google Translate TTS returned empty audio.");
  }

  return applyAcousticVoiceMatchingFilters({
    inputBuffer: combinedMp3,
    extHint: ".mp3",
    targetProfile: params.targetProfile,
    targetPitchHz: params.targetPitchHz,
    ageGroup: params.ageGroup,
    ageYears: params.ageYears,
    emotion: params.emotion,
  });
}

function cleanTextForEdgeNeural(input: string): string {
  return input
    .replace(/[\u200B-\u200D\uFEFF]/g, "")
    .replace(/[「」『』【】《》〈〉♪♫★☆•·]/g, " ")
    .replace(/\p{Extended_Pictographic}/gu, " ")
    .replace(/[。]/g, "។ ")
    .replace(/[！]/g, "! ")
    .replace(/[？]/g, "? ")
    .replace(/[，、]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

async function runSingleEdgeTtsRequest(params: {
  voiceId: string;
  ssmlSafeText: string;
}): Promise<{ mp3Buf: Buffer | null; err?: unknown; isHandshakeError: boolean }> {
  return edgeTtsGate.run(async () => {
    // Pass plain text without <prosody> tags because Edge km-KH frequently drops streams containing <prosody>.
    const tts = new MsEdgeTTS({ connectionTimeoutMs: 6000, synthesisTimeoutMs: 8500 });
    let handshakeCompleted = false;
    try {
      await tts.setMetadata(params.voiceId, OUTPUT_FORMAT.AUDIO_24KHZ_48KBITRATE_MONO_MP3);
      handshakeCompleted = true;
      const { audioStream } = tts.toStream(params.ssmlSafeText);

      const chunks: Buffer[] = [];
      for await (const chunk of audioStream) {
        chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
      }
      const combined = Buffer.concat(chunks);
      if (combined.length >= 128) {
        return { mp3Buf: combined, isHandshakeError: false };
      }
      return {
        mp3Buf: null,
        err: new Error("Edge Neural Khmer TTS returned empty audio."),
        isHandshakeError: false,
      };
    } catch (err) {
      return {
        mp3Buf: null,
        err,
        isHandshakeError: !handshakeCompleted,
      };
    } finally {
      try {
        tts.close();
      } catch {
        // ignore close errors
      }
    }
  });
}

async function synthesizeWithEdgeKhmerTts(params: {
  text: string;
  gender: string;
  ageGroup?: string;
  ageYears?: number;
  voiceName: string;
  emotion?: string;
  breathLevel?: string;
  preset?: string;
  style?: string;
  persona?: string;
  targetPitchHz?: number;
  targetProfile?: VoiceAcousticProfile;
  preserveOriginalLanguage?: boolean;
  lang?: string;
  steadyStyle?: boolean;
}): Promise<Buffer> {
  const rawInput = params.text.trim();

  // Detect untranslated CJK BEFORE converting CJK punctuation ("。") into Khmer ("។")
  const hasKhmerLettersInit = /[\u1780-\u17D2\u17E0-\u17E9]/.test(rawInput);
  const hasLatinInit = /[A-Za-z]/.test(rawInput);
  const hasCjkInit = /[\u4E00-\u9FFF]/.test(rawInput);

  let rawText = rawInput;
  if (!params.preserveOriginalLanguage) {
    if (hasCjkInit && !hasKhmerLettersInit && !hasLatinInit) {
      try {
        const translated = await quickTranslateChineseCueToKhmer(sanitizeTextForSpeech(rawInput));
        rawText = /[\p{L}\p{N}]/u.test(translated) ? translated : rawInput;
      } catch {
        rawText = rawInput;
      }
    } else if (hasCjkInit && hasKhmerLettersInit) {
      const khmerOnly = rawInput.replace(/[\u4E00-\u9FFF]+/g, " ");
      rawText = /[\p{L}\p{N}]/u.test(khmerOnly) ? khmerOnly : rawInput;
    }
  }

  // Keep vocal markup tags (<breath>, <sigh>, <gasp>, <laugh>, <cry>, <sob>) intact for prosody splitting
  const rawTextWithTags = cleanTextForEdgeNeural(rawText);
  const plainText = sanitizeTextForSpeech(rawTextWithTags);

  // If line contains only punctuation / pauses (e.g. "..." or "។"), return clean silence instead of failing batch
  if (!plainText || !/[\p{L}\p{N}]/u.test(plainText)) {
    return createSilent48kWav(0.45);
  }

  const ssmlSafeText = escapeXmlForSsml(plainText);
  if (!ssmlSafeText || !/[\p{L}\p{N}]/u.test(ssmlSafeText)) {
    return createSilent48kWav(0.45);
  }

  const ttsRoute = resolveEdgeAndGttsLanguage(
    plainText,
    params.preserveOriginalLanguage ? params.lang : undefined,
    params.gender
  );
  const voiceId = ttsRoute.edgeVoiceId;
  const gttsLang = ttsRoute.gttsLang;

  let targetProfile =
    params.targetProfile ||
    lookupBuiltinApsara23Profile(params.voiceName) ||
    (await resolveTargetVoiceAcousticProfile({
      voiceName: params.voiceName,
      gender: params.gender,
    }));
  if (params.gender === "male" && targetProfile.gender !== "male") {
    targetProfile = APSARA_23_ACOUSTIC_PROFILES.Arun;
  } else if (params.gender === "female" && targetProfile.gender !== "female") {
    targetProfile = APSARA_23_ACOUSTIC_PROFILES.Maly;
  }

  // For English lines when Gemini TTS is active (and steadyStyle is disabled), prefer Gemini TTS
  if (
    !params.steadyStyle &&
    gttsLang === "en" &&
    getGeminiApiKey() &&
    Date.now() >= geminiTtsCooldownUntil
  ) {
    try {
      const geminiEnWav = await synthesizeWithGeminiTtsFallback({
        text: rawTextWithTags,
        gender: params.gender,
        ageGroup: params.ageGroup,
        ageYears: params.ageYears,
        emotion: params.emotion,
        breathLevel: params.breathLevel,
        preset: params.preset,
        style: params.style,
        persona: params.persona,
        targetProfile,
        targetPitchHz: params.targetPitchHz,
      });
      if (hasAudibleWavSignal(geminiEnWav)) {
        return geminiEnWav;
      }
    } catch {
      // fall through to Edge/GTTS pipeline
    }
  }

  // Edge request helper with multi-attempt retry so km-KH-PisethNeural / SreymomNeural do not drop into GTTS
  const tryEdgeOnce = async (
    clauseRaw: string
  ): Promise<{ mp3Buf: Buffer | null; err?: unknown }> => {
    const clauseSsml = escapeXmlForSsml(clauseRaw);
    if (!clauseSsml || !/[\p{L}\p{N}]/u.test(clauseSsml)) {
      return { mp3Buf: null };
    }
    if (!params.steadyStyle && Date.now() < edgeWsCooldownUntil) {
      return { mp3Buf: null };
    }
    const maxAttempts = params.steadyStyle ? 7 : 3;
    let lastAttemptErr: unknown;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      if (attempt > 0) {
        const delayMs = 260 * attempt + Math.floor(Math.random() * 220);
        await new Promise((resolve) => setTimeout(resolve, delayMs));
      }
      const res = await runSingleEdgeTtsRequest({
        voiceId,
        ssmlSafeText: clauseSsml,
      });
      if (res.mp3Buf) {
        edgeConsecutiveConnErrors = 0;
        edgeConsecutiveStreamDrops = 0;
        return { mp3Buf: res.mp3Buf };
      }
      lastAttemptErr = res.err;
      if (!params.steadyStyle) {
        if (res.isHandshakeError) {
          edgeConsecutiveConnErrors++;
          if (edgeConsecutiveConnErrors >= 10) {
            edgeWsCooldownUntil = Date.now() + 15 * 1000;
          }
        } else {
          edgeConsecutiveStreamDrops++;
          if (edgeConsecutiveStreamDrops >= 10) {
            edgeWsCooldownUntil = Date.now() + 15 * 1000;
          }
        }
      }
    }
    return { mp3Buf: null, err: lastAttemptErr };
  };

  let lastEdgeErr: unknown;

  // Steady-style pure Neural Khmer mode:
  // Serialize Edge WebSocket requests with up to 7 attempts so Edge delivers pure km-KH-PisethNeural/SreymomNeural.
  // If Edge still drops a clause in emergency fallback, match pitch cleanly to Piseth (~134Hz) or Sreymom (~195Hz).
  if (params.steadyStyle) {
    const steadyClauses =
      plainText.length > 180 ? splitTextForGoogleTts(plainText, 180) : [plainText];
    const steadyFallbackProfile: VoiceAcousticProfile =
      targetProfile.gender === "male"
        ? { ...APSARA_23_ACOUSTIC_PROFILES.Arun, f0Hz: 134, sylRate: 7.94 }
        : { ...APSARA_23_ACOUSTIC_PROFILES.Maly, f0Hz: 195 };
    const steadyChunkWavs: Buffer[] = [];
    for (const clause of steadyClauses) {
      const edgeRes = await tryEdgeOnce(clause);
      let chunkMp3 = edgeRes.mp3Buf;
      let fromEdge = Boolean(chunkMp3 && chunkMp3.length >= 128);
      if (!fromEdge && edgeRes.err) {
        lastEdgeErr = edgeRes.err;
      }
      if (!fromEdge) {
        try {
          const gtChunk = await fetchGoogleTranslateMp3Buffer(clause, gttsLang);
          if (gtChunk.length >= 128) {
            chunkMp3 = gtChunk;
          }
        } catch (gtErr) {
          lastEdgeErr = gtErr;
        }
      }
      if (chunkMp3 && chunkMp3.length >= 128) {
        const wavChunk = fromEdge
          ? await convertAudioBufferTo48kWav(chunkMp3, ".mp3")
          : await applyAcousticVoiceMatchingFilters({
              inputBuffer: chunkMp3,
              extHint: ".mp3",
              targetProfile: steadyFallbackProfile,
              emotion: "natural",
              skipNormalize: true,
            });
        steadyChunkWavs.push(trimWavLeadingTrailingSilence(wavChunk));
      }
    }
    if (steadyChunkWavs.length === steadyClauses.length && steadyChunkWavs.length > 0) {
      const combinedWav =
        steadyChunkWavs.length === 1
          ? steadyChunkWavs[0]
          : concatenateWavBuffersWithPause(steadyChunkWavs, 90);
      const finalSteadyWav = normalizeWavVoiceClarity(combinedWav);
      if (hasAudibleWavSignal(finalSteadyWav)) {
        return finalSteadyWav;
      }
    }
  }

  // Humanized Multi-Clause Prosody & Organic Breath Engine (active only when steadyStyle is off)
  const segments = params.steadyStyle
    ? []
    : splitHumanizedSpeechSegments(rawTextWithTags, {
        emotion: params.emotion,
        breathLevel: params.breathLevel,
        preset: params.preset,
        maxSegments: 4,
      });

  if (segments.length >= 1) {
    try {
      const rawAudioClauses = await Promise.all(
        segments.map(async (seg) => {
          const segSpeakable = sanitizeTextForSpeech(seg.text);
          if (!segSpeakable || !/[\p{L}\p{N}]/u.test(segSpeakable)) {
            return { seg, mp3Buf: null as Buffer | null };
          }
          const edgeRes = await tryEdgeOnce(segSpeakable);
          if (edgeRes.mp3Buf && edgeRes.mp3Buf.length >= 128) {
            return { seg, mp3Buf: edgeRes.mp3Buf };
          }
          if (edgeRes.err) lastEdgeErr = edgeRes.err;
          const gtChunk = await fetchGoogleTranslateMp3Buffer(segSpeakable, gttsLang);
          return { seg, mp3Buf: gtChunk };
        })
      );

      const validClauses = rawAudioClauses.filter(
        (item): item is { seg: (typeof segments)[number]; mp3Buf: Buffer } =>
          Boolean(item.mp3Buf && item.mp3Buf.length >= 128)
      );

      if (validClauses.length === rawAudioClauses.length && validClauses.length > 0) {
        const processedChunks: Array<{
          wav: Buffer;
          pauseAfterMs: number;
          breathBefore?: "breath" | "sigh" | "gasp" | "laugh" | null;
          breathAfter?: "breath" | "sigh" | "gasp" | "laugh" | null;
        }> = [];
        for (const item of validClauses) {
          const filteredClause = await applyAcousticVoiceMatchingFilters({
            inputBuffer: item.mp3Buf,
            extHint: ".mp3",
            targetProfile,
            targetPitchHz: params.targetPitchHz,
            ageGroup: params.ageGroup,
            ageYears: params.ageYears,
            emotion: params.emotion,
            clausePitchScale: item.seg.pitchScale,
            clauseTempoScale: item.seg.tempoScale,
            clauseGainScale: item.seg.gainScale,
            skipNormalize: true,
          });
          const trimmedClause = trimWavLeadingTrailingSilence(filteredClause);
          processedChunks.push({
            wav: trimmedClause,
            pauseAfterMs: item.seg.pauseAfterMs,
            breathBefore: item.seg.breathBefore,
            breathAfter: item.seg.breathAfter,
          });
        }

        const stitched = concatenateHumanizedSpeechChunks(processedChunks, {
          gender: targetProfile.gender,
          breathLevel: params.breathLevel,
          f0Hz: targetProfile.f0Hz,
        });
        const finalHumanWav = normalizeWavVoiceClarity(stitched);
        if (hasAudibleWavSignal(finalHumanWav)) {
          return finalHumanWav;
        }
      }
    } catch (humanErr) {
      lastEdgeErr = humanErr;
    }
  }

  // Whole-line fallback path if steady or multi-clause path fails for any edge case
  const edgeClauses =
    plainText.length > 160 ? splitTextForGoogleTts(plainText, 160) : [plainText];

  const fallbackClauseWavs: Buffer[] = [];
  for (const clause of edgeClauses) {
    const res = await tryEdgeOnce(clause);
    let mp3Chunk = res.mp3Buf;
    const fromEdge = Boolean(mp3Chunk && mp3Chunk.length >= 128);
    if (!fromEdge) {
      if (res.err) lastEdgeErr = res.err;
      try {
        const gtChunk = await fetchGoogleTranslateMp3Buffer(clause, gttsLang);
        if (gtChunk.length >= 128) {
          mp3Chunk = gtChunk;
        }
      } catch (gtErr) {
        lastEdgeErr = gtErr;
      }
    }
    if (!mp3Chunk || mp3Chunk.length < 128) continue;
    try {
      const wavChunk =
        params.steadyStyle && (fromEdge || targetProfile.gender !== "male")
          ? trimWavLeadingTrailingSilence(await convertAudioBufferTo48kWav(mp3Chunk, ".mp3"))
          : trimWavLeadingTrailingSilence(
              await applyAcousticVoiceMatchingFilters({
                inputBuffer: mp3Chunk,
                extHint: ".mp3",
                targetProfile,
                targetPitchHz: params.steadyStyle ? undefined : params.targetPitchHz,
                ageGroup: params.steadyStyle ? undefined : params.ageGroup,
                ageYears: params.steadyStyle ? undefined : params.ageYears,
                emotion: params.steadyStyle ? "natural" : params.emotion,
                skipNormalize: true,
              })
            );
      fallbackClauseWavs.push(wavChunk);
    } catch (filterErr) {
      lastEdgeErr = filterErr;
    }
  }

  if (fallbackClauseWavs.length === edgeClauses.length && fallbackClauseWavs.length > 0) {
    const stitchedFallback =
      fallbackClauseWavs.length === 1
        ? fallbackClauseWavs[0]
        : concatenateWavBuffersWithPause(fallbackClauseWavs, 90);
    const edgeWav = normalizeWavVoiceClarity(stitchedFallback);
    if (hasAudibleWavSignal(edgeWav)) {
      return edgeWav;
    }
    lastEdgeErr = new Error("Edge Neural TTS produced silent output.");
  }

  let gttsErr: unknown;
  try {
    const gttsWav = await synthesizeWithGoogleTranslateTtsFallback({
      text: plainText,
      lang: gttsLang,
      targetProfile,
      targetPitchHz: params.steadyStyle ? undefined : params.targetPitchHz,
      ageGroup: params.steadyStyle ? undefined : params.ageGroup,
      ageYears: params.steadyStyle ? undefined : params.ageYears,
      emotion: params.steadyStyle ? "natural" : params.emotion,
    });
    if (hasAudibleWavSignal(gttsWav)) {
      return gttsWav;
    }
    gttsErr = new Error("Google Translate TTS produced silent output.");
  } catch (err) {
    gttsErr = err;
  }

  if (getGeminiApiKey() && Date.now() >= geminiTtsCooldownUntil) {
    try {
      const geminiWav = await synthesizeWithGeminiTtsFallback({
        text: rawTextWithTags,
        gender: params.gender,
        ageGroup: params.ageGroup,
        ageYears: params.ageYears,
        emotion: params.emotion,
        breathLevel: params.breathLevel,
        preset: params.preset,
        style: params.style,
        persona: params.persona,
        targetProfile,
        targetPitchHz: params.targetPitchHz,
      });
      if (hasAudibleWavSignal(geminiWav)) {
        return geminiWav;
      }
    } catch (geminiErr) {
      throw lastEdgeErr || gttsErr || geminiErr;
    }
  }

  throw lastEdgeErr || gttsErr || new Error("All Khmer TTS engines failed.");
}

function getDramaGenrePrompt(genre: string): string {
  switch (genre) {
    case "palace":
      return "Chinese historical palace/royal drama (រឿងភាគបុរាណចិន/រាជវាំង). Use authentic, natural Khmer court drama diction & consistent rank honorifics (e.g., ព្រះអង្គ/ទូលបង្គំ, ម្ចាស់ក្សត្រី/ខ្ញុំម្ចាស់, ព្រះមហេសី, ព្រះនាង, មេទ័ព, លោកម្ចាស់, អ្នកនាង, ឯង) — never stiff modern office words or literal word-for-word translation.";
    case "wuxia":
      return "Chinese martial arts wuxia/xianxia drama (រឿងគុននិយម/ទេពអប្សរ). Use poetic yet punchy Khmer martial drama phrasing & consistent sect honorifics (e.g., លោកគ្រូ/សិស្សប្អូន, សិស្សច្បង, ម្ចាស់បក្ស, ពិភពគុន, ក្បាច់គុន, នាង, លោក) matching the emotional stakes.";
    case "modern":
      return "Modern Chinese urban/romance/family drama (រឿងភាគសម័យទំនើប). Use natural, relatable contemporary Cambodian spoken Khmer & consistent relationship pronouns (e.g., បង/អូន, លោកប្រធាន/ខ្ញុំ, អ្នកនាង/លោក, ឯង/គាត់, ម៉ាក់/ប៉ា, ហេតុអ្វី/ម៉េចក៏អ៊ីចឹង) — never robotic literal phrasing.";
    default:
      return "Expressive Cambodian Khmer drama dubbing style matching storyline context, speaker relationship, emotion, and lip-sync length.";
  }
}

async function createApp() {
  sweepStaleTempDirs();
  const app = express();
  app.disable("x-powered-by");
  app.use((_req, res, next) => {
    res.setHeader("X-Content-Type-Options", "nosniff");
    next();
  });
  app.use(express.json({ limit: "35mb" }));

  const cacheDir = path.resolve(__dirname, "public", "assets", "cache");
  fs.mkdirSync(cacheDir, { recursive: true });
  const downloadsRootDir = path.resolve(__dirname, "downloads");
  fs.mkdirSync(downloadsRootDir, { recursive: true });
  const DEFAULT_DOWNLOAD_FOLDER = "ApsaraDub-Exports";
  fs.mkdirSync(path.join(downloadsRootDir, DEFAULT_DOWNLOAD_FOLDER), { recursive: true });

  const getSingleQueryString = (raw: unknown): string => {
    if (Array.isArray(raw)) {
      return typeof raw[0] === "string" ? raw[0] : "";
    }
    return typeof raw === "string" ? raw : "";
  };

  const sanitizeFolderSegment = (raw: unknown): string => {
    const normalized = getSingleQueryString(raw);
    const cleaned = normalized
      .replace(/[<>:"/\\|?*\x00-\x1F]/g, "-")
      .replace(/\.{2,}/g, "")
      .replace(/^\.+|\.+$/g, "")
      .trim()
      .slice(0, 80);
    return cleaned || DEFAULT_DOWNLOAD_FOLDER;
  };

  const sanitizeDownloadFilename = (raw: unknown): string => {
    const normalized = getSingleQueryString(raw);
    const base = path.basename((normalized || "download.bin").replace(/\0/g, ""));
    const cleaned = base
      .replace(/[<>:"/\\|?*\x00-\x1F]/g, "_")
      .replace(/^\.+/, "")
      .trim()
      .slice(0, 140);
    return cleaned || `apsaradub-${Date.now()}.bin`;
  };

  const resolveSafeFolderPath = (folderName: string): string => {
    const safe = sanitizeFolderSegment(folderName);
    const resolved = path.resolve(downloadsRootDir, safe);
    if (!resolved.startsWith(downloadsRootDir + path.sep)) {
      throw new Error("Invalid folder path.");
    }
    return resolved;
  };

  // Clean temporary dub synthesis buffers and any stale FFmpeg temp folders after video download
  app.post("/api/system/cleanup-temp", (_req, res) => {
    const clearedCacheEntries = dubSynthCache.size;
    dubSynthCache.clear();
    const removedTempDirs = sweepStaleTempDirs();
    res.json({
      cleared: true,
      clearedCacheEntries,
      removedTempDirs,
    });
  });

  // List download folders and files inside the active folder
  app.get("/api/downloads/folders", (req, res) => {
    try {
      fs.mkdirSync(downloadsRootDir, { recursive: true });
      fs.mkdirSync(path.join(downloadsRootDir, DEFAULT_DOWNLOAD_FOLDER), { recursive: true });
      const rawFolder = getSingleQueryString(req.query.folder);
      const requested = rawFolder.trim()
        ? sanitizeFolderSegment(rawFolder)
        : DEFAULT_DOWNLOAD_FOLDER;

      const folderEntries = fs.readdirSync(downloadsRootDir, { withFileTypes: true })
        .filter((d) => d.isDirectory())
        .map((d) => {
          const dirPath = path.join(downloadsRootDir, d.name);
          const stat = fs.statSync(dirPath);
          let fileCount = 0;
          let totalBytes = 0;
          try {
            for (const f of fs.readdirSync(dirPath, { withFileTypes: true })) {
              if (!f.isFile()) continue;
              fileCount++;
              totalBytes += fs.statSync(path.join(dirPath, f.name)).size;
            }
          } catch {
            // ignore unreadable entries
          }
          return {
            name: d.name,
            fileCount,
            totalBytes,
            updatedAt: stat.mtime.toISOString(),
          };
        })
        .sort((a, b) => a.name.localeCompare(b.name));

      const activeFolder = folderEntries.some((f) => f.name === requested)
        ? requested
        : folderEntries[0]?.name || DEFAULT_DOWNLOAD_FOLDER;
      const activeDir = resolveSafeFolderPath(activeFolder);
      fs.mkdirSync(activeDir, { recursive: true });

      const files = fs.readdirSync(activeDir, { withFileTypes: true })
        .filter((f) => f.isFile())
        .map((f) => {
          const stat = fs.statSync(path.join(activeDir, f.name));
          return {
            name: f.name,
            sizeBytes: stat.size,
            updatedAt: stat.mtime.toISOString(),
            downloadUrl: `/api/downloads/file?folder=${encodeURIComponent(
              activeFolder
            )}&filename=${encodeURIComponent(f.name)}`,
          };
        })
        .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));

      res.json({
        rootPath: "workspace-downloads",
        activeFolder,
        folders: folderEntries,
        files,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Failed listing download folders.",
      });
    }
  });

  // Create or ensure a download folder
  app.post("/api/downloads/folders", (req, res) => {
    try {
      const safeName = sanitizeFolderSegment(req.body?.name);
      const targetDir = resolveSafeFolderPath(safeName);
      fs.mkdirSync(targetDir, { recursive: true });
      res.json({
        ok: true,
        name: safeName,
        path: `workspace-downloads/${safeName}`,
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : "Failed creating folder.",
      });
    }
  });

  // Delete an empty or custom download folder (cannot delete default folder)
  app.delete("/api/downloads/folders/:name", (req, res) => {
    try {
      const safeName = sanitizeFolderSegment(req.params.name);
      if (safeName === DEFAULT_DOWNLOAD_FOLDER) {
        return res.status(400).json({ error: "មិនអាចលុប Folder លំនាំដើមបានទេ។" });
      }
      const targetDir = resolveSafeFolderPath(safeName);
      if (fs.existsSync(targetDir)) {
        fs.rmSync(targetDir, { recursive: true, force: true });
      }
      res.json({ ok: true, deleted: safeName });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : "Failed deleting folder.",
      });
    }
  });

  // Save a downloaded file directly into a chosen server/workspace folder
  app.post(
    "/api/downloads/save",
    express.raw({ type: "application/octet-stream", limit: "400mb" }),
    async (req, res) => {
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length === 0) {
          return res.status(400).json({ error: "Empty file payload." });
        }
        const safeFolder = sanitizeFolderSegment(req.query.folder);
        const safeFilename = sanitizeDownloadFilename(req.query.filename);
        const targetDir = resolveSafeFolderPath(safeFolder);
        fs.mkdirSync(targetDir, { recursive: true });
        const targetFile = path.resolve(targetDir, safeFilename);
        if (!targetFile.startsWith(targetDir + path.sep)) {
          return res.status(400).json({ error: "Invalid file path." });
        }
        await fs.promises.writeFile(targetFile, rawBuf);
        req.body = undefined;
        res.json({
          ok: true,
          folder: safeFolder,
          filename: safeFilename,
          sizeBytes: rawBuf.length,
          savedPath: `workspace-downloads/${safeFolder}/${safeFilename}`,
          downloadUrl: `/api/downloads/file?folder=${encodeURIComponent(
            safeFolder
          )}&filename=${encodeURIComponent(safeFilename)}`,
        });
      } catch (err) {
        res.status(500).json({
          error: err instanceof Error ? err.message : "Failed saving file to folder.",
        });
      }
    }
  );

  // Download a file from a workspace folder
  app.get("/api/downloads/file", (req, res) => {
    try {
      const safeFolder = sanitizeFolderSegment(req.query.folder);
      const safeFilename = sanitizeDownloadFilename(req.query.filename);
      const targetDir = resolveSafeFolderPath(safeFolder);
      const targetFile = path.resolve(targetDir, safeFilename);
      if (!targetFile.startsWith(targetDir + path.sep) || !fs.existsSync(targetFile)) {
        return res.status(404).json({ error: "File not found in folder." });
      }
      res.download(targetFile, safeFilename);
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : "Failed reading file.",
      });
    }
  });

  // Delete a file from a workspace folder
  app.delete("/api/downloads/file", (req, res) => {
    try {
      const safeFolder = sanitizeFolderSegment(req.query.folder);
      const safeFilename = sanitizeDownloadFilename(req.query.filename);
      const targetDir = resolveSafeFolderPath(safeFolder);
      const targetFile = path.resolve(targetDir, safeFilename);
      if (targetFile.startsWith(targetDir + path.sep) && fs.existsSync(targetFile)) {
        fs.unlinkSync(targetFile);
      }
      res.json({ ok: true, deleted: safeFilename });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : "Failed deleting file.",
      });
    }
  });

  // Serve & proxy Khmer-Text-to-Speech / ApsaraVox GitHub audio assets with local disk cache
  app.get("/assets/aistudio/:filename", async (req, res) => {
    try {
      const localPath = await ensureApsaraAssetCached(
        cacheDir,
        "aistudio",
        req.params.filename
      );
      res.sendFile(localPath);
    } catch (err) {
      res.status(404).json({
        error: err instanceof Error ? err.message : "Asset not found",
      });
    }
  });

  app.get("/assets/samples/:filename", async (req, res) => {
    try {
      const localPath = await ensureApsaraAssetCached(
        cacheDir,
        "samples",
        req.params.filename
      );
      res.sendFile(localPath);
    } catch (err) {
      res.status(404).json({
        error: err instanceof Error ? err.message : "Sample not found",
      });
    }
  });

  const buildApsaraDiscoveryPayload = (req: express.Request) => {
    const rawProto = getSingleQueryString(req.headers["x-forwarded-proto"])
      .split(",")[0]
      ?.trim()
      .toLowerCase();
    const proto = rawProto === "https" || rawProto === "http" ? rawProto : (req.protocol === "https" ? "https" : "http");
    const rawForwardedHost = getSingleQueryString(req.headers["x-forwarded-host"]).split(",")[0]?.trim();
    const rawHostHeader = rawForwardedHost || req.get("host") || "";
    const host = /^[a-z0-9.-]+(?::\d{1,5})?$/i.test(rawHostHeader)
      ? rawHostHeader
      : `localhost:${PORT}`;
    const origin = `${proto}://${host}`;
    const geminiReady = Boolean(getGeminiApiKey());
    return {
      service: "ApsaraVox 23 Studio Engine",
      protocolVersion: "1.1.0",
      repository: APSARA_REPO_URL,
      repoSlug: APSARA_REPO_SLUG,
      rawBaseUrl: APSARA_GITHUB_RAW_BASE,
      baseUrl: origin,
      localDefaultUrl: APSARAVOX_LOCAL_URL,
      endpoints: {
        discover: `${origin}/.well-known/apsaravox.json`,
        manifest: `${origin}/api/apsara/manifest`,
        ttsPreview: `${origin}/api/tts/listen`,
        dubSynthesize: `${origin}/api/dub/synthesize`,
        dubBatchStream: `${origin}/api/dub/synthesize-batch-stream`,
        voxcpm2Status: `${origin}/api/voxcpm2/status`,
        voxcpm2Sync: `${origin}/api/voxcpm2/sync`,
        voxcpm2File: `${origin}/api/voxcpm2/file`,
        voxcpm2ModelStatus: `${origin}/api/voxcpm2/model/status`,
        voxcpm2ModelDownload: `${origin}/api/voxcpm2/model/download`,
        voxcpm2ModelCancel: `${origin}/api/voxcpm2/model/cancel`,
      },
      engines: {
        tts: [
          {
            id: "auto",
            name: "ApsaraVox 23 × VoxCPM2-khmer (Standalone Only)",
            repository: VOXCPM2_KHMER_REPO_URL,
            repoSlug: VOXCPM2_KHMER_REPO_SLUG,
            model: VOXCPM2_KHMER_HF_REPO_ID,
            available: true,
            local: true,
          },
          {
            id: "voxcpm2",
            name: "VoxCPM2-khmer · ravuthz/VoxCPM2-khmer (Standalone)",
            repository: VOXCPM2_KHMER_REPO_URL,
            repoSlug: VOXCPM2_KHMER_REPO_SLUG,
            model: VOXCPM2_KHMER_HF_REPO_ID,
            standalone: true,
            available:
              voxCpm2SyncState.localPythonReady ||
              voxCpm2SyncState.localBridgeReady ||
              Date.now() >= voxCpmZeroGpuCooldownUntil,
            local: voxCpm2SyncState.localPythonReady || voxCpm2SyncState.localBridgeReady,
          },
          {
            id: "edge",
            name: "ApsaraVox Neural Khmer",
            available: true,
            local: false,
          },
          {
            id: "gemini-tts",
            name: "Gemini TTS (gemini-3.8-flash-tts / flash-lite-tts · ភ្ជាប់ Gemini Live)",
            available: geminiReady,
            local: false,
          },
        ],
      },
    };
  };

  app.get("/.well-known/apsaravox.json", (req, res) => {
    res.json(buildApsaraDiscoveryPayload(req));
  });

  app.get("/api/discover", (req, res) => {
    res.json(buildApsaraDiscoveryPayload(req));
  });

  // Quick Khmer & Multilingual TTS preview endpoint (compatible with teyvote-cloud/Khmer-Text-to-Speech & ApsaraVox)
  app.post("/api/tts/listen", async (req, res) => {
    const {
      text,
      gender = "female",
      preset = "storyteller",
      style = "",
      voiceName = "Sota",
      breathLevel = "natural",
      emotion = "natural",
      ageGroup,
      ageYears,
      persona = "",
      targetPitchHz,
      lang,
      preserveOriginalLanguage = false,
      engine = "edge",
      neuralGenderMode = "mixed",
      neuralSteadyStyle = true,
      listenModelProfile = "smart_auto",
      geminiTtsModel = "auto",
    } = req.body ?? {};
    const rawListenText = String(text || "").trim();
    const cleanText = sanitizeTextForSpeech(rawListenText);
    if (!cleanText) {
      return res.status(400).json({ error: "Text is required for audio synthesis." });
    }
    try {
      const neuralListenOverride = resolveServerNeuralVoiceOverride({
        engine: String(engine),
        neuralGenderMode,
        neuralSteadyStyle,
        voiceName: String(voiceName),
        gender: String(gender),
        targetPitchHz: typeof targetPitchHz === "number" ? targetPitchHz : undefined,
        emotion: String(emotion || "natural"),
        breathLevel: String(breathLevel || "natural"),
        preset: String(preset),
        ageGroup: ageGroup ? String(ageGroup) : undefined,
        ageYears: typeof ageYears === "number" ? ageYears : undefined,
      });
      let wavBuf: Buffer | null = null;
      if (
        String(engine) === "gemini-tts" &&
        getGeminiApiKey() &&
        Date.now() >= geminiTtsCooldownUntil
      ) {
        try {
          const targetProfile =
            lookupBuiltinApsara23Profile(String(voiceName)) ||
            (await resolveTargetVoiceAcousticProfile({
              voiceName: String(voiceName),
              gender: String(gender),
            }));
          const ttsRes = await synthesizeWithGeminiTtsDetailed({
            text: rawListenText,
            gender: String(gender),
            voiceName: String(voiceName),
            preset: String(preset),
            style: String(style),
            breathLevel: String(breathLevel || "natural"),
            emotion: String(emotion || "natural"),
            ageGroup: ageGroup ? String(ageGroup) : undefined,
            ageYears: typeof ageYears === "number" ? ageYears : undefined,
            persona: String(persona || ""),
            targetProfile,
            targetPitchHz: typeof targetPitchHz === "number" ? targetPitchHz : undefined,
            geminiTtsModel: geminiTtsModel ? String(geminiTtsModel) : undefined,
            listenModelProfile: listenModelProfile ? String(listenModelProfile) : undefined,
            strictGemini: false,
          } as Parameters<typeof synthesizeWithGeminiTtsDetailed>[0]);
          wavBuf = ttsRes.wavBuffer;
        } catch (ttsErr) {
          if (!shouldFallbackFromGeminiTtsError(ttsErr)) {
            throw ttsErr;
          }
          if (
            isAuthKeyError(ttsErr) ||
            isProjectTierUnavailableError(ttsErr) ||
            isDailyQuotaError(ttsErr)
          ) {
            geminiTtsCooldownUntil = Date.now() + 15 * 60 * 1000;
          }
        }
      }
      if (!wavBuf) {
        let listenTargetProfile =
          lookupBuiltinApsara23Profile(neuralListenOverride.voiceName) ||
          (await resolveTargetVoiceAcousticProfile({
            voiceName: neuralListenOverride.voiceName,
            gender: neuralListenOverride.gender,
          }));
        if (
          neuralListenOverride.forcedGender &&
          listenTargetProfile.gender !== neuralListenOverride.forcedGender
        ) {
          listenTargetProfile =
            neuralListenOverride.forcedGender === "male"
              ? APSARA_23_ACOUSTIC_PROFILES.Arun
              : APSARA_23_ACOUSTIC_PROFILES.Maly;
        }
        wavBuf = await synthesizeWithEdgeKhmerTts({
          text: rawListenText,
          gender: neuralListenOverride.gender,
          voiceName: neuralListenOverride.voiceName,
          preset: neuralListenOverride.preset,
          style: String(style),
          breathLevel: neuralListenOverride.breathLevel,
          emotion: neuralListenOverride.emotion,
          ageGroup: neuralListenOverride.ageGroup,
          ageYears: neuralListenOverride.ageYears,
          persona: String(persona || ""),
          targetPitchHz: neuralListenOverride.targetPitchHz,
          targetProfile: listenTargetProfile,
          lang: lang ? String(lang) : undefined,
          preserveOriginalLanguage: Boolean(preserveOriginalLanguage),
          steadyStyle: neuralListenOverride.steadyStyle,
        });
      }
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("Cache-Control", "no-store");
      res.send(wavBuf);
    } catch (err) {
      const formatted = parseFriendlyApiError(err);
      res.status(formatted.statusCode).json({ error: formatted.message });
    }
  });

  // Sync live manifest & all 23 voice samples from https://github.com/sasasyha-hash/KiriVox-Khmer-TTS-Video-Studio.git
  app.get("/api/apsara/manifest", async (req, res) => {
    try {
      const forceParam = getSingleQueryString(req.query.force);
      const syncParam = getSingleQueryString(req.query.sync);
      const forceSync =
        forceParam === "1" ||
        forceParam === "true" ||
        syncParam === "1";
      const result = await syncApsaraKiriVoxRepo(cacheDir, forceSync);
      res.json(result);
    } catch (err) {
      res.status(502).json({
        synced: false,
        repo: APSARA_REPO_URL,
        repoSlug: APSARA_REPO_SLUG,
        error: err instanceof Error ? err.message : "GitHub sync failed",
      });
    }
  });

  app.post("/api/apsara/sync", async (_req, res) => {
    try {
      const result = await syncApsaraKiriVoxRepo(cacheDir, true);
      res.json(result);
    } catch (err) {
      res.status(502).json({
        synced: false,
        repo: APSARA_REPO_URL,
        repoSlug: APSARA_REPO_SLUG,
        error: err instanceof Error ? err.message : "GitHub sync failed",
      });
    }
  });

  // Standalone VoxCPM2 + voxcpm2-khmer-tts endpoints (auto-pulls https://github.com/chomroeun123/voxcpm2-khmer-tts-.git)
  app.get("/api/voxcpm2/status", async (req, res) => {
    try {
      const localUrlRaw = (
        getSingleQueryString(req.query.localServerUrl).trim() ||
        getSingleQueryString(req.query.localUrl).trim()
      );
      const localUrlParam = localUrlRaw || APSARAVOX_LOCAL_URL;
      const status = await syncVoxCpm2KhmerRepo(false, localUrlParam);
      res.json(status);
    } catch (err) {
      res.status(500).json({
        connected: false,
        standalone: true,
        repoUrl: VOXCPM2_KHMER_REPO_URL,
        repoSlug: VOXCPM2_KHMER_REPO_SLUG,
        localBridgeUrl: APSARAVOX_LOCAL_URL,
        error: err instanceof Error ? err.message : "Failed checking voxcpm2-khmer-tts status",
      });
    }
  });

  app.post("/api/voxcpm2/sync", async (req, res) => {
    try {
      const localUrlBody =
        typeof req.body?.localServerUrl === "string"
          ? req.body.localServerUrl
          : undefined;
      const status = await syncVoxCpm2KhmerRepo(true, localUrlBody);
      res.json(status);
    } catch (err) {
      res.status(502).json({
        connected: false,
        standalone: true,
        repoUrl: VOXCPM2_KHMER_REPO_URL,
        repoSlug: VOXCPM2_KHMER_REPO_SLUG,
        error:
          err instanceof Error
            ? err.message
            : "មិនអាចទាញយកកូដពី chomroeun123/voxcpm2-khmer-tts-.git បានទេ",
      });
    }
  });

  app.get("/api/voxcpm2/file", async (req, res) => {
    try {
      const relPath = sanitizeVoxCpm2RepoFilePath(getSingleQueryString(req.query.path));
      if (!relPath) {
        return res.status(400).json({ error: "Invalid voxcpm2-khmer-tts file path." });
      }
      await syncVoxCpm2KhmerRepo(false);
      const absPath = resolveContainedFilePath(VOXCPM2_VENDOR_DIR, relPath);
      if (!absPath || !fs.existsSync(absPath)) {
        return res.status(404).json({ error: `File not found in synced repo: ${relPath}` });
      }
      const content = fs.readFileSync(absPath, "utf-8");
      res.json({
        path: relPath,
        repoUrl: VOXCPM2_KHMER_REPO_URL,
        repoSlug: VOXCPM2_KHMER_REPO_SLUG,
        commitSha: voxCpm2SyncState.commitSha,
        content,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Failed reading synced file.",
      });
    }
  });

  app.get("/api/voxcpm2/model/status", (_req, res) => {
    try {
      res.json(inspectLocalVoxCpm2KhmerModel());
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Failed checking VoxCPM2-khmer model status",
      });
    }
  });

  app.post("/api/voxcpm2/model/download", (_req, res) => {
    try {
      const status = startVoxCpm2KhmerModelDownload();
      res.status(status.ready ? 200 : 202).json(status);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Failed starting VoxCPM2-khmer download",
      });
    }
  });

  app.post("/api/voxcpm2/model/cancel", (_req, res) => {
    try {
      const status = cancelVoxCpm2KhmerModelDownload();
      res.json(status);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Failed cancelling VoxCPM2-khmer download",
      });
    }
  });

  // Incremental O(N) JSON object extractor for streaming Gemini Type.ARRAY responses
  class JsonArrayStreamExtractor {
    private buffer = "";
    private scanIdx = 0;
    private inString = false;
    private escaped = false;
    private depth = 0;
    private objStart = -1;

    push(chunkText: string): Record<string, unknown>[] {
      if (!chunkText) return [];
      this.buffer += chunkText;
      const out: Record<string, unknown>[] = [];
      const len = this.buffer.length;
      while (this.scanIdx < len) {
        const ch = this.buffer[this.scanIdx];
        if (this.inString) {
          if (this.escaped) {
            this.escaped = false;
          } else if (ch === "\\") {
            this.escaped = true;
          } else if (ch === '"') {
            this.inString = false;
          }
        } else if (ch === '"') {
          this.inString = true;
        } else if (ch === "{") {
          if (this.depth === 0) this.objStart = this.scanIdx;
          this.depth++;
        } else if (ch === "}") {
          if (this.depth > 0) {
            this.depth--;
            if (this.depth === 0 && this.objStart >= 0) {
              const rawObj = this.buffer.slice(this.objStart, this.scanIdx + 1);
              this.objStart = -1;
              try {
                const parsed = JSON.parse(rawObj);
                if (parsed && typeof parsed === "object") {
                  out.push(parsed as Record<string, unknown>);
                }
              } catch {
                // ignore malformed partial object; final pass can recover if needed
              }
            }
          }
        }
        this.scanIdx++;
      }
      return out;
    }

    get fullText(): string {
      return this.buffer;
    }
  }

  const validAgeGroups = new Set(["child", "teen", "adult", "senior"]);

  const extractWavBufferForSilenceCheck = (
    audioBase64: unknown,
    mimeType: unknown
  ): Buffer | null => {
    const m = String(mimeType || "").toLowerCase();
    if (!m.includes("wav") || typeof audioBase64 !== "string" || !audioBase64) {
      return null;
    }
    try {
      const clean = audioBase64.includes(",")
        ? audioBase64.split(",").pop() || ""
        : audioBase64;
      if (!clean) return null;
      return Buffer.from(clean, "base64");
    } catch {
      return null;
    }
  };

  const normalizeExtractedCue = (
    item: Record<string, unknown>,
    idx: number,
    clipDur: number,
    offsetSec: number,
    allowTranslation = true,
    wavBuf: Buffer | null = null
  ) => {
    const rawOriginal = String(
      item.zh ??
        item.chineseText ??
        item.text ??
        item.originalText ??
        item.transcript ??
        ""
    ).trim();
    const chineseText = sanitizeTranscriptText(rawOriginal);
    // If original text was non-empty but stripped completely as a non-speech/outro hallucination, drop the cue
    if (rawOriginal && !chineseText) return null;

    const rawKhmer = allowTranslation
      ? String(item.km ?? item.khmerText ?? "").trim()
      : "";
    const khmerText = allowTranslation ? sanitizeTranscriptText(rawKhmer) : "";
    if (!chineseText && !khmerText) return null;

    const rawStart = Number(item.s ?? item.startSec);
    const rawEnd = Number(item.e ?? item.endSec);
    const start = Math.max(
      0,
      Math.min(clipDur - 0.4, Number.isFinite(rawStart) ? rawStart : idx * 2.5)
    );
    const end = Math.max(
      start + 0.45,
      Math.min(clipDur, Number.isFinite(rawEnd) ? rawEnd : start + 2.5)
    );

    if (wavBuf && isWavWindowSilent(measureWavPcmWindowRms(wavBuf, start, end))) {
      return null;
    }

    const rawGender = String(item.g ?? item.speakerGender ?? "").trim().toLowerCase();
    const speakerGender =
      rawGender === "m" || rawGender === "male" ? "male" : "female";

    const rawAge = String(item.a ?? item.speakerAgeGroup ?? "").trim().toLowerCase();
    const speakerAgeGroup = (
      validAgeGroups.has(rawAge) ? rawAge : "adult"
    ) as "child" | "teen" | "adult" | "senior";

    const rawEmotion = String(item.m ?? item.emotion ?? "natural").trim();
    const emotion = EMOTION_DIRECTIONS[rawEmotion] ? rawEmotion : "natural";
    const speakerName = String(item.n ?? item.speakerName ?? "តួអង្គ ១").trim();

    return {
      startSec: Number((start + offsetSec).toFixed(2)),
      endSec: Number((end + offsetSec).toFixed(2)),
      speakerName: speakerName || "តួអង្គ ១",
      speakerGender,
      speakerAgeGroup,
      emotion,
      chineseText,
      khmerText,
    };
  };

  type NormalizedServerCue = NonNullable<ReturnType<typeof normalizeExtractedCue>>;

  const joinServerDialogueText = (prevText: string, nextText: string): string => {
    const a = String(prevText || "").trim();
    const b = String(nextText || "").trim();
    if (!a) return b;
    if (!b) return a;
    if (/[\u3002\uff0c\uff01\uff1f\u3001；：]$/.test(a) && /^[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]/.test(b)) {
      return `${a}${b}`;
    }
    if (/[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]$/.test(a) && /^[\u3002\uff0c\uff01\uff1f\u3001；：,.!?]/.test(b)) {
      return `${a}${b}`;
    }
    return `${a} ${b}`;
  };

  const canMergeServerCues = (
    prev: NormalizedServerCue,
    cur: NormalizedServerCue,
    maxGapSec = 3.5,
    maxDurSec = 90
  ): boolean => {
    const sameName =
      prev.speakerName.trim().toLowerCase() === cur.speakerName.trim().toLowerCase();
    const sameGender = prev.speakerGender === cur.speakerGender;
    const gapSec = cur.startSec - prev.endSec;
    const combinedEnd = Math.max(prev.endSec, cur.endSec);
    return (
      sameName &&
      sameGender &&
      gapSec <= maxGapSec &&
      combinedEnd - prev.startSec <= maxDurSec
    );
  };

  const mergeServerCuePair = (
    prev: NormalizedServerCue,
    cur: NormalizedServerCue
  ): NormalizedServerCue => ({
    ...prev,
    endSec: Number(Math.max(prev.endSec, cur.endSec).toFixed(2)),
    chineseText: joinServerDialogueText(prev.chineseText, cur.chineseText),
    khmerText: joinServerDialogueText(prev.khmerText, cur.khmerText),
  });

  const mergeConsecutiveServerCues = (
    cues: NormalizedServerCue[],
    maxGapSec = 3.5,
    maxDurSec = 90
  ): NormalizedServerCue[] => {
    if (cues.length <= 1) return cues;
    const sorted = [...cues].sort(
      (a, b) => a.startSec - b.startSec || a.endSec - b.endSec
    );
    const merged: NormalizedServerCue[] = [];
    for (const cur of sorted) {
      const prev = merged[merged.length - 1];
      if (prev && canMergeServerCues(prev, cur, maxGapSec, maxDurSec)) {
        merged[merged.length - 1] = mergeServerCuePair(prev, cur);
      } else {
        merged.push({ ...cur });
      }
    }
    return merged;
  };

  const compactSinglePassSchema = {
    type: Type.ARRAY,
    items: {
      type: Type.OBJECT,
      properties: {
        s: { type: Type.NUMBER, description: "startSec" },
        e: { type: Type.NUMBER, description: "endSec" },
        n: { type: Type.STRING, description: "Khmer speaker name" },
        g: { type: Type.STRING, description: "f or m" },
        a: { type: Type.STRING, description: "child|teen|adult|senior" },
        m: { type: Type.STRING, description: "emotion key" },
        zh: { type: Type.STRING, description: "original speech text" },
        km: { type: Type.STRING, description: "concise natural Khmer translation" },
      },
      required: ["s", "e", "n", "g", "a", "m", "zh", "km"],
    },
  };

  const transcribeOnlySchema = {
    type: Type.ARRAY,
    items: {
      type: Type.OBJECT,
      properties: {
        s: { type: Type.NUMBER, description: "startSec" },
        e: { type: Type.NUMBER, description: "endSec" },
        n: { type: Type.STRING, description: "Khmer speaker name" },
        g: { type: Type.STRING, description: "f or m" },
        a: { type: Type.STRING, description: "child|teen|adult|senior" },
        m: { type: Type.STRING, description: "emotion key" },
        zh: { type: Type.STRING, description: "verbatim original speech text" },
      },
      required: ["s", "e", "n", "g", "a", "m", "zh"],
    },
  };

  const resolveFileModelsForProfile = (
    modelProfileRaw: unknown,
    speedModeRaw: unknown
  ) => {
    const route = resolveStudioFileModelRoute({
      modelProfileRaw,
      speedModeRaw,
      tracker: geminiQuotaTracker,
    });
    const thinkingLevel =
      route.preferredThinkingLevel === "MEDIUM"
        ? ThinkingLevel.MEDIUM
        : route.preferredThinkingLevel === "LOW"
        ? ThinkingLevel.LOW
        : ThinkingLevel.MINIMAL;

    return {
      profile: route.profile,
      primaryModel: route.primaryModel,
      backupModel: route.backupModel,
      useTranscribePrepass: route.useTranscribePrepass,
      thinkingLevel,
      allGeminiModelsCoolingDown: route.allGeminiModelsCoolingDown,
    };
  };

  const buildTranscribePayload = async (body: Record<string, unknown>) => {
    const {
      audioBase64,
      mimeType = "audio/wav",
      durationSec = 45,
      offsetSec = 0,
      dramaGenre = "palace",
      existingSpeakers = [],
      mediaTitle = "",
      storyNotes = "",
      speedMode = "lightning",
      modelProfile = "smart_auto",
      allowTranslation = true,
    } = body ?? {};

    const allowKhmerTranslation = allowTranslation !== false;
    const clipDur = Math.max(0.5, Number(durationSec) || 45);
    const numOffset = Number(offsetSec) || 0;
    const genreGuide = getDramaGenrePrompt(String(dramaGenre || "palace"));
    const speakerHint =
      Array.isArray(existingSpeakers) && existingSpeakers.length > 0
        ? `Reuse Khmer names when same voice returns: ${existingSpeakers.join(", ")}.`
        : "Use consistent Khmer names (e.g. ព្រះនាង, មេទ័ព, តួស្រី ១, តួប្រុស ១, លោកតា, លោកយាយ, ក្មេងប្រុស, ក្មេងស្រី).";
    const storyHintParts: string[] = [];
    if (typeof mediaTitle === "string" && mediaTitle.trim()) {
      storyHintParts.push(`Episode/Title: ${mediaTitle.trim().slice(0, 140)}`);
    }
    if (typeof storyNotes === "string" && storyNotes.trim()) {
      storyHintParts.push(`Plot/Character Notes: ${storyNotes.trim().slice(0, 500)}`);
    }
    const storyHintBlock =
      storyHintParts.length > 0
        ? `\nStory Context:\n${storyHintParts.join("\n")}`
        : "";

    const route = resolveFileModelsForProfile(modelProfile, speedMode);
    let verbatimHint = "";
    if (route.useTranscribePrepass) {
      try {
        const sttResp = await getAi().models.generateContent({
          model: GEMINI_TRANSCRIBE_MODEL,
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: String(mimeType || "audio/wav"),
                  data: String(audioBase64),
                },
              },
              {
                text: "Transcribe ONLY clearly audible human dialogue verbatim. NEVER transcribe on-screen titles/watermarks/credits, NEVER invent intro/outro lines (Thank you for watching / Subscribe / 谢谢观看 / 下集更精彩 / [Music]), and return empty text if silent or instrumental music only.",
              },
            ],
          },
          config: { httpOptions: { timeout: 30000 } },
        });
        const verbatim = sanitizeTranscriptText(sttResp.text || "");
        if (verbatim) {
          verbatimHint = `\nReference verbatim transcript from gemini-3.5-transcribe: "${verbatim.slice(0, 1500)}"`;
        }
      } catch (prepassErr) {
        if (isProjectTierUnavailableError(prepassErr)) {
          markAllGeminiModelsUnavailable();
        } else if (isDailyQuotaError(prepassErr)) {
          geminiQuotaTracker.markDailyQuotaExhausted(GEMINI_TRANSCRIBE_MODEL, prepassErr);
        }
        // Proceed with direct multimodal audio analysis if transcribe prepass is unavailable
      }
    }

    const audioContents = {
      parts: [
        {
          inlineData: {
            mimeType: String(mimeType || "audio/wav"),
            data: String(audioBase64),
          },
        },
        {
          text: allowKhmerTranslation
            ? `Clip ${clipDur.toFixed(2)}s. Keep each character's continuous speech as ONE single unbroken long phrase per turn (0..${clipDur.toFixed(2)}s) — NEVER break one speaker's consecutive sentences or brief pauses into separate short cues; ONLY start a new cue when the speaker changes or after a long (>3.5s) silent gap. Omit silent/music-only intro, middle, or outro sections. Return JSON array with keys s(startSec), e(endSec), n(Khmer speakerName), g("f"|"m"), a("child"|"teen"|"adult"|"senior"), m(emotion), zh(original speech), km(natural spoken Cambodian drama Khmer matching the storyline & speaker relationship—NEVER literal word-for-word translation). Return [] if silent/music only.${verbatimHint}`
            : `Clip ${clipDur.toFixed(2)}s. Keep each character's continuous speech as ONE single unbroken long phrase per turn (0..${clipDur.toFixed(2)}s) — NEVER break one speaker's consecutive sentences or brief pauses into separate short cues; ONLY start a new cue when the speaker changes or after a long (>3.5s) silent gap. Omit silent/music-only intro, middle, or outro sections. TRANSCRIBE ONLY — DO NOT TRANSLATE INTO KHMER. Return JSON array with keys s(startSec), e(endSec), n(Khmer speakerName), g("f"|"m"), a("child"|"teen"|"adult"|"senior"), m(emotion), zh(verbatim original spoken text). Return [] if silent/music only.${verbatimHint}`,
        },
      ],
    };

    const antiPhantomRule =
      'STRICT ANTI-HALLUCINATION RULE: Transcribe ONLY clearly audible human speech from this audio. NEVER invent or hallucinate intro/middle/outro phrases ("Thank you for watching", "Subscribe", "谢谢观看", "下集更精彩", "សូមអរគុណសម្រាប់ការទស្សនា"), NEVER output [Music]/(Silence) tags, and NEVER invent cues over silent or BGM-only gaps.';

    const systemInstruction = allowKhmerTranslation
      ? `Lightning-fast drama audio analyzer & literary Khmer dubbing translator.
${antiPhantomRule}
PHRASE CONTINUITY RULE: 1 character turn = 1 complete long unbroken phrase. Keep all consecutive sentences/clauses spoken by the same character in one single cue (join across brief pauses <=3.5s); only split when a DIFFERENT character starts speaking or after a major >3.5s pause.
${genreGuide}
${speakerHint}${storyHintBlock}
STORYTELLING RULE: Understand the whole dialogue flow in this clip first; translate Chinese idioms, sarcasm, and dropped pronouns into natural spoken Cambodian TV drama Khmer that fits the storyline and speaker hierarchy (NEVER stiff literal translation).
Keys: s=startSec, e=endSec, n=Khmer speakerName, g="f"|"m", a="child"|"teen"|"adult"|"senior", m=natural|happy_laugh|comedic_funny|stern_firm|sad_tearful|crying_sobbing|angry_intense|surprised_gasp|whisper_secret|empathetic_comfort, zh=original speech, km=pure spoken Khmer (no Chinese, no Thai).`
      : `Lightning-fast drama audio analyzer & verbatim speech transcriber (TRANSCRIBE ONLY).
${antiPhantomRule}
PHRASE CONTINUITY RULE: 1 character turn = 1 complete long unbroken phrase. Keep all consecutive sentences/clauses spoken by the same character in one single cue (join across brief pauses <=3.5s); only split when a DIFFERENT character starts speaking or after a major >3.5s pause.
${genreGuide}
${speakerHint}${storyHintBlock}
CRITICAL: Khmer translation is LOCKED/DISABLED. Do NOT translate into Khmer. Return only the verbatim original speech in "zh".
Keys: s=startSec, e=endSec, n=Khmer speakerName, g="f"|"m", a="child"|"teen"|"adult"|"senior", m=natural|happy_laugh|comedic_funny|stern_firm|sad_tearful|crying_sobbing|angry_intense|surprised_gasp|whisper_secret|empathetic_comfort, zh=verbatim original speech.`;

    return {
      clipDur,
      offsetSec: numOffset,
      audioContents,
      systemInstruction,
      responseSchema: allowKhmerTranslation
        ? compactSinglePassSchema
        : transcribeOnlySchema,
      primaryModel: route.primaryModel,
      backupModel: route.backupModel,
      thinkingLevel: route.thinkingLevel,
      usedTranscribePrepass: Boolean(verbatimHint),
      allowTranslation: allowKhmerTranslation,
    };
  };

  const isKeylessSttProfile = (profileRaw: unknown): boolean =>
    isPureWhisperProfile(profileRaw);

  const resolveWhisperTierFromProfile = (profileRaw: unknown): WhisperModelTier =>
    resolveWhisperTierFromProfileKey(profileRaw);

  const extFromAudioMime = (mimeRaw: unknown): string => {
    const m = String(mimeRaw || "").toLowerCase();
    if (m.includes("mp4") || m.includes("m4a")) return ".mp4";
    if (m.includes("webm")) return ".webm";
    if (m.includes("mpeg") || m.includes("mp3")) return ".mp3";
    if (m.includes("ogg")) return ".ogg";
    return ".wav";
  };

  const createWhisperWordByWordTranslator = (
    speedModeRaw: unknown = "balanced",
    _dramaGenreRaw: unknown = "modern"
  ): WhisperCustomBatchTranslator | undefined => {
    if (!getGeminiApiKey() || areAllGeminiStudioModelsCoolingDown()) {
      return undefined;
    }
    const isFast = String(speedModeRaw || "").toLowerCase() === "lightning" || String(speedModeRaw || "").toLowerCase() === "fast";
    return async (lines, _sourceLang, targetLang, context) => {
      const resultMap = new Map<string, { translatedText: string; wordPairs?: SttWordPair[] }>();
      if (lines.length === 0 || targetLang !== "km" || !getGeminiApiKey() || areAllGeminiStudioModelsCoolingDown()) {
        return resultMap;
      }

      const sourceById = new Map(lines.map((l) => [l.id, l.text]));
      const primaryModel = isFast ? GEMINI_FLASH_LITE_MODEL : GEMINI_HYDROGEN_MODEL;
      const backupModel = isFast ? GEMINI_HYDROGEN_MODEL : GEMINI_FLASH_LITE_MODEL;
      const sysInst = buildTranslationSystemInstruction({
        targetLangCode: "km",
        targetLangDesc: "fluent pure Cambodian Khmer Unicode (អក្សរខ្មែរ U+1780–U+17FF)",
        isKhmerTarget: true,
        genreGuide: "",
        toneStyle: "word_by_word",
      });

      const wordPairSchema = {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            id: { type: Type.STRING },
            km: { type: Type.STRING },
            w: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  s: { type: Type.STRING },
                  k: { type: Type.STRING },
                },
                required: ["s", "k"],
              },
            },
          },
          required: ["id", "km", "w"],
        },
      };

      const userPayload = JSON.stringify({
        precedingLines: context?.precedingOriginalLines || [],
        previousKhmerLine: context?.previousTranslatedLine || "",
        lines: lines.map((l) => ({
          id: l.id,
          speaker: l.speakerName || "",
          text: l.text,
        })),
        instruction:
          'For each item, translate ONLY the exact spoken words of "text" accurately into Khmer ("km") word-by-word with strict Chuon Nath / RAC orthography (អក្ខរាវិរុទ្ធ). NEVER add extra filler words, NEVER output slash alternatives like "បាទ/ចាស", and NEVER replace simple pronouns with palace honorifics (e.g. "是的" -> "បាទ", "我" -> "ខ្ញុំ", "你" -> "អ្នក"). Include "w": array of word-by-word pairs { "s": sourceWord, "k": khmerWord }.',
      });

      try {
        const outcome = await executeWithModelAndKeylessFallback({
          primaryModel,
          backupModel,
          tracker: geminiQuotaTracker,
          invokeModel: async (model) => {
            const resp = await getAi().models.generateContent({
              model,
              contents: userPayload,
              config: {
                httpOptions: { timeout: 22000 },
                systemInstruction: sysInst,
                thinkingConfig: {
                  thinkingLevel: resolveSafeThinkingLevel(
                    model,
                    model === GEMINI_FLASH_LITE_MODEL ? ThinkingLevel.MINIMAL : ThinkingLevel.LOW
                  ),
                },
                responseMimeType: "application/json",
                responseSchema: wordPairSchema,
              },
            });
            return parseJsonArrayResilient<Record<string, unknown>>(resp.text ?? "[]");
          },
          runKeylessFallback: async () => [],
        });

        for (const row of outcome.result || []) {
          const id = String(row.id || "").trim();
          const origSrc = sourceById.get(id) || "";
          const rawKm = stripStrayThaiFromKhmer(String(row.km || "").trim());
          const km = normalizeFaithfulKhmerTranslation(origSrc, rawKm, "km");
          if (!id || !km) continue;
          const rawPairs = Array.isArray(row.w) ? row.w : [];
          const wordPairs: SttWordPair[] = rawPairs
            .map((p: unknown) => {
              const obj = (p && typeof p === "object" ? p : {}) as Record<string, unknown>;
              const src = String(obj.s || "").trim();
              const k = normalizeFaithfulKhmerTranslation(
                src,
                stripStrayThaiFromKhmer(String(obj.k || "").trim()),
                "km"
              );
              return src && k ? { src, km: k } : null;
            })
            .filter((x): x is SttWordPair => x !== null);
          resultMap.set(id, { translatedText: km, ...(wordPairs.length > 0 ? { wordPairs } : {}) });
        }
      } catch {
        // Leave map empty so keyless strict word-by-word fallback populates cleanly
      }
      return resultMap;
    };
  };

  // Lightning SSE Streaming Audio Listening -> Phrase Splitting -> Speaker Classification -> Khmer Translation (Gemini AI or Keyless Whisper)
  app.post("/api/drama/transcribe-translate-stream", async (req, res) => {
    const abortCtrl = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) abortCtrl.abort();
    });

    try {
      const {
        audioBase64,
        mimeType = "audio/wav",
        durationSec = 45,
        offsetSec = 0,
        modelProfile = "smart_auto",
        speedMode = "lightning",
        allowTranslation = true,
        useKeyless = false,
        sessionId = "",
        languageHint = "auto",
        dramaGenre = "palace",
      } = req.body ?? {};
      if (!audioBase64 || typeof audioBase64 !== "string") {
        return res.status(400).json({ error: "Audio data is required." });
      }

      const routeCheck = resolveFileModelsForProfile(modelProfile, speedMode);
      const engineRoute = resolveServerAudioEngineRoute({
        profile: modelProfile,
        useKeyless,
        hasGeminiKey: Boolean(getGeminiApiKey()),
        allGeminiModelsCoolingDown: routeCheck.allGeminiModelsCoolingDown,
      });
      if (engineRoute === "gemini_missing_key_error") {
        return res.status(400).json({
          error:
            "ម៉ូដែល Gemini សុទ្ធ ត្រូវការ GEMINI_API_KEY — មិនលាយ ឬប្តូរទៅ OpenAI Whisper ទេ។ សូមជ្រើស Whisper ដោយឡែក ប្រសិនបើមិនប្រើ API Key។",
        });
      }
      if (engineRoute === "voice_typing_unsupported_file") {
        return res.status(400).json({
          error:
            "Google Docs Voice Typing សម្រាប់មីក្រូហ្វូនផ្ទាល់ — សម្រាប់ឯកសារវីដេអូ សូមជ្រើស Gemini សុទ្ធ ឬ OpenAI Whisper សុទ្ធ។",
        });
      }
      const pureGeminiBlock = getPureGeminiPreflightBlockError(engineRoute);
      if (pureGeminiBlock) {
        return res.status(pureGeminiBlock.statusCode).json({ error: pureGeminiBlock.error });
      }
      const allowKeylessFallback = shouldAllowKeylessFallbackForProfile(modelProfile);
      const isPureWhisper = engineRoute === "whisper_pure";
      const wantKeylessStt =
        engineRoute === "whisper_pure" || engineRoute === "smart_auto_whisper";

      res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-transform");
      res.setHeader("Connection", "keep-alive");
      res.setHeader("X-Accel-Buffering", "no");
      res.flushHeaders?.();

      const writeSse = (event: string, data: unknown) => {
        if (res.writableEnded || abortCtrl.signal.aborted) return;
        res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      };

      const sanitizeHintLang = (raw: unknown): SttLanguage => {
        const v = String(raw || "").trim().toLowerCase();
        return v === "km" || v === "zh" || v === "en" || v === "th" || v === "vi" || v === "ja" || v === "ko"
          ? v
          : "auto";
      };

      const runKeylessStream = async () => {
        const cleanB64 = stripAudioBase64DataUriPrefix(audioBase64);
        const audioBuf = Buffer.from(cleanB64, "base64");
        const decoded = await decodeMediaBufferTo16kPcm(audioBuf, extFromAudioMime(mimeType));
        const sttLang: SttLanguage = "auto";
        const sttModelMode =
          speedMode === "accurate"
            ? "accurate"
            : speedMode === "turbo"
            ? "balanced"
            : "fast";
        const whisperModel = resolveWhisperTierFromProfile(modelProfile);
        const allowKhmer = allowTranslation !== false;
        let emittedCount = 0;

        const sttResult = await transcribeAudioKeyless({
          pcm: decoded.pcm,
          durationSec: decoded.durationSec || Math.max(0.5, Number(durationSec) || 45),
          offsetSec: Number(offsetSec) || 0,
          language: sttLang,
          languageHint: sanitizeHintLang(languageHint),
          sessionKey: typeof sessionId === "string" && sessionId.trim() ? sessionId.trim() : undefined,
          modelMode: sttModelMode,
          whisperModel,
          diarize: true,
          dramaNaming: true,
          longPhraseMode: true,
          translateTo: allowKhmer ? "km" : "none",
          customBatchTranslator:
            allowKhmer && !isPureWhisper
              ? createWhisperWordByWordTranslator(speedMode, dramaGenre)
              : undefined,
          signal: abortCtrl.signal,
          onSegment: (seg) => {
            const cleanOrig = sanitizeTranscriptText(seg.text);
            if (!cleanOrig) return;
            const cleanKm = allowKhmer
              ? normalizeKhmerOrthography(sanitizeTranscriptText(stripStrayThaiFromKhmer(seg.translatedText || cleanOrig)))
              : "";
            emittedCount++;
            writeSse("cue", {
              startSec: seg.startSec,
              endSec: seg.endSec,
              speakerName: seg.speakerName,
              speakerGender: seg.speakerGender,
              speakerAgeGroup: seg.speakerAgeGroup,
              emotion: "natural",
              chineseText: cleanOrig,
              khmerText: cleanKm,
              ...(seg.wordPairs && seg.wordPairs.length > 0 ? { wordPairs: seg.wordPairs } : {}),
            });
          },
        });

        return {
          count: emittedCount,
          modelUsed: `khmer-stt:${sttResult.modelUsed}`,
          languageUsed: sttResult.languageUsed,
        };
      };

      if (wantKeylessStt) {
        const keylessDone = await runKeylessStream();
        writeSse("done", keylessDone);
        if (!res.writableEnded) res.end();
        return;
      }

      const wavCheckBuf = extractWavBufferForSilenceCheck(audioBase64, mimeType);
      const {
        clipDur,
        offsetSec: numOffset,
        audioContents,
        systemInstruction,
        responseSchema,
        primaryModel,
        backupModel,
        thinkingLevel,
        usedTranscribePrepass,
        allowTranslation: allowKhmerTrans,
      } = await buildTranscribePayload(req.body ?? {});

      let streamCueTotal = 0;
      const streamModel = async (modelName: string) => {
        const extractor = new JsonArrayStreamExtractor();
        let emittedCount = 0;
        let rawNormalizedCount = 0;
        let bufferedCue: NormalizedServerCue | null = null;

        const flushBufferedCue = () => {
          if (!bufferedCue) return;
          emittedCount++;
          streamCueTotal++;
          writeSse("cue", bufferedCue);
          bufferedCue = null;
        };

        const pushNormalizedCue = (normalized: NormalizedServerCue) => {
          if (bufferedCue && canMergeServerCues(bufferedCue, normalized)) {
            bufferedCue = mergeServerCuePair(bufferedCue, normalized);
          } else {
            flushBufferedCue();
            bufferedCue = normalized;
          }
        };

        const streamResp = await getAi().models.generateContentStream({
          model: modelName,
          contents: audioContents,
          config: {
            httpOptions: { timeout: 60000 },
            abortSignal: abortCtrl.signal,
            systemInstruction,
            thinkingConfig: {
              thinkingLevel: resolveSafeThinkingLevel(modelName, thinkingLevel),
            },
            responseMimeType: "application/json",
            responseSchema,
          },
        });

        for await (const chunk of streamResp) {
          if (abortCtrl.signal.aborted) break;
          const textPart = chunk.text ?? "";
          if (!textPart) continue;
          const items = extractor.push(textPart);
          for (const item of items) {
            const normalized = normalizeExtractedCue(
              item,
              rawNormalizedCount,
              clipDur,
              numOffset,
              allowKhmerTrans,
              wavCheckBuf
            );
            if (normalized) {
              rawNormalizedCount++;
              pushNormalizedCue(normalized);
            }
          }
        }

        // Recover any trailing objects if stream closed slightly before array bracket
        if (rawNormalizedCount === 0 && extractor.fullText.trim()) {
          const recovered = parseJsonArrayResilient<Record<string, unknown>>(
            extractor.fullText
          );
          for (const item of recovered) {
            const normalized = normalizeExtractedCue(
              item,
              rawNormalizedCount,
              clipDur,
              numOffset,
              allowKhmerTrans,
              wavCheckBuf
            );
            if (normalized) {
              rawNormalizedCount++;
              pushNormalizedCue(normalized);
            }
          }
        }

        flushBufferedCue();

        return {
          count: emittedCount,
          modelUsed: usedTranscribePrepass
            ? `gemini-3.5-transcribe+${modelName}`
            : modelName,
          languageUsed: undefined as string | undefined,
        };
      };

      const outcome = await executeWithModelAndKeylessFallback({
        primaryModel,
        backupModel,
        tracker: geminiQuotaTracker,
        allowKeylessFallback,
        isAborted: () => abortCtrl.signal.aborted,
        canRetryAfterPrimaryError: () => streamCueTotal === 0,
        canFallbackKeylessAfterBackupError: () => allowKeylessFallback && streamCueTotal === 0,
        invokeModel: (model) => streamModel(model),
        runKeylessFallback: allowKeylessFallback ? () => runKeylessStream() : undefined,
        onSwitchModel: (fromModel, toModel, err) => {
          console.warn(
            `Switching transcribe-translate-stream from ${fromModel} to ${toModel}:`,
            parseFriendlyApiError(err).message
          );
        },
        onFallbackKeyless: (lastModel, err) => {
          console.warn(
            `Switching transcribe-translate-stream from ${lastModel} to Keyless Whisper fallback:`,
            parseFriendlyApiError(err).message
          );
        },
      });

      writeSse("done", {
        count: outcome.result.count,
        modelUsed: outcome.result.modelUsed,
        ...(outcome.result.languageUsed ? { languageUsed: outcome.result.languageUsed } : {}),
      });
      if (!res.writableEnded) res.end();
    } catch (err) {
      if (abortCtrl.signal.aborted) {
        if (!res.writableEnded) res.end();
        return;
      }
      const formatted = logApiRouteError("Transcribe-translate-stream error", err);
      if (!res.headersSent) {
        res.status(formatted.statusCode).json({ error: formatted.message });
      } else if (!res.writableEnded) {
        res.write(
          `event: error\ndata: ${JSON.stringify({
            error: formatted.message,
            statusCode: formatted.statusCode,
          })}\n\n`
        );
        res.end();
      }
    }
  });

  // Ultra-fast Single-Pass Audio Listening -> Phrase Splitting -> Speaker Gender & Age Classification -> Khmer Translation
  app.post("/api/drama/transcribe-translate", async (req, res) => {
    try {
      const {
        audioBase64,
        mimeType = "audio/wav",
        durationSec = 45,
        offsetSec = 0,
        modelProfile = "smart_auto",
        speedMode = "lightning",
        allowTranslation = true,
        useKeyless = false,
        sessionId = "",
        languageHint = "auto",
        dramaGenre = "palace",
      } = req.body ?? {};
      if (!audioBase64 || typeof audioBase64 !== "string") {
        return res.status(400).json({ error: "Audio data is required." });
      }

      const routeCheck = resolveFileModelsForProfile(modelProfile, speedMode);
      const engineRoute = resolveServerAudioEngineRoute({
        profile: modelProfile,
        useKeyless,
        hasGeminiKey: Boolean(getGeminiApiKey()),
        allGeminiModelsCoolingDown: routeCheck.allGeminiModelsCoolingDown,
      });
      if (engineRoute === "gemini_missing_key_error") {
        return res.status(400).json({
          error:
            "ម៉ូដែល Gemini សុទ្ធ ត្រូវការ GEMINI_API_KEY — មិនលាយ ឬប្តូរទៅ OpenAI Whisper ទេ។ សូមជ្រើស Whisper ដោយឡែក ប្រសិនបើមិនប្រើ API Key។",
        });
      }
      if (engineRoute === "voice_typing_unsupported_file") {
        return res.status(400).json({
          error:
            "Google Docs Voice Typing សម្រាប់មីក្រូហ្វូនផ្ទាល់ — សម្រាប់ឯកសារវីដេអូ សូមជ្រើស Gemini សុទ្ធ ឬ OpenAI Whisper សុទ្ធ។",
        });
      }
      const pureGeminiBlock = getPureGeminiPreflightBlockError(engineRoute);
      if (pureGeminiBlock) {
        return res.status(pureGeminiBlock.statusCode).json({ error: pureGeminiBlock.error });
      }
      const allowKeylessFallback = shouldAllowKeylessFallbackForProfile(modelProfile);
      const isPureWhisper = engineRoute === "whisper_pure";
      const wantKeylessStt =
        engineRoute === "whisper_pure" || engineRoute === "smart_auto_whisper";

      const sanitizeHintLang = (raw: unknown): SttLanguage => {
        const v = String(raw || "").trim().toLowerCase();
        return v === "km" || v === "zh" || v === "en" || v === "th" || v === "vi" || v === "ja" || v === "ko"
          ? v
          : "auto";
      };

      const runKeylessBatch = async () => {
        const cleanB64 = stripAudioBase64DataUriPrefix(audioBase64);
        const audioBuf = Buffer.from(cleanB64, "base64");
        const decoded = await decodeMediaBufferTo16kPcm(audioBuf, extFromAudioMime(mimeType));
        const sttLang: SttLanguage = "auto";
        const sttModelMode =
          speedMode === "accurate"
            ? "accurate"
            : speedMode === "turbo"
            ? "balanced"
            : "fast";
        const whisperModel = resolveWhisperTierFromProfile(modelProfile);
        const allowKhmer = allowTranslation !== false;
        const sttResult = await transcribeAudioKeyless({
          pcm: decoded.pcm,
          durationSec: decoded.durationSec || Math.max(0.5, Number(durationSec) || 45),
          offsetSec: Number(offsetSec) || 0,
          language: sttLang,
          languageHint: sanitizeHintLang(languageHint),
          sessionKey: typeof sessionId === "string" && sessionId.trim() ? sessionId.trim() : undefined,
          modelMode: sttModelMode,
          whisperModel,
          diarize: true,
          dramaNaming: true,
          longPhraseMode: true,
          translateTo: allowKhmer ? "km" : "none",
          customBatchTranslator:
            allowKhmer && !isPureWhisper
              ? createWhisperWordByWordTranslator(speedMode, dramaGenre)
              : undefined,
        });

        const cues = sttResult.segments
          .map((seg) => {
            const cleanOrig = sanitizeTranscriptText(seg.text);
            if (!cleanOrig) return null;
            const cleanKm = allowKhmer
              ? normalizeKhmerOrthography(sanitizeTranscriptText(stripStrayThaiFromKhmer(seg.translatedText || cleanOrig)))
              : "";
            return {
              startSec: seg.startSec,
              endSec: seg.endSec,
              speakerName: seg.speakerName,
              speakerGender: seg.speakerGender,
              speakerAgeGroup: seg.speakerAgeGroup,
              emotion: "natural",
              chineseText: cleanOrig,
              khmerText: cleanKm,
              ...(seg.wordPairs && seg.wordPairs.length > 0 ? { wordPairs: seg.wordPairs } : {}),
            };
          })
          .filter((c): c is NonNullable<typeof c> => c !== null);

        return {
          cues,
          modelUsed: `khmer-stt:${sttResult.modelUsed}`,
          languageUsed: sttResult.languageUsed,
        };
      };

      if (wantKeylessStt) {
        return res.json(await runKeylessBatch());
      }

      const wavCheckBuf = extractWavBufferForSilenceCheck(audioBase64, mimeType);
      const {
        clipDur,
        offsetSec: numOffset,
        audioContents,
        systemInstruction,
        responseSchema,
        primaryModel,
        backupModel,
        thinkingLevel,
        usedTranscribePrepass,
        allowTranslation: allowKhmerTrans,
      } = await buildTranscribePayload(req.body ?? {});

      const runSinglePass = async (modelName: string) =>
        callWithRetry(
          async () => {
            const response = await getAi().models.generateContent({
              model: modelName,
              contents: audioContents,
              config: {
                httpOptions: { timeout: 60000 },
                systemInstruction,
                thinkingConfig: {
                  thinkingLevel: resolveSafeThinkingLevel(modelName, thinkingLevel),
                },
                responseMimeType: "application/json",
                responseSchema,
              },
            });
            const parsed = parseJsonArrayResilient<Record<string, unknown>>(response.text ?? "[]");
            const rawCues = parsed
              .map((item, idx) =>
                normalizeExtractedCue(
                  item,
                  idx,
                  clipDur,
                  numOffset,
                  allowKhmerTrans,
                  wavCheckBuf
                )
              )
              .filter((c): c is NonNullable<typeof c> => Boolean(c));
            const cues = mergeConsecutiveServerCues(rawCues);
            return {
              cues,
              modelUsed: usedTranscribePrepass
                ? `gemini-3.5-transcribe+${modelName}`
                : modelName,
            };
          },
          2,
          400,
          true
        );

      const outcome = await executeWithModelAndKeylessFallback({
        primaryModel,
        backupModel,
        tracker: geminiQuotaTracker,
        allowKeylessFallback,
        invokeModel: (model) => runSinglePass(model),
        runKeylessFallback: allowKeylessFallback ? () => runKeylessBatch() : undefined,
        onSwitchModel: (fromModel, toModel, err) => {
          console.warn(
            `Switching transcribe-translate from ${fromModel} to ${toModel}:`,
            parseFriendlyApiError(err).message
          );
        },
        onFallbackKeyless: (lastModel, err) => {
          console.warn(
            `Switching transcribe-translate from ${lastModel} to Keyless Whisper fallback:`,
            parseFriendlyApiError(err).message
          );
        },
      });

      res.json(outcome.result);
    } catch (err) {
      const formatted = logApiRouteError("Transcribe-translate error", err);
      res.status(formatted.statusCode).json({ error: formatted.message });
    }
  });

  // Batch or single-line Chinese -> Khmer translation (story-context aware via Gemini AI or Keyless dialogue fallback)
  app.post("/api/drama/translate-lines", async (req, res) => {
    try {
      const {
        lines,
        dramaGenre = "palace",
        toneStyle = "natural",
        speedMode = "lightning",
        allowTranslation = true,
        useKeyless = false,
        modelProfile = "smart_auto",
        targetLanguage = "km",
        storyContext = null,
        precedingLines = [],
        followingLines = [],
        storyAware = true,
      } = req.body ?? {};
      const resolvedTargetLang =
        typeof targetLanguage === "string" && targetLanguage.trim()
          ? targetLanguage.trim().toLowerCase()
          : "km";
      const isKhmerTarget = resolvedTargetLang === "km";

      if (isKhmerTarget && allowTranslation === false) {
        return res.status(403).json({
          error: "ផ្ទាំង «អត្ថបទខ្មែរ (អូស/បន្លាយ)» កំពុងបិទ (ហាមបកប្រែ) — សូមបើកឡើងវិញជាមុនសិន។",
        });
      }
      if (!Array.isArray(lines) || lines.length === 0) {
        return res.status(400).json({ error: "At least one dialogue line is required." });
      }

      type InputLine = {
        id: string;
        speakerName?: string;
        speakerGender?: string;
        speakerAgeGroup?: string;
        emotion?: string;
        startSec?: number;
        endSec?: number;
        chineseText: string;
        existingKhmerText?: string;
      };

      const normalizedLines: InputLine[] = lines.map((l: Record<string, unknown>, idx: number) => ({
        id: String(l?.id || `line_${idx}`),
        speakerName: String(l?.speakerName || "").trim(),
        ...(typeof l?.speakerGender === "string" ? { speakerGender: l.speakerGender } : {}),
        ...(typeof l?.speakerAgeGroup === "string" ? { speakerAgeGroup: l.speakerAgeGroup } : {}),
        ...(typeof l?.emotion === "string" ? { emotion: l.emotion } : {}),
        ...(typeof l?.startSec === "number" ? { startSec: l.startSec } : {}),
        ...(typeof l?.endSec === "number" ? { endSec: l.endSec } : {}),
        chineseText: String(l?.chineseText || ""),
        ...(typeof l?.existingKhmerText === "string" && l.existingKhmerText.trim()
          ? { existingKhmerText: l.existingKhmerText.trim() }
          : {}),
      }));

      const normalizeNeighborList = (raw: unknown) =>
        Array.isArray(raw)
          ? raw
              .slice(0, 6)
              .map((n: Record<string, unknown>) => ({
                speakerName: String(n?.speakerName || "").trim(),
                chineseText: String(n?.chineseText || "").trim(),
                khmerText: String(n?.khmerText || "").trim(),
              }))
              .filter((n) => n.chineseText || n.khmerText)
          : [];
      const reqPreceding = normalizeNeighborList(precedingLines);
      const reqFollowing = normalizeNeighborList(followingLines);

      const targetLanguageDescriptions: Record<string, string> = {
        km: "fluent pure Cambodian Khmer Unicode (អក្សរខ្មែរ U+1780–U+17FF, NEVER Thai script)",
        en: "natural expressive English",
        zh: "natural Simplified Chinese (简体中文)",
        ja: "natural Japanese (日本語)",
        th: "natural Thai (ภาษาไทย)",
        ko: "natural Korean (한국어)",
        vi: "natural Vietnamese (Tiếng Việt)",
        tl: "natural Filipino / Tagalog",
        fil: "natural Filipino / Tagalog",
        id: "natural Indonesian (Bahasa Indonesia)",
        ms: "natural Malay (Bahasa Melayu)",
        hi: "natural Hindi (हिन्दी Devanagari script)",
      };
      const targetLangDesc =
        targetLanguageDescriptions[resolvedTargetLang] ||
        `natural ${resolvedTargetLang}`;

      const useStoryReasoning = isKhmerTarget && storyAware !== false;
      const isAccurate = speedMode === "accurate" || useStoryReasoning;
      let primaryModel: GeminiStudioModel = isAccurate
        ? GEMINI_HYDROGEN_MODEL
        : GEMINI_FLASH_LITE_MODEL;
      let backupModel: GeminiStudioModel = isAccurate
        ? GEMINI_FLASH_LITE_MODEL
        : GEMINI_HYDROGEN_MODEL;
      if (
        geminiQuotaTracker.isCoolingDown(primaryModel) &&
        !geminiQuotaTracker.isCoolingDown(backupModel)
      ) {
        const swap = primaryModel;
        primaryModel = backupModel;
        backupModel = swap;
      }

      const isWhisperProfile = isKeylessSttProfile(modelProfile);
      const effectiveToneStyle =
        toneStyle === "concise"
          ? "concise"
          : isWhisperProfile || toneStyle === "word_by_word"
          ? "word_by_word"
          : "natural";

      const translateKeylessSlice = async (targetLines: InputLine[]) => {
        const isStrictWordByWord = effectiveToneStyle === "word_by_word";
        const [trMap, wordPairsMap] = await Promise.all([
          translateDialogueLinesKeyless(
            targetLines.map((l) => ({
              id: l.id,
              text: l.chineseText,
            })),
            "auto",
            resolvedTargetLang,
            {
              precedingOriginalLines: reqPreceding
                .map((p) => p.chineseText)
                .filter(Boolean)
                .slice(-2),
              previousTranslatedLine:
                isKhmerTarget && reqPreceding.length > 0
                  ? reqPreceding[reqPreceding.length - 1]?.khmerText || ""
                  : "",
              conversational: !isStrictWordByWord,
              wordByWordStrict: isStrictWordByWord,
            }
          ),
          isStrictWordByWord && isKhmerTarget
            ? translateWordPairsKeyless(
                targetLines.map((l) => ({ id: l.id, text: l.chineseText })),
                "auto",
                "km"
              ).catch(() => new Map<string, SttWordPair[]>())
            : Promise.resolve(new Map<string, SttWordPair[]>()),
        ]);
        return targetLines.map((l) => {
          const rawTr = trMap.get(l.id) || l.chineseText;
          const baseSanitized = isKhmerTarget
            ? isStrictWordByWord
              ? normalizeKhmerOrthography(stripStrayThaiFromKhmer(rawTr))
              : polishKhmerDramaPhrasing(stripStrayThaiFromKhmer(rawTr))
            : rawTr.trim();
          const sanitized =
            effectiveToneStyle === "concise"
              ? condenseTranslationPreserveMeaning(baseSanitized, resolvedTargetLang)
              : baseSanitized;
          const pairs = wordPairsMap.get(l.id);
          return {
            id: l.id,
            speakerName: l.speakerName || "",
            speakerGender: l.speakerGender === "male" ? "male" : "female",
            speakerAgeGroup: validAgeGroups.has(String(l.speakerAgeGroup || ""))
              ? String(l.speakerAgeGroup)
              : "adult",
            emotion: EMOTION_DIRECTIONS[String(l.emotion || "")] ? String(l.emotion) : "natural",
            targetLanguage: resolvedTargetLang,
            translatedText: sanitized,
            khmerText: isKhmerTarget ? sanitized : "",
            ...(pairs && pairs.length > 0 ? { wordPairs: pairs } : {}),
          };
        });
      };

      const strictGeminiTranslate = isPureGeminiProfile(modelProfile);
      const strictNonGeminiTranslate =
        isPureWhisperProfile(modelProfile) || isGoogleVoiceTypingProfile(modelProfile);
      const allowKeylessTranslateFallback = shouldAllowKeylessFallbackForProfile(modelProfile);

      if (strictGeminiTranslate && !getGeminiApiKey()) {
        return res.status(400).json({
          error:
            "ម៉ូដែល Gemini សុទ្ធ ត្រូវការ GEMINI_API_KEY សម្រាប់បកប្រែ — មិនប្តូរទៅ Keyless ទេ។",
        });
      }

      const wantKeylessTranslate =
        strictNonGeminiTranslate ||
        (!strictGeminiTranslate &&
          (Boolean(useKeyless) ||
            !getGeminiApiKey() ||
            (geminiQuotaTracker.isCoolingDown(primaryModel) &&
              geminiQuotaTracker.isCoolingDown(backupModel))));

      if (wantKeylessTranslate) {
        return res.json({
          translations: await translateKeylessSlice(normalizedLines),
          modelUsed: strictNonGeminiTranslate ? "whisper-keyless-pure" : "keyless-translate",
        });
      }

      const genreGuide = getDramaGenrePrompt(dramaGenre);
      let effectiveStoryContext: StoryContextInput | null =
        storyContext && typeof storyContext === "object"
          ? (storyContext as StoryContextInput)
          : null;

      // For long multi-slice scripts without a plotSummary, extract a fast holistic story + character map first
      // so every slice stays 100% faithful to the storyline & honorifics.
      if (
        useStoryReasoning &&
        normalizedLines.length > 40 &&
        !String(effectiveStoryContext?.plotSummary || "").trim()
      ) {
        try {
          const digestLines = normalizedLines.slice(0, 120).map((l, idx) => ({
            idx: idx + 1,
            speaker: l.speakerName || "តួអង្គ",
            gender: l.speakerGender || "female",
            text: l.chineseText,
          }));
          const prepassModel = geminiQuotaTracker.isCoolingDown(GEMINI_HYDROGEN_MODEL)
            ? GEMINI_FLASH_LITE_MODEL
            : GEMINI_HYDROGEN_MODEL;
          const preResp = await getAi().models.generateContent({
            model: prepassModel,
            contents: JSON.stringify({
              mediaTitle: effectiveStoryContext?.mediaTitle || "",
              extraNotes: effectiveStoryContext?.extraNotes || "",
              dialogue: digestLines,
            }),
            config: {
              httpOptions: { timeout: 25000 },
              systemInstruction: `Read this drama script holistically and return compact JSON { plotSummary, toneAnalysis, characters: [{ name, role, relationship, honorifics }] } in Cambodian Khmer (${genreGuide}) so translators keep pronouns, hierarchy, and plot continuity 100% consistent.`,
              thinkingConfig: {
                thinkingLevel: resolveSafeThinkingLevel(prepassModel, ThinkingLevel.LOW),
              },
              responseMimeType: "application/json",
              responseSchema: {
                type: Type.OBJECT,
                properties: {
                  plotSummary: { type: Type.STRING },
                  toneAnalysis: { type: Type.STRING },
                  characters: {
                    type: Type.ARRAY,
                    items: {
                      type: Type.OBJECT,
                      properties: {
                        name: { type: Type.STRING },
                        role: { type: Type.STRING },
                        relationship: { type: Type.STRING },
                        honorifics: { type: Type.STRING },
                      },
                      required: ["name", "role", "relationship", "honorifics"],
                    },
                  },
                },
                required: ["plotSummary", "toneAnalysis", "characters"],
              },
            },
          });
          const parsedCtx = parseJsonObjectResilient<StoryContextInput>(
            preResp.text ?? "{}"
          );
          if (parsedCtx && (parsedCtx.plotSummary || parsedCtx.characters?.length)) {
            effectiveStoryContext = {
              ...(effectiveStoryContext || {}),
              plotSummary: parsedCtx.plotSummary || effectiveStoryContext?.plotSummary,
              toneAnalysis: parsedCtx.toneAnalysis || effectiveStoryContext?.toneAnalysis,
              characters:
                Array.isArray(parsedCtx.characters) && parsedCtx.characters.length > 0
                  ? parsedCtx.characters
                  : effectiveStoryContext?.characters,
            };
          }
        } catch {
          // Proceed cleanly with available context if prepass fails
        }
      }

      const systemInstruction = buildTranslationSystemInstruction({
        targetLangCode: resolvedTargetLang,
        targetLangDesc,
        isKhmerTarget,
        genreGuide,
        toneStyle: effectiveToneStyle,
        storyContext: effectiveStoryContext,
      });

      const includeWordPairs = isKhmerTarget && effectiveToneStyle === "word_by_word";
      const responseSchema = {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            id: { type: Type.STRING },
            n: { type: Type.STRING },
            g: { type: Type.STRING },
            a: { type: Type.STRING },
            m: { type: Type.STRING },
            ...(isKhmerTarget ? { km: { type: Type.STRING } } : { tr: { type: Type.STRING } }),
            ...(includeWordPairs
              ? {
                  w: {
                    type: Type.ARRAY,
                    items: {
                      type: Type.OBJECT,
                      properties: {
                        s: { type: Type.STRING },
                        k: { type: Type.STRING },
                      },
                      required: ["s", "k"],
                    },
                  },
                }
              : {}),
          },
          required: ["id", "n", "g", "a", "m", isKhmerTarget ? "km" : "tr"],
        },
      };

      let lastUsedModel: string = primaryModel;
      const translateSlice = async (
        slice: InputLine[],
        slicePreceding: Array<{ speakerName?: string; chineseText?: string; khmerText?: string }>,
        sliceFollowing: Array<{ speakerName?: string; chineseText?: string; khmerText?: string }>
      ) => {
        const hasNeighbors = slicePreceding.length > 0 || sliceFollowing.length > 0;
        const targetPayload = slice.map((l) => ({
          id: l.id,
          speakerName: l.speakerName || "",
          ...(l.speakerGender ? { gender: l.speakerGender } : {}),
          ...(l.speakerAgeGroup ? { ageGroup: l.speakerAgeGroup } : {}),
          ...(l.emotion ? { emotion: l.emotion } : {}),
          chineseText: l.chineseText,
          ...(l.existingKhmerText ? { draftKhmer: l.existingKhmerText } : {}),
        }));
        const payload = hasNeighbors
          ? JSON.stringify({
              readOnlyPrecedingLines: slicePreceding,
              linesToTranslate: targetPayload,
              readOnlyFollowingLines: sliceFollowing,
              instruction:
                "Use readOnlyPrecedingLines and readOnlyFollowingLines ONLY for plot, pronoun, and speaker-relationship continuity. Output JSON ONLY for linesToTranslate IDs.",
            })
          : JSON.stringify(targetPayload);

        const invoke = (modelName: string) =>
          callWithRetry(
            async () => {
              const targetThink = useStoryReasoning
                ? speedMode === "accurate"
                  ? ThinkingLevel.MEDIUM
                  : ThinkingLevel.LOW
                : ThinkingLevel.MINIMAL;
              const response = await getAi().models.generateContent({
                model: modelName,
                contents: payload,
                config: {
                  httpOptions: { timeout: 55000 },
                  systemInstruction,
                  thinkingConfig: {
                    thinkingLevel: resolveSafeThinkingLevel(modelName, targetThink),
                  },
                  responseMimeType: "application/json",
                  responseSchema,
                },
              });
              const rawRows = parseJsonArrayResilient<Record<string, unknown>>(
                response.text ?? "[]"
              );
              const targetIdSet = new Set(slice.map((s) => s.id));
              const filteredRows = rawRows.filter((row) =>
                targetIdSet.has(String(row.id || ""))
              );
              const rowsToMap = filteredRows.length > 0 ? filteredRows : rawRows;
              return rowsToMap.map((row) => {
                const rawG = String(row.g ?? row.speakerGender ?? "").trim().toLowerCase();
                const rawA = String(row.a ?? row.speakerAgeGroup ?? "").trim().toLowerCase();
                const rawM = String(row.m ?? row.emotion ?? "natural").trim();
                const rawTr = isKhmerTarget
                  ? String(row.km ?? row.khmerText ?? "").trim()
                  : String(row.tr ?? row.translatedText ?? row.km ?? "").trim();
                const baseTr = isKhmerTarget
                  ? effectiveToneStyle === "word_by_word"
                    ? normalizeKhmerOrthography(stripStrayThaiFromKhmer(rawTr))
                    : polishKhmerDramaPhrasing(stripStrayThaiFromKhmer(rawTr))
                  : rawTr;
                const cleanTr =
                  effectiveToneStyle === "concise"
                    ? condenseTranslationPreserveMeaning(baseTr, resolvedTargetLang)
                    : baseTr;
                const wordPairs = includeWordPairs && Array.isArray(row.w)
                  ? (row.w as unknown[])
                      .map((p) => {
                        const obj = (p && typeof p === "object" ? p : {}) as Record<string, unknown>;
                        const src = String(obj.s || "").trim();
                        const km = normalizeKhmerOrthography(
                          stripStrayThaiFromKhmer(String(obj.k || "").trim())
                        );
                        return src && km ? { src, km } : null;
                      })
                      .filter((x): x is SttWordPair => x !== null)
                  : undefined;
                return {
                  id: String(row.id || ""),
                  speakerName: String(row.n ?? row.speakerName ?? "").trim(),
                  speakerGender: rawG === "m" || rawG === "male" ? "male" : "female",
                  speakerAgeGroup: validAgeGroups.has(rawA) ? rawA : "adult",
                  emotion: EMOTION_DIRECTIONS[rawM] ? rawM : "natural",
                  targetLanguage: resolvedTargetLang,
                  translatedText: cleanTr,
                  khmerText: isKhmerTarget ? cleanTr : "",
                  ...(wordPairs && wordPairs.length > 0 ? { wordPairs } : {}),
                };
              });
            },
            2,
            400,
            true
          );

        const outcome = await executeWithModelAndKeylessFallback({
          primaryModel,
          backupModel,
          tracker: geminiQuotaTracker,
          allowKeylessFallback: allowKeylessTranslateFallback,
          invokeModel: (model) => invoke(model),
          runKeylessFallback: allowKeylessTranslateFallback
            ? () => translateKeylessSlice(slice)
            : undefined,
        });
        lastUsedModel = outcome.usedKeylessFallback ? "keyless-translate" : outcome.modelUsed;
        return outcome.result;
      };

      // Keep scenes up to 40 lines in a single holistic pass so there is zero context breakage
      const BATCH_SIZE = normalizedLines.length <= 40 ? 40 : 28;
      const sliceSpecs: Array<{
        slice: InputLine[];
        prec: Array<{ speakerName?: string; chineseText?: string; khmerText?: string }>;
        foll: Array<{ speakerName?: string; chineseText?: string; khmerText?: string }>;
      }> = [];
      for (let i = 0; i < normalizedLines.length; i += BATCH_SIZE) {
        const slice = normalizedLines.slice(i, i + BATCH_SIZE);
        const slicePrec =
          i === 0
            ? reqPreceding
            : normalizedLines.slice(Math.max(0, i - 3), i).map((x) => ({
                speakerName: x.speakerName,
                chineseText: x.chineseText,
                khmerText: x.existingKhmerText,
              }));
        const sliceFoll =
          i + BATCH_SIZE >= normalizedLines.length
            ? reqFollowing
            : normalizedLines
                .slice(i + BATCH_SIZE, Math.min(normalizedLines.length, i + BATCH_SIZE + 3))
                .map((x) => ({
                  speakerName: x.speakerName,
                  chineseText: x.chineseText,
                  khmerText: x.existingKhmerText,
                }));
        sliceSpecs.push({ slice, prec: slicePrec, foll: sliceFoll });
      }

      const results = new Array(sliceSpecs.length);
      let cursor = 0;
      const workerCount = Math.min(6, sliceSpecs.length);
      await Promise.all(
        Array.from({ length: workerCount }, async () => {
          while (true) {
            const idx = cursor++;
            if (idx >= sliceSpecs.length) break;
            results[idx] = await translateSlice(
              sliceSpecs[idx].slice,
              sliceSpecs[idx].prec,
              sliceSpecs[idx].foll
            );
          }
        })
      );

      res.json({ translations: results.flat(), modelUsed: lastUsedModel });
    } catch (err) {
      const formatted = logApiRouteError("Translate-lines error", err);
      res.status(formatted.statusCode).json({ error: formatted.message });
    }
  });

  // Fast holistic story-context Khmer alignment pass (runs automatically after chunked audio transcription or on demand)
  app.post("/api/drama/align-story-translations", async (req, res) => {
    try {
      const {
        cues = [],
        dramaGenre = "palace",
        extraNotes = "",
        videoFrames = [],
        durationSec = 30,
        mediaTitle = "",
        allowTranslation = true,
        useKeyless = false,
        modelProfile = "smart_auto",
      } = req.body ?? {};

      if (allowTranslation === false) {
        return res.status(403).json({
          error: "ផ្ទាំង «អត្ថបទខ្មែរ (អូស/បន្លាយ)» កំពុងបិទ (ហាមបកប្រែ) — សូមបើកឡើងវិញជាមុនសិន។",
        });
      }

      const validCues = Array.isArray(cues) ? cues : [];
      if (validCues.length === 0) {
        return res.status(400).json({ error: "មិនមានឃ្លាសម្រាប់សម្រួលតាមសាច់រឿងទេ។" });
      }

      const compactCues = validCues.map((c: Record<string, unknown>, idx: number) => ({
        id: String(c.id || `cue_${idx}`),
        startSec: Number(c.startSec) || 0,
        endSec: Number(c.endSec) || 0,
        speakerName: String(c.speakerName || ""),
        speakerGender: String(c.speakerGender || "female"),
        speakerAgeGroup: String(c.speakerAgeGroup || "adult"),
        emotion: String(c.emotion || "natural"),
        chineseText: String(c.chineseText || ""),
        khmerText: String(c.khmerText || ""),
      }));

      const genreGuide = getDramaGenrePrompt(String(dramaGenre || "palace"));
      const cleanNotes = typeof extraNotes === "string" ? extraNotes.trim() : "";
      const cleanTitle = typeof mediaTitle === "string" ? mediaTitle.trim() : "";

      const strictGeminiAlign = isPureGeminiProfile(modelProfile);
      const isWhisperStrictAlign =
        isPureWhisperProfile(modelProfile) || isGoogleVoiceTypingProfile(modelProfile);
      const allowKeylessAlignFallback = shouldAllowKeylessFallbackForProfile(modelProfile);
      const cueSourceById = new Map(compactCues.map((c) => [c.id, c.chineseText]));

      const runKeylessAlign = async () => {
        const linesToMap = compactCues.map((c) => ({
          id: c.id,
          text: c.chineseText.trim() || c.khmerText.trim(),
        }));
        const needZhIndices = compactCues.some((c) =>
          /[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AFa-zA-Z]/.test(c.chineseText)
        );
        const translatedMap = needZhIndices
          ? await translateDialogueLinesKeyless(linesToMap, "auto", "km", {
              conversational: !isWhisperStrictAlign,
              wordByWordStrict: isWhisperStrictAlign,
            })
          : new Map<string, string>();
        const refinedCues = compactCues.map((c) => {
          const candidate =
            (needZhIndices ? translatedMap.get(c.id) : "") ||
            c.khmerText ||
            c.chineseText;
          const cleanKm = isWhisperStrictAlign
            ? normalizeFaithfulKhmerTranslation(c.chineseText, stripStrayThaiFromKhmer(candidate), "km")
            : polishKhmerDramaPhrasing(stripStrayThaiFromKhmer(candidate));
          return {
            id: c.id,
            refinedKhmerText: cleanKm || c.khmerText,
            reason: isWhisperStrictAlign
              ? "ផ្ទៀងផ្ទាត់អក្ខរាវិរុទ្ធ និងបកប្រែពីមួយពាក្យទៅមួយពាក្យ (Whisper សុទ្ធ)"
              : "សម្រួលឃ្លាសន្ទនាខ្មែរតាមលំដាប់ឈុត (Keyless)",
            suggestedEmotion: EMOTION_DIRECTIONS[c.emotion] ? c.emotion : "natural",
          };
        });
        return {
          plotSummary: `សង្ខេបសាច់រឿង (${compactCues.length} ឃ្លា · ${String(dramaGenre)})`,
          toneAnalysis: `លំដាប់សន្ទនាសាច់រឿងរយៈពេល ${Math.max(1, Number(durationSec) || 30).toFixed(1)}s`,
          characters: [],
          refinedCues,
          modelUsed: isWhisperStrictAlign ? "keyless-whisper-orthography" : "keyless-dialogue-align",
        };
      };

      if (strictGeminiAlign && !getGeminiApiKey()) {
        return res.status(400).json({
          error:
            "ម៉ូដែល Gemini សុទ្ធ ត្រូវការ GEMINI_API_KEY សម្រាប់សម្រួលសាច់រឿង — មិនប្តូរទៅ Whisper/Keyless ទេ។",
        });
      }

      if (
        isWhisperStrictAlign ||
        (!strictGeminiAlign &&
          (Boolean(useKeyless) ||
            !getGeminiApiKey() ||
            areAllGeminiStudioModelsCoolingDown()))
      ) {
        return res.json(await runKeylessAlign());
      }

      const alignSchema = {
        type: Type.OBJECT,
        properties: {
          plotSummary: { type: Type.STRING },
          toneAnalysis: { type: Type.STRING },
          characters: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                name: { type: Type.STRING },
                role: { type: Type.STRING },
                relationship: { type: Type.STRING },
                honorifics: { type: Type.STRING },
              },
              required: ["name", "role", "relationship", "honorifics"],
            },
          },
          refinedCues: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                id: { type: Type.STRING },
                refinedKhmerText: { type: Type.STRING },
                reason: { type: Type.STRING },
                suggestedEmotion: { type: Type.STRING },
              },
              required: ["id", "refinedKhmerText", "reason", "suggestedEmotion"],
            },
          },
        },
        required: ["plotSummary", "toneAnalysis", "characters", "refinedCues"],
      };

      const systemInstruction = isWhisperStrictAlign
        ? `You are a Royal Academy of Cambodia (Chuon Nath) Khmer orthography editor & faithful word-by-word translator (អ្នកត្រួតពិនិត្យអក្ខរាវិរុទ្ធ និងបកប្រែត្រឹមត្រូវតាមសំឡេងដើម កុំបន្ថែមពាក្យ).

TASK:
1. For EVERY cue id, ensure "refinedKhmerText" translates EVERY word of "chineseText" faithfully word-by-word matching the original spoken words WITHOUT adding extra filler words, explanations, slash alternatives ('បាទ/ចាស'), or royal/palace honorific substitutions ('ទូលបង្គំ'/'ខ្ញុំម្ចាស់').
2. Exact spoken examples: "是的" -> "បាទ", "我" -> "ខ្ញុំ", "你" -> "អ្នក", "不是" -> "មិនមែនទេ".
3. Enforce 100% standard Khmer orthography (អក្ខរាវិរុទ្ធ — សំឡេង/សម្រាប់/ឥឡូវ/អនុញ្ញាត/ឱ្យ/មិត្តភក្តិ/អរគុណ/កម្លាំង/តម្លៃ) with Pure Cambodian Khmer Unicode (U+1780–U+17FF) ONLY.`
        : `You are an elite Cambodian Khmer TV drama script doctor & dubbing adapter (អ្នកសម្រួលអត្ថបទរឿងភាគចិនឱ្យស៊ីនឹងសាច់រឿង).
${genreGuide}

TASK:
1. Read ALL timeline dialogue cues together (plus any video scene frames, episode title, and plot notes) from start to finish BEFORE editing any line.
2. Identify the real storyline conflict, who is speaking to whom, social rank, sarcasm/subtext, and emotional arc ("plotSummary", "toneAnalysis", "characters" with exact Khmer "honorifics").
3. For EVERY cue id in the input batch, rewrite "refinedKhmerText" so the Khmer dialogue fits the storyline naturally, fixes literal/robotic Chinese-to-Khmer phrasing, resolves dropped Chinese pronouns accurately, uses 100% consistent character honorifics (e.g., ព្រះអង្គ/ទូលបង្គំ, លោកគ្រូ/សិស្សប្អូន, បង/អូន/លោកប្រធាន), and matches dubbing length.
4. Pure Cambodian Khmer Unicode (U+1780–U+17FF) ONLY — NEVER Thai script or leftover Chinese characters.`;

      const safeFrames = Array.isArray(videoFrames) ? videoFrames.slice(0, 4) : [];
      const frameParts: Array<
        { text: string } | { inlineData: { mimeType: string; data: string } }
      > = [];
      for (const frame of safeFrames) {
        const base64 =
          typeof frame?.imageBase64 === "string"
            ? frame.imageBase64.replace(/^data:image\/[a-z+]+;base64,/i, "").trim()
            : "";
        if (base64.length > 32) {
          frameParts.push({
            text: `Video scene frame at ${Number(frame?.timeSec || 0).toFixed(1)}s:`,
          });
          frameParts.push({
            inlineData: {
              mimeType:
                typeof frame?.mimeType === "string" && frame.mimeType.startsWith("image/")
                  ? frame.mimeType
                  : "image/jpeg",
              data: base64,
            },
          });
        }
      }

      const firstBatch = compactCues.slice(0, 90);
      const runBatch = async (
        modelName: GeminiStudioModel,
        targetBatch: typeof compactCues,
        priorStory?: StoryContextInput | null
      ) =>
        callWithRetry(
          async () => {
            const ctxPrefix = priorStory
              ? buildStoryContextSummaryBlock(priorStory)
              : "";
            const parts = [
              ...(priorStory ? [] : frameParts),
              {
                text: JSON.stringify({
                  mediaTitle: cleanTitle,
                  dramaGenre: String(dramaGenre || "palace"),
                  durationSec: Number(durationSec) || 30,
                  extraPlotNotesOrScript: cleanNotes,
                  ...(ctxPrefix ? { establishedStoryContext: ctxPrefix } : {}),
                  timelineCues: targetBatch,
                }),
              },
            ];
            const response = await getAi().models.generateContent({
              model: modelName,
              contents: { parts },
              config: {
                httpOptions: { timeout: 60000 },
                systemInstruction,
                thinkingConfig: {
                  thinkingLevel: resolveSafeThinkingLevel(
                    modelName,
                    modelName === GEMINI_FLASH_LITE_MODEL
                      ? ThinkingLevel.MINIMAL
                      : ThinkingLevel.LOW
                  ),
                },
                responseMimeType: "application/json",
                responseSchema: alignSchema,
              },
            });
            return parseJsonObjectResilient<Record<string, unknown>>(response.text ?? "{}");
          },
          2,
          450,
          true
        );

      const firstOutcome = await executeWithModelAndKeylessFallback({
        primaryModel: GEMINI_HYDROGEN_MODEL,
        backupModel: GEMINI_FLASH_LITE_MODEL,
        tracker: geminiQuotaTracker,
        allowKeylessFallback: allowKeylessAlignFallback,
        invokeModel: (model) => runBatch(model, firstBatch, null),
        runKeylessFallback: allowKeylessAlignFallback ? () => runKeylessAlign() : undefined,
      });

      const firstRaw = firstOutcome.result;
      const normalizeRefinedList = (rawList: unknown) =>
        (Array.isArray(rawList) ? rawList : [])
          .map((rc) => {
            const obj = (rc && typeof rc === "object" ? rc : {}) as Record<string, unknown>;
            const id = String(obj.id || "").trim();
            const emo = String(obj.suggestedEmotion || "natural").trim();
            const rawKm = stripStrayThaiFromKhmer(String(obj.refinedKhmerText || "").trim());
            const km = isWhisperStrictAlign
              ? normalizeFaithfulKhmerTranslation(cueSourceById.get(id) || "", rawKm, "km")
              : polishKhmerDramaPhrasing(rawKm);
            return {
              id,
              refinedKhmerText: km,
              reason: String(obj.reason || "").trim(),
              suggestedEmotion: EMOTION_DIRECTIONS[emo] ? emo : "natural",
            };
          })
          .filter((rc) => rc.id && rc.refinedKhmerText);

      let allRefined = normalizeRefinedList(firstRaw.refinedCues);
      const rawChars = Array.isArray(firstRaw.characters) ? firstRaw.characters : [];
      const characters = rawChars
        .map((ch) => {
          const obj = (ch && typeof ch === "object" ? ch : {}) as Record<string, unknown>;
          return {
            name: String(obj.name || "").trim(),
            role: String(obj.role || "").trim(),
            relationship: String(obj.relationship || "").trim(),
            honorifics: String(obj.honorifics || "").trim(),
          };
        })
        .filter((ch) => ch.name);

      const establishedContext: StoryContextInput = {
        mediaTitle: cleanTitle,
        plotSummary: String(firstRaw.plotSummary || "").trim(),
        toneAnalysis: String(firstRaw.toneAnalysis || "").trim(),
        extraNotes: cleanNotes,
        characters,
      };

      // If episode has > 90 cues, align remaining chunks in context-carrying windows
      if (!firstOutcome.usedKeylessFallback && compactCues.length > 90) {
        const remainingBatches: Array<typeof compactCues> = [];
        for (let i = 90; i < compactCues.length; i += 80) {
          remainingBatches.push(compactCues.slice(i, i + 80));
        }
        for (const remBatch of remainingBatches) {
          try {
            const remOutcome = await executeWithModelAndKeylessFallback({
              primaryModel: GEMINI_HYDROGEN_MODEL,
              backupModel: GEMINI_FLASH_LITE_MODEL,
              tracker: geminiQuotaTracker,
              allowKeylessFallback: false,
              invokeModel: (model) => runBatch(model, remBatch, establishedContext),
            });
            allRefined = allRefined.concat(
              normalizeRefinedList(remOutcome.result.refinedCues)
            );
          } catch {
            // Keep existing translations for overflow batch if rate-limited
          }
        }
      }

      res.json({
        plotSummary: establishedContext.plotSummary || "",
        toneAnalysis: establishedContext.toneAnalysis || "",
        characters,
        refinedCues: allRefined,
        modelUsed: firstOutcome.modelUsed,
      });
    } catch (err) {
      const formatted = logApiRouteError("Align-story-translations error", err);
      res.status(formatted.statusCode).json({ error: formatted.message });
    }
  });

  // Analyze drama plot, character relationships, rewrite cues to fit storyline, and generate Khmer story recap narration
  app.post("/api/drama/analyze-story", async (req, res) => {
    try {
      const {
        cues = [],
        dramaGenre = "palace",
        extraNotes = "",
        videoFrames = [],
        durationSec = 30,
        mediaTitle = "",
        allowTranslation = true,
        modelProfile = "smart_auto",
      } = req.body ?? {};

      if (allowTranslation === false) {
        return res.status(403).json({
          error: "ផ្ទាំង «អត្ថបទខ្មែរ (អូស/បន្លាយ)» កំពុងបិទ (ហាមបកប្រែ) — សូមបើកឡើងវិញជាមុនសិន។",
        });
      }

      const validCues = Array.isArray(cues) ? cues : [];
      const cleanNotes = typeof extraNotes === "string" ? extraNotes.trim() : "";

      if (validCues.length === 0 && !cleanNotes) {
        return res.status(400).json({
          error: "សូមមានឃ្លាបកប្រែលើ Timeline ឬបញ្ចូលអត្ថបទសាច់រឿងជាមុនសិន។",
        });
      }

      const genreGuide = getDramaGenrePrompt(String(dramaGenre || "palace"));
      const totalDur = Math.max(5, Number(durationSec) || 30);

      const storyAnalysisSchema = {
        type: Type.OBJECT,
        properties: {
          plotSummary: {
            type: Type.STRING,
            description: "Concise Khmer summary of the plot, setting, and conflict.",
          },
          toneAnalysis: {
            type: Type.STRING,
            description: "Khmer description of emotional arc, tension, and speaking register.",
          },
          characters: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                name: { type: Type.STRING },
                role: { type: Type.STRING },
                relationship: { type: Type.STRING },
                honorifics: { type: Type.STRING },
              },
              required: ["name", "role", "relationship", "honorifics"],
            },
          },
          refinedCues: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                id: { type: Type.STRING },
                refinedKhmerText: { type: Type.STRING },
                reason: { type: Type.STRING },
                suggestedEmotion: { type: Type.STRING },
              },
              required: ["id", "refinedKhmerText", "reason", "suggestedEmotion"],
            },
          },
          narrationSegments: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                startSec: { type: Type.NUMBER },
                endSec: { type: Type.NUMBER },
                title: { type: Type.STRING },
                narrationKhmer: { type: Type.STRING },
                emotion: { type: Type.STRING },
              },
              required: ["startSec", "endSec", "title", "narrationKhmer", "emotion"],
            },
          },
          fullRecapScript: {
            type: Type.STRING,
            description: "Complete cohesive Khmer story recap narration ready to read aloud.",
          },
        },
        required: [
          "plotSummary",
          "toneAnalysis",
          "characters",
          "refinedCues",
          "narrationSegments",
          "fullRecapScript",
        ],
      };

      const systemInstruction = `You are an elite Cambodian Khmer drama script doctor, literary translator, and story-recap narrator (អ្នកវិភាគសាច់រឿង និងសម្រាយន័យរឿងភាគ).
Active Drama Genre Register:
${genreGuide}

Your mission has 4 synchronized parts (ALL text outputs MUST be in natural, idiomatic Cambodian Khmer):
1. Story & Tone Analysis:
   - Read all timeline cues (Chinese source + current Khmer), optional extra plot notes, and any attached video frames holistically to understand who is speaking to whom, social hierarchy, hidden tension, and plot progression.
   - Write "plotSummary" (3–5 rich sentences in Khmer) and "toneAnalysis" (2–3 sentences describing mood and register).
2. Character Relationship & Honorific Map ("characters"):
   - List key speakers/characters with their Khmer "role", "relationship" to others, and exact Khmer "honorifics" (ពាក្យគោរព/សព្វនាម ដូចជា ព្រះអង្គ/ទូលបង្គំ, លោកគ្រូ/សិស្សប្អូន, ឬ បង/អូន/លោកប្រធាន) matching the active genre.
3. Context-Aware Dialogue Adaptation ("refinedCues"):
   - For EVERY input cue id provided, rewrite/polish the Khmer dialogue ("refinedKhmerText") so it flows naturally with the storyline, fixes literal/robotic phrasing, uses consistent character honorifics, and matches spoken dubbing timing length.
   - Include a concise 1-sentence Khmer "reason" explaining how the meaning was adapted to fit the plot, plus "suggestedEmotion" (one of: natural, happy_laugh, comedic_funny, stern_firm, sad_tearful, crying_sobbing, angry_intense, surprised_gasp, whisper_secret, empathetic_comfort).
4. Story Recap Narration ("narrationSegments" & "fullRecapScript"):
   - Create 3 to 8 chronological "narrationSegments" spanning 0 to ${totalDur.toFixed(1)}s that explain and narrate the story smoothly in Khmer ("សម្រាយសាច់រឿង") so a viewer understands every twist and emotion, matching the active genre register.
   - Combine them into a cohesive, engaging "fullRecapScript" ready for voiceover reading.`;

      const compactCues = validCues.slice(0, 140).map((c: Record<string, unknown>) => ({
        id: String(c.id || ""),
        startSec: Number(c.startSec) || 0,
        endSec: Number(c.endSec) || 0,
        speakerName: String(c.speakerName || ""),
        speakerGender: String(c.speakerGender || "female"),
        speakerAgeGroup: String(c.speakerAgeGroup || "adult"),
        emotion: String(c.emotion || "natural"),
        chineseText: String(c.chineseText || ""),
        khmerText: String(c.khmerText || ""),
      }));

      const parts: Array<
        | { text: string }
        | { inlineData: { mimeType: string; data: string } }
      > = [];

      const safeFrames = Array.isArray(videoFrames) ? videoFrames.slice(0, 4) : [];
      for (const frame of safeFrames) {
        const base64 =
          typeof frame?.imageBase64 === "string"
            ? frame.imageBase64.replace(/^data:image\/[a-z+]+;base64,/i, "").trim()
            : "";
        if (base64.length > 32) {
          parts.push({
            text: `Video scene frame at ${Number(frame?.timeSec || 0).toFixed(1)}s:`,
          });
          parts.push({
            inlineData: {
              mimeType:
                typeof frame?.mimeType === "string" && frame.mimeType.startsWith("image/")
                  ? frame.mimeType
                  : "image/jpeg",
              data: base64,
            },
          });
        }
      }

      parts.push({
        text: JSON.stringify({
          mediaTitle: typeof mediaTitle === "string" ? mediaTitle : "",
          dramaGenre: String(dramaGenre || "palace"),
          durationSec: totalDur,
          extraPlotNotesOrScript: cleanNotes,
          timelineCues: compactCues,
        }),
      });

      const runAnalysis = async (modelName: GeminiStudioModel) =>
        callWithRetry(
          async () => {
            const response = await getAi().models.generateContent({
              model: modelName,
              contents: { parts },
              config: {
                httpOptions: { timeout: 75000 },
                systemInstruction,
                thinkingConfig: {
                  thinkingLevel: resolveSafeThinkingLevel(
                    modelName,
                    modelName === GEMINI_FLASH_LITE_MODEL
                      ? ThinkingLevel.MINIMAL
                      : ThinkingLevel.MEDIUM
                  ),
                },
                responseMimeType: "application/json",
                responseSchema: storyAnalysisSchema,
              },
            });
            return parseJsonObjectResilient<Record<string, unknown>>(response.text ?? "{}");
          },
          2,
          500,
          true
        );

      const buildKeylessStoryFallback = async (): Promise<Record<string, unknown>> => {
        const speakerMap = new Map<
          string,
          { name: string; gender: string; ageGroup: string; count: number }
        >();
        const needTranslate: Array<{ id: string; text: string }> = [];
        for (const c of compactCues) {
          const sp = c.speakerName.trim() || "តួអង្គ";
          const existing = speakerMap.get(sp);
          if (existing) {
            existing.count++;
          } else {
            speakerMap.set(sp, {
              name: sp,
              gender: c.speakerGender,
              ageGroup: c.speakerAgeGroup,
              count: 1,
            });
          }
          if (!c.khmerText.trim() && c.chineseText.trim()) {
            needTranslate.push({ id: c.id, text: c.chineseText });
          }
        }

        const translatedMap =
          needTranslate.length > 0
            ? await translateLinesKeylessBatch(needTranslate, "auto", "km")
            : new Map<string, string>();

        const honorificLabel = (ageGroup: string, gender: string) => {
          if (dramaGenre === "palace") {
            return gender === "male" ? "ព្រះអង្គ / ទូលបង្គំ" : "ម្ចាស់ក្សត្រី / អូន";
          }
          if (dramaGenre === "wuxia") {
            return gender === "male" ? "លោកគ្រូ / សិស្សប្អូន" : "សិស្សប្អូនស្រី / នាង";
          }
          if (ageGroup === "senior") return gender === "male" ? "លោកតា" : "លោកយាយ";
          return gender === "male" ? "បង / លោក" : "អូន / នាង";
        };

        const charactersList = Array.from(speakerMap.values()).map((sp) => ({
          name: sp.name,
          role: sp.count > 2 ? "តួអង្គសំខាន់ក្នុងឈុត" : "តួអង្គក្នុងឈុត",
          relationship: `សន្ទនាក្នុងរឿង (${sp.count} ឃ្លា)`,
          honorifics: honorificLabel(sp.ageGroup, sp.gender),
        }));

        const refined = compactCues
          .map((c) => {
            const rawKm = c.khmerText.trim() || translatedMap.get(c.id) || "";
            const cleanKm = stripStrayThaiFromKhmer(rawKm).trim();
            if (!cleanKm) return null;
            return {
              id: c.id,
              refinedKhmerText: cleanKm,
              reason: "បង្ហាញឃ្លាសម្រាយខ្មែរតាមលំដាប់ឈុត (Keyless)",
              suggestedEmotion: EMOTION_DIRECTIONS[c.emotion] ? c.emotion : "natural",
            };
          })
          .filter((item): item is NonNullable<typeof item> => item !== null);

        const groupSize = Math.max(1, Math.ceil(refined.length / 4));
        const segments: Array<{
          startSec: number;
          endSec: number;
          title: string;
          narrationKhmer: string;
          emotion: string;
        }> = [];

        for (let i = 0; i < compactCues.length; i += groupSize) {
          const slice = compactCues.slice(i, i + groupSize);
          const startSec = slice[0]?.startSec ?? 0;
          const endSec = Math.max(startSec + 1, slice[slice.length - 1]?.endSec ?? startSec + 3);
          const linesText = slice
            .map((c) => {
              const km = stripStrayThaiFromKhmer(
                c.khmerText.trim() || translatedMap.get(c.id) || c.chineseText
              ).trim();
              if (!km) return "";
              return c.speakerName ? `${c.speakerName} និយាយថា៖ «${km}»` : km;
            })
            .filter(Boolean)
            .join(" ");
          if (linesText) {
            segments.push({
              startSec,
              endSec,
              title: `ឈុតទី ${segments.length + 1}`,
              narrationKhmer: linesText,
              emotion: "natural",
            });
          }
        }

        if (segments.length === 0 && cleanNotes) {
          const noteKm = stripStrayThaiFromKhmer(
            await translateSingleKeyless(cleanNotes.slice(0, 600), "auto", "km")
          );
          segments.push({
            startSec: 0,
            endSec: totalDur,
            title: "សេចក្តីសង្ខេបសាច់រឿង",
            narrationKhmer: noteKm || cleanNotes,
            emotion: "natural",
          });
        }

        const fullScript = segments.map((s) => s.narrationKhmer).join("\n\n");
        return {
          plotSummary:
            segments[0]?.narrationKhmer ||
            `សង្ខេបសាច់រឿងចំនួន ${compactCues.length} ឃ្លា (${dramaGenre})`,
          toneAnalysis: `លំដាប់សន្ទនាសាច់រឿងតាមឈុត (${compactCues.length} ឃ្លា, រយៈពេល ${totalDur.toFixed(1)} វិនាទី)`,
          characters: charactersList,
          refinedCues: refined,
          narrationSegments: segments,
          fullRecapScript: fullScript,
        };
      };

      const strictGeminiStory = isPureGeminiProfile(modelProfile);
      const strictNonGeminiStory =
        isPureWhisperProfile(modelProfile) || isGoogleVoiceTypingProfile(modelProfile);
      const allowKeylessStoryFallback = shouldAllowKeylessFallbackForProfile(modelProfile);

      if (strictGeminiStory && !getGeminiApiKey()) {
        return res.status(400).json({
          error:
            "ម៉ូដែល Gemini សុទ្ធ ត្រូវការ GEMINI_API_KEY សម្រាប់វិភាគសាច់រឿង — មិនប្តូរទៅ Keyless ទេ។",
        });
      }

      const analysisOutcome = strictNonGeminiStory
        ? {
            result: await buildKeylessStoryFallback(),
            modelUsed: "keyless-whisper-story",
            usedKeylessFallback: true,
          }
        : !getGeminiApiKey()
        ? {
            result: await buildKeylessStoryFallback(),
            modelUsed: "keyless-story-fallback",
            usedKeylessFallback: true,
          }
        : await executeWithModelAndKeylessFallback({
            primaryModel: GEMINI_HYDROGEN_MODEL,
            backupModel: GEMINI_FLASH_LITE_MODEL,
            tracker: geminiQuotaTracker,
            allowKeylessFallback: allowKeylessStoryFallback,
            invokeModel: (model) => runAnalysis(model),
            runKeylessFallback: allowKeylessStoryFallback
              ? () => buildKeylessStoryFallback()
              : undefined,
            onSwitchModel: (fromModel, toModel) => {
              console.warn(`Switching analyze-story from ${fromModel} to ${toModel}`);
            },
            onFallbackKeyless: (lastModel, err) => {
              console.warn(
                `Switching analyze-story from ${lastModel} to Keyless fallback:`,
                parseFriendlyApiError(err).message
              );
            },
          });
      const rawResult = analysisOutcome.result;
      const modelUsed = analysisOutcome.modelUsed;

      const rawChars = Array.isArray(rawResult.characters) ? rawResult.characters : [];
      const characters = rawChars
        .map((ch) => {
          const obj = (ch && typeof ch === "object" ? ch : {}) as Record<string, unknown>;
          return {
            name: String(obj.name || "").trim(),
            role: String(obj.role || "").trim(),
            relationship: String(obj.relationship || "").trim(),
            honorifics: String(obj.honorifics || "").trim(),
          };
        })
        .filter((ch) => ch.name);

      const rawRefined = Array.isArray(rawResult.refinedCues) ? rawResult.refinedCues : [];
      const refinedCues = rawRefined
        .map((rc) => {
          const obj = (rc && typeof rc === "object" ? rc : {}) as Record<string, unknown>;
          const emo = String(obj.suggestedEmotion || "natural").trim();
          const cleanKm = polishKhmerDramaPhrasing(
            stripStrayThaiFromKhmer(String(obj.refinedKhmerText || "").trim())
          );
          return {
            id: String(obj.id || "").trim(),
            refinedKhmerText: cleanKm,
            reason: String(obj.reason || "").trim(),
            suggestedEmotion: EMOTION_DIRECTIONS[emo] ? emo : "natural",
          };
        })
        .filter((rc) => rc.id && rc.refinedKhmerText);

      const rawSegments = Array.isArray(rawResult.narrationSegments)
        ? rawResult.narrationSegments
        : [];
      const narrationSegments = rawSegments
        .map((seg, idx) => {
          const obj = (seg && typeof seg === "object" ? seg : {}) as Record<string, unknown>;
          const emo = String(obj.emotion || "natural").trim();
          const s = Math.max(0, Math.min(totalDur - 0.5, Number(obj.startSec) || idx * 4));
          const e = Math.max(
            s + 0.8,
            Math.min(totalDur, Number(obj.endSec) || s + 4)
          );
          return {
            startSec: Number(s.toFixed(2)),
            endSec: Number(e.toFixed(2)),
            title: String(obj.title || `ផ្នែកទី ${idx + 1}`).trim(),
            narrationKhmer: String(obj.narrationKhmer || "").trim(),
            emotion: EMOTION_DIRECTIONS[emo] ? emo : "natural",
          };
        })
        .filter((seg) => seg.narrationKhmer);

      const fullRecapScript =
        String(rawResult.fullRecapScript || "").trim() ||
        narrationSegments.map((s) => s.narrationKhmer).join("\n\n");

      res.json({
        plotSummary: String(rawResult.plotSummary || "").trim(),
        toneAnalysis: String(rawResult.toneAnalysis || "").trim(),
        characters,
        refinedCues,
        narrationSegments,
        fullRecapScript,
        modelUsed,
      });
    } catch (err) {
      const formatted = logApiRouteError("Analyze-story error", err);
      res.status(formatted.statusCode).json({ error: formatted.message });
    }
  });

  // Pre-warm and upload character reference samples in parallel before batch synthesis
  app.post("/api/dub/warmup", async (req, res) => {
    try {
      const sampleUrls: string[] = Array.isArray(req.body?.sampleUrls)
        ? req.body.sampleUrls
        : [];
      const unique = Array.from(
        new Set(sampleUrls.filter((u): u is string => typeof u === "string" && u.length > 0))
      );

      await Promise.all(
        unique.map(async (sampleUrl) => {
          const cleanUrl = sampleUrl.split("?")[0];
          let localPath: string | undefined;
          if (cleanUrl.includes("/assets/custom-voices/")) {
            localPath = resolveCustomVoicePath(cleanUrl);
          } else if (cleanUrl.includes("/assets/samples/")) {
            localPath = await ensureApsaraAssetCached(cacheDir, "samples", path.basename(cleanUrl));
          } else if (cleanUrl.includes("/assets/aistudio/")) {
            localPath = await ensureApsaraAssetCached(cacheDir, "aistudio", path.basename(cleanUrl));
          }
          if (localPath) {
            await uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, localPath);
          }
        })
      );
      res.json({ warmed: unique.length });
    } catch {
      res.json({ warmed: 0 });
    }
  });

  const resolveApsaraRefAudio = async (sampleUrl?: string): Promise<string | undefined> => {
    if (!sampleUrl || typeof sampleUrl !== "string") return undefined;
    const cleanUrl = sampleUrl.split("?")[0];
    if (cleanUrl.includes("/assets/custom-voices/")) {
      return resolveCustomVoicePath(cleanUrl);
    }
    if (cleanUrl.includes("/assets/samples/")) {
      return ensureApsaraAssetCached(cacheDir, "samples", path.basename(cleanUrl));
    }
    if (
      cleanUrl.includes("/assets/aistudio/") ||
      cleanUrl.includes("/assets/cache/aistudio/")
    ) {
      return ensureApsaraAssetCached(cacheDir, "aistudio", path.basename(cleanUrl));
    }
    return undefined;
  };

  interface SynthesizeCueInput {
    text?: string;
    voiceName?: string;
    sampleUrl?: string;
    refText?: string;
    gender?: string;
    ageGroup?: string;
    ageYears?: number;
    emotion?: string;
    breathLevel?: string;
    preset?: string;
    style?: string;
    persona?: string;
    engine?: string;
    neuralGenderMode?: string;
    neuralSteadyStyle?: boolean;
    localServerUrl?: string;
    voxCpm2Model?: string;
    listenModelProfile?: string;
    geminiTtsModel?: string;
  }

  const synthesizeSingleCueOnServer = async (params: SynthesizeCueInput) => {
    const {
      text,
      voiceName = "Sota",
      sampleUrl = "",
      refText = "",
      gender = "female",
      ageGroup,
      ageYears,
      emotion = "natural",
      breathLevel = "natural",
      preset = "storyteller",
      style = "",
      persona = "",
      engine = "auto",
      neuralGenderMode = "mixed",
      neuralSteadyStyle = true,
      localServerUrl,
      voxCpm2Model,
      listenModelProfile,
      geminiTtsModel,
      targetPitchHz,
    } = params as SynthesizeCueInput & { targetPitchHz?: number };

    const rawInputText = String(text || "").trim();
    const cleanText = sanitizeTextForSpeech(rawInputText);
    if (!cleanText || !/[\p{L}\p{N}]/u.test(cleanText)) {
      const silentBuf = createSilent48kWav(0.45);
      return {
        audioBase64: silentBuf.toString("base64"),
        mimeType: "audio/wav",
        durationSec: 0.45,
        engineUsed: "apsaravox-23-pause",
        voiceName,
      };
    }

    const neuralOverride = resolveServerNeuralVoiceOverride({
      engine: String(engine),
      neuralGenderMode,
      neuralSteadyStyle,
      voiceName: String(voiceName),
      gender: String(gender),
      targetPitchHz: typeof targetPitchHz === "number" ? targetPitchHz : undefined,
      emotion,
      breathLevel,
      preset,
      ageGroup,
      ageYears: typeof ageYears === "number" ? ageYears : undefined,
    });
    const effectiveVoiceName = neuralOverride.voiceName;
    const effectiveGender = neuralOverride.gender;
    const effectiveTargetPitchHz = neuralOverride.targetPitchHz;

    const validLocalUrl = resolveVoxCpm2LocalBridgeUrl(localServerUrl || APSARAVOX_LOCAL_URL);
    const isExclusiveVoxCpm2Khmer = engine === "auto" || engine === "voxcpm2";
    const selectedModel: VoxCpm2ModelId = VOXCPM2_KHMER_HF_REPO_ID;

    const cacheKey = JSON.stringify([
      "v7-voxcpm2-khmer-only",
      rawInputText,
      effectiveVoiceName,
      sampleUrl,
      effectiveGender,
      neuralOverride.ageGroup || "",
      neuralOverride.ageYears || "",
      neuralOverride.emotion,
      neuralOverride.breathLevel,
      neuralOverride.preset,
      style || "",
      persona || "",
      engine,
      engine === "edge" ? neuralOverride.mode : "",
      engine === "edge" ? neuralOverride.steadyStyle : "",
      validLocalUrl,
      isExclusiveVoxCpm2Khmer ? selectedModel : "",
      engine === "gemini-tts" ? String(listenModelProfile || "smart_auto") : "",
      engine === "gemini-tts" ? String(geminiTtsModel || "auto") : "",
      effectiveTargetPitchHz || "",
    ]);
    const cached = dubSynthCache.get(cacheKey);
    if (
      cached &&
      cached.engineUsed !== "apsaravox-23-pause" &&
      cached.durationSec >= 0.08 &&
      cached.audioBase64.length >= 240
    ) {
      return {
        audioBase64: cached.audioBase64,
        mimeType: "audio/wav",
        durationSec: cached.durationSec,
        engineUsed: `${cached.engineUsed}-cached`,
        voiceName,
      };
    }

    const controlInstruction = buildControlInstruction({
      style,
      persona,
      emotion,
      breathLevel,
      ageGroup,
      ageYears,
      gender,
    });

    let wavBuffer: Buffer | null = null;
    let engineUsed = isExclusiveVoxCpm2Khmer
      ? "apsaravox-23-voxcpm2-khmer"
      : "apsaravox-neural-km";
    let fallbackReason: string | undefined;

    if (isExclusiveVoxCpm2Khmer) {
      // Exclusive ApsaraVox 23 × VoxCPM2-khmer pipeline (auto-connected to http://127.0.0.1:8765)
      const syncStatus = await syncVoxCpm2KhmerRepo(false, validLocalUrl);
      const resolvedStyle = resolveVoxCpm2StyleParams(
        syncStatus.presets,
        preset,
        style,
        undefined,
        undefined
      );
      const effectiveControl = [resolvedStyle.style, controlInstruction]
        .filter(Boolean)
        .join(". ");
      const refAbsPath = await resolveApsaraRefAudio(sampleUrl).catch(() => undefined);
      const sentencePauseMs = syncStatus.scriptMeta.sentencePauseMs || 180;
      const chunks = splitKhmerSentences(
        cleanText,
        syncStatus.scriptMeta.maxChars || 180
      );

      const khmerModelCheck = inspectLocalVoxCpm2KhmerModel();
      const effectiveLocalModelPath = khmerModelCheck.ready
        ? VOXCPM2_KHMER_LOCAL_MODEL_DIR
        : undefined;

      // Tier 1: Auto-connected Local VoxCPM2-khmer Bridge (http://127.0.0.1:8765)
      if (!wavBuffer && validLocalUrl) {
        try {
          const chunkWavs: Buffer[] = [];
          for (const chunkText of chunks) {
            const w = await callLocalVoxCpmServer({
              localUrl: validLocalUrl,
              text: chunkText,
              voiceName,
              preset,
              style: effectiveControl,
              cfgValue: resolvedStyle.cfgValue,
              inferenceTimesteps: resolvedStyle.inferenceTimesteps,
              modelId: VOXCPM2_KHMER_HF_REPO_ID,
              localModelPath: effectiveLocalModelPath,
              refAbsPath,
              refText,
            });
            chunkWavs.push(w);
          }
          const combinedLocal = concatenateWavBuffersWithPause(chunkWavs, sentencePauseMs);
          if (hasAudibleWavSignal(combinedLocal)) {
            wavBuffer = combinedLocal;
            engineUsed = "apsaravox-23-voxcpm2-khmer-local";
          } else {
            fallbackReason = `Local VoxCPM2-khmer (${validLocalUrl}) returned silent audio.`;
          }
        } catch (localErr) {
          fallbackReason = localErr instanceof Error ? localErr.message : String(localErr);
        }
      }

      // Tier 2: Local Python scripts/khmer_tts.py runtime using ravuthz/VoxCPM2-khmer
      if (!wavBuffer && syncStatus.localPythonReady && syncStatus.localPythonPath) {
        try {
          const pyWav = await callLocalKhmerTtsPython({
            pythonPath: syncStatus.localPythonPath,
            text: cleanText,
            modelId: effectiveLocalModelPath || VOXCPM2_KHMER_HF_REPO_ID,
            preset,
            style: effectiveControl,
            refAbsPath,
            refText,
            cfgValue: resolvedStyle.cfgValue,
            inferenceTimesteps: resolvedStyle.inferenceTimesteps,
            sentencePauseMs,
          });
          if (hasAudibleWavSignal(pyWav)) {
            wavBuffer = pyWav;
            engineUsed = "apsaravox-23-voxcpm2-khmer-python";
          }
        } catch (pyErr) {
          fallbackReason = pyErr instanceof Error ? pyErr.message : String(pyErr);
        }
      }

      // Tier 3: Remote VoxCPM2-khmer Space (ravuthz-voxcpm-km.hf.space) — VoxCPM2-khmer ONLY
      if (!wavBuffer) {
        if (Date.now() < voxCpmZeroGpuCooldownUntil) {
          throw Object.assign(
            new Error(
              `VoxCPM2-khmer (${validLocalUrl} ឬ ravuthz-voxcpm-km.hf.space) កំពុងសម្រាកកូតា ZeroGPU — សូមបើក Server ${validLocalUrl} ដើម្បីដំណើរការដោយគ្មានដែនកំណត់។`
            ),
            { statusCode: 503 }
          );
        }
        try {
          const chunkWavs: Buffer[] = [];
          for (const chunkText of chunks) {
            const w = await callVoxCpm2KhmerSpace({
              text: chunkText,
              refAbsPath,
              refText,
              cfgValue: resolvedStyle.cfgValue,
              inferenceTimesteps: resolvedStyle.inferenceTimesteps,
            });
            chunkWavs.push(w);
          }
          const combinedSpace = concatenateWavBuffersWithPause(chunkWavs, sentencePauseMs);
          if (hasAudibleWavSignal(combinedSpace)) {
            wavBuffer = combinedSpace;
            engineUsed = "apsaravox-23-voxcpm2-khmer";
          }
        } catch (kmErr) {
          if (isZeroGpuQuotaError(kmErr)) {
            voxCpmZeroGpuCooldownUntil = Date.now() + 10 * 60 * 1000;
          } else if (isBackendBusyError(kmErr)) {
            voxCpmBusyCooldownUntil = Date.now() + 45 * 1000;
          }
          fallbackReason = kmErr instanceof Error ? kmErr.message : String(kmErr);
        }
      }

      if (!wavBuffer) {
        throw Object.assign(
          new Error(
            `មិនអាចភ្ជាប់ VoxCPM2-khmer តែមួយគត់ (${validLocalUrl} ឬ ravuthz-voxcpm-km.hf.space) បានទេ៖ ${
              fallbackReason || "សូមបើក Server http://127.0.0.1:8765"
            }`
          ),
          { statusCode: 503 }
        );
      }
    } else if (engine === "gemini-tts") {
      if (!getGeminiApiKey()) {
        fallbackReason = MISSING_GEMINI_KEY_ERROR;
      } else if (Date.now() < geminiTtsCooldownUntil) {
        fallbackReason =
          "Gemini TTS កំពុងសម្រាកកូតាបណ្តោះអាសន្ន — ប្តូរទៅ ApsaraVox 23 ដោយស្វ័យប្រវត្តិ។";
      } else {
        try {
          const hasBuiltInProfile = Boolean(lookupBuiltinApsara23Profile(voiceName));
          const refAbsForProfile =
            !hasBuiltInProfile && sampleUrl
              ? await resolveApsaraRefAudio(sampleUrl).catch(() => undefined)
              : undefined;
          const targetProfile = await resolveTargetVoiceAcousticProfile({
            voiceName,
            gender,
            sampleAbsPath: refAbsForProfile,
          });
          const geminiRes = await synthesizeWithGeminiTtsDetailed({
            text: rawInputText,
            gender,
            ageGroup,
            ageYears: typeof ageYears === "number" ? ageYears : undefined,
            emotion,
            breathLevel,
            preset,
            style,
            persona,
            targetProfile,
            targetPitchHz: typeof targetPitchHz === "number" ? targetPitchHz : undefined,
            geminiTtsModel,
            listenModelProfile,
            strictGemini: false,
          });
          wavBuffer = geminiRes.wavBuffer;
          engineUsed = `gemini-tts:${geminiRes.modelUsed}`;
        } catch (geminiErr) {
          if (!shouldFallbackFromGeminiTtsError(geminiErr)) {
            throw geminiErr;
          }
          if (
            isAuthKeyError(geminiErr) ||
            isProjectTierUnavailableError(geminiErr) ||
            isDailyQuotaError(geminiErr)
          ) {
            geminiTtsCooldownUntil = Date.now() + 15 * 60 * 1000;
          }
          fallbackReason = parseFriendlyApiError(geminiErr).message;
        }
      }
    }

    if (!wavBuffer) {
      const hasBuiltInProfile = Boolean(lookupBuiltinApsara23Profile(effectiveVoiceName));
      const refAbsForProfile =
        !hasBuiltInProfile && sampleUrl && !neuralOverride.forcedGender
          ? await resolveApsaraRefAudio(sampleUrl).catch(() => undefined)
          : undefined;
      let targetProfile = await resolveTargetVoiceAcousticProfile({
        voiceName: effectiveVoiceName,
        gender: effectiveGender,
        sampleAbsPath: refAbsForProfile,
      });
      if (
        neuralOverride.forcedGender &&
        targetProfile.gender !== neuralOverride.forcedGender
      ) {
        targetProfile =
          neuralOverride.forcedGender === "male"
            ? APSARA_23_ACOUSTIC_PROFILES.Arun
            : APSARA_23_ACOUSTIC_PROFILES.Maly;
      }
      wavBuffer = await synthesizeWithEdgeKhmerTts({
        text: rawInputText,
        gender: effectiveGender,
        ageGroup: neuralOverride.ageGroup,
        ageYears: neuralOverride.ageYears,
        voiceName: effectiveVoiceName,
        emotion: neuralOverride.emotion,
        breathLevel: neuralOverride.breathLevel,
        preset: neuralOverride.preset,
        style,
        persona,
        targetPitchHz: effectiveTargetPitchHz,
        targetProfile,
        steadyStyle: neuralOverride.steadyStyle,
      });
      engineUsed =
        engine === "auto" || engine === "gemini-tts"
          ? "apsaravox-23-human"
          : "apsaravox-neural-km";
    }

    wavBuffer = trimWavLeadingTrailingSilence(wavBuffer);
    wavBuffer = normalizeWavVoiceClarity(wavBuffer);
    if (!hasAudibleWavSignal(wavBuffer)) {
      throw new Error("Synthesized audio had no audible speech energy.");
    }
    const durationSec = getWavDurationSec(wavBuffer);
    const audioBase64 = wavBuffer.toString("base64");
    setDubCache(cacheKey, { audioBase64, durationSec, engineUsed });

    return {
      audioBase64,
      mimeType: "audio/wav",
      durationSec,
      engineUsed,
      voiceName: effectiveVoiceName,
      fallbackReason,
    };
  };

  // Lightning SSE Batch Synthesis: single request, deduped jobs, 8x server workers for ApsaraVox 23, live streaming cues
  app.post("/api/dub/synthesize-batch-stream", async (req, res) => {
    let clientClosed = false;
    res.on("close", () => {
      if (!res.writableEnded) clientClosed = true;
    });

    try {
      const {
        jobs,
        engine = "auto",
        neuralGenderMode = "mixed",
        neuralSteadyStyle = true,
        localServerUrl = "",
        voxCpm2Model = "",
        listenModelProfile = "",
        geminiTtsModel = "",
      } = req.body ?? {};
      if (!Array.isArray(jobs) || jobs.length === 0) {
        return res.status(400).json({ error: "At least one synthesis job is required." });
      }

      res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-transform");
      res.setHeader("Connection", "keep-alive");
      res.setHeader("X-Accel-Buffering", "no");
      res.flushHeaders?.();

      const writeSse = (event: string, data: unknown) => {
        if (res.writableEnded || clientClosed) return;
        res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      };

      // Pre-warm ravuthz/VoxCPM2-khmer Space only when local http://127.0.0.1:8765 bridge is not reachable
      if (engine === "voxcpm2" || engine === "auto") {
        const effectiveBridge = resolveVoxCpm2LocalBridgeUrl(
          localServerUrl || APSARAVOX_LOCAL_URL
        );
        const bridgeUp = await checkLocalBridgeReachable(effectiveBridge);
        if (!bridgeUp) {
          const uniqueSampleUrls = Array.from(
            new Set(
              jobs
                .map((j: { sampleUrl?: unknown }) =>
                  typeof j?.sampleUrl === "string" ? j.sampleUrl : ""
                )
                .filter(Boolean)
            )
          );
          void Promise.allSettled(
            uniqueSampleUrls.map(async (u) => {
              const localPath = await resolveApsaraRefAudio(u);
              if (localPath) {
                await uploadAudioToGradioSpace(VOXCPM_KHMER_SPACE_URL, localPath);
              }
            })
          );
        }
      }

      const dedupInflight = new Map<
        string,
        Promise<Awaited<ReturnType<typeof synthesizeSingleCueOnServer>>>
      >();
      let succeeded = 0;
      let clonedCount = 0;
      let nextIdx = 0;
      const batchSteady = normalizeNeuralSteadyStyle(neuralSteadyStyle);
      const concurrency =
        engine === "voxcpm2" || engine === "auto" || (engine === "edge" && batchSteady)
          ? 1
          : engine === "edge"
          ? Math.min(2, jobs.length)
          : engine === "gemini-tts"
          ? Math.min(4, jobs.length)
          : Math.min(12, jobs.length);

      const worker = async () => {
        while (!clientClosed) {
          const idx = nextIdx++;
          if (idx >= jobs.length) break;
          const job = jobs[idx] as (SynthesizeCueInput & { id?: string; targetPitchHz?: number }) | undefined;
          const cueId = String(job?.id || `job_${idx}`);
          const jobEngine = String(job?.engine || engine || "auto");
          const effectiveNeuralGenderMode = normalizeNeuralVoiceGenderMode(
            job?.neuralGenderMode ?? neuralGenderMode
          );
          const effectiveNeuralSteadyStyle = normalizeNeuralSteadyStyle(
            job?.neuralSteadyStyle ?? neuralSteadyStyle
          );
          const effectiveLocalServerUrl = String(job?.localServerUrl || localServerUrl || "");
          const effectiveVoxCpm2Model = String(job?.voxCpm2Model || voxCpm2Model || "");
          const effectiveListenProfile = String(
            job?.listenModelProfile || listenModelProfile || ""
          );
          const effectiveGeminiTtsModel = String(
            job?.geminiTtsModel || geminiTtsModel || ""
          );
          const sig = JSON.stringify([
            "v6-neural-steady",
            String(job?.text || "").trim(),
            job?.voiceName || "",
            job?.sampleUrl || "",
            job?.gender || "",
            job?.ageGroup || "",
            job?.ageYears || "",
            job?.emotion || "natural",
            job?.breathLevel || "natural",
            job?.preset || "storyteller",
            jobEngine,
            jobEngine === "edge" ? effectiveNeuralGenderMode : "",
            jobEngine === "edge" ? effectiveNeuralSteadyStyle : "",
            job?.targetPitchHz || "",
            job?.style || "",
            job?.persona || "",
            effectiveLocalServerUrl,
            effectiveVoxCpm2Model,
            jobEngine === "gemini-tts" ? effectiveListenProfile : "",
            jobEngine === "gemini-tts" ? effectiveGeminiTtsModel : "",
          ]);

          try {
            let taskPromise = dedupInflight.get(sig);
            if (!taskPromise) {
              taskPromise = synthesizeSingleCueOnServer({
                ...job,
                text: String(job?.text || ""),
                engine: jobEngine,
                neuralGenderMode: effectiveNeuralGenderMode,
                neuralSteadyStyle: effectiveNeuralSteadyStyle,
                localServerUrl: effectiveLocalServerUrl || undefined,
                voxCpm2Model: effectiveVoxCpm2Model || undefined,
                listenModelProfile: effectiveListenProfile || undefined,
                geminiTtsModel: effectiveGeminiTtsModel || undefined,
              }).catch((err) => {
                dedupInflight.delete(sig);
                throw err;
              });
              dedupInflight.set(sig, taskPromise);
            }
            const result = await taskPromise;
            if (clientClosed) break;
            succeeded++;
            if (String(result.engineUsed || "").includes("voxcpm2")) {
              clonedCount++;
            }
            writeSse("cue", {
              id: cueId,
              ...result,
            });
          } catch (jobErr) {
            if (clientClosed) break;
            const formatted = parseFriendlyApiError(jobErr);
            writeSse("cue_error", {
              id: cueId,
              error: formatted.message,
            });
          }
        }
      };

      await Promise.all(Array.from({ length: concurrency }, () => worker()));
      writeSse("done", { succeeded, total: jobs.length, clonedCount });
      if (!res.writableEnded) res.end();
    } catch (err) {
      if (clientClosed) {
        if (!res.writableEnded) res.end();
        return;
      }
      console.error("Dub synthesize batch stream error:", err);
      const formatted = parseFriendlyApiError(err);
      if (!res.headersSent) {
        res.status(formatted.statusCode).json({ error: formatted.message });
      } else if (!res.writableEnded) {
        res.write(
          `event: error\ndata: ${JSON.stringify({ error: formatted.message })}\n\n`
        );
        res.end();
      }
    }
  });

  // Synthesize Khmer dubbing audio via ApsaraVox engines (ApsaraVox 23 fast parallel + VoxCPM2 + Neural Khmer)
  app.post("/api/dub/synthesize", async (req, res) => {
    try {
      const rawText = String(req.body?.text || "").trim();
      if (!rawText) {
        return res.status(400).json({ error: "Khmer text cannot be empty." });
      }
      const result = await synthesizeSingleCueOnServer(req.body ?? {});
      res.json(result);
    } catch (err) {
      const explicitCode = (err as { statusCode?: number })?.statusCode;
      const formatted = parseFriendlyApiError(err);
      const status = explicitCode || formatted.statusCode;
      if (status === 400 || status === 403 || status === 429 || status === 503) {
        console.warn("Dub synthesize notice:", formatted.message);
      } else {
        console.error("Dub synthesize error:", err);
      }
      res.status(status).json({ error: formatted.message });
    }
  });

  // Export timeline-aligned master 48kHz WAV or 320kbps MP3 dubbing track via ffmpeg
  app.post("/api/dub/export-wav", async (req, res) => {
    const tmpDir = createManagedTempDir("apsaradub-export-");
    try {
      const {
        segments,
        totalDurationSec = 30,
        format = "wav",
        filename,
        dubVolume = 1.0,
      } = req.body ?? {};
      if (!Array.isArray(segments) || segments.length === 0) {
        return res.status(400).json({ error: "No dubbed audio segments to export." });
      }

      const targetFormat: "wav" | "mp3" =
        String(format).toLowerCase() === "mp3" ? "mp3" : "wav";
      const maxSegEndSec = segments.reduce((max, seg) => {
        const end = Number(seg?.endSec);
        const start = Number(seg?.startSec);
        return Math.max(max, Number.isFinite(end) ? end : 0, Number.isFinite(start) ? start + 1 : 0);
      }, 0);
      const baseDurationSec = Math.max(
        1,
        Number(totalDurationSec) || 30,
        maxSegEndSec + 0.15
      );

      const inputs: string[] = [
        "-f",
        "lavfi",
        "-t",
        baseDurationSec.toFixed(3),
        "-i",
        "anullsrc=r=48000:cl=mono",
      ];

      const filterParts: string[] = [];
      const mixLabels: string[] = ["[0:a]"];

      for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        const rawB64 = typeof seg?.audioBase64 === "string" ? seg.audioBase64.trim() : "";
        if (!rawB64) continue;
        const cleanB64 = stripAudioBase64DataUriPrefix(rawB64);
        const buf = Buffer.from(cleanB64, "base64");
        if (buf.length < 16) continue;

        const looksLikeMp3 =
          (buf[0] === 0x49 && buf[1] === 0x44 && buf[2] === 0x33) ||
          (buf[0] === 0xff && (buf[1] & 0xe0) === 0xe0);
        const segExt = looksLikeMp3 ? "mp3" : "wav";
        const segPath = path.join(tmpDir, `seg_${i}.${segExt}`);
        fs.writeFileSync(segPath, buf);
        inputs.push("-i", segPath);

        const inputIdx = mixLabels.length;
        const delayMs = Math.max(0, Math.round((Number(seg.startSec) || 0) * 1000));
        const rate = Math.min(2.0, Math.max(0.5, Number(seg.playbackRate) || 1.0));
        const atempoFilter =
          Math.abs(rate - 1.0) > 0.02 ? `atempo=${rate.toFixed(3)},` : "";
        const label = `[a${inputIdx}]`;
        filterParts.push(
          `[${inputIdx}:a]aresample=48000,${atempoFilter}adelay=${delayMs}|${delayMs}${label}`
        );
        mixLabels.push(label);
      }

      req.body = undefined;

      if (mixLabels.length === 1) {
        return res.status(400).json({ error: "No valid audio segments provided." });
      }

      const safeVol = Math.min(2.0, Math.max(0.05, Number(dubVolume) || 1.0));
      const volumeFilter =
        Math.abs(safeVol - 1.0) > 0.01 ? `volume=${safeVol.toFixed(3)},` : "";
      const filterComplex = `${filterParts.join(";")};${mixLabels.join("")}amix=inputs=${mixLabels.length}:duration=first:normalize=0,${volumeFilter}alimiter=limit=0.94[out]`;

      const fallbackFilename =
        targetFormat === "mp3"
          ? "apsaradub-khmer-master.mp3"
          : "apsaradub-khmer-master-48khz.wav";
      const cleanedFilename =
        typeof filename === "string" && filename.trim()
          ? filename
              .trim()
              .replace(/[^a-zA-Z0-9._-]/g, "_")
              .replace(/\.(wav|mp3)$/i, "") + `.${targetFormat}`
          : fallbackFilename;

      if (targetFormat === "mp3") {
        const outPath = path.join(tmpDir, "master_khmer_dub.mp3");
        await execFileAsync(
          "ffmpeg",
          [
            "-y",
            ...inputs,
            "-filter_complex",
            filterComplex,
            "-map",
            "[out]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            "-ar",
            "48000",
            outPath,
          ],
          { timeout: 60000 }
        );

        await sendValidatedFileStream(
          res,
          outPath,
          "audio/mpeg",
          128,
          `attachment; filename="${cleanedFilename}"`
        );
      } else {
        const outPath = path.join(tmpDir, "master_khmer_dub.wav");
        await execFileAsync(
          "ffmpeg",
          [
            "-y",
            ...inputs,
            "-filter_complex",
            filterComplex,
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            outPath,
          ],
          { timeout: 60000 }
        );

        await sendValidatedFileStream(
          res,
          outPath,
          "audio/wav",
          44,
          `attachment; filename="${cleanedFilename}"`
        );
      }
    } catch (err) {
      console.error("Dub audio export error:", err);
      if (!res.headersSent) {
        res.status(500).json({
          error: err instanceof Error ? err.message : "Failed exporting master dubbed audio track.",
        });
      }
    } finally {
      cleanupManagedTempDir(tmpDir);
    }
  });

  // Clean Vocal Removal: Strip spoken dialogue and keep background music (BGM) via FFmpeg Multi-Band DSP
  app.post(
    "/api/audio/remove-vocals",
    express.raw({ type: "application/octet-stream", limit: "200mb" }),
    async (req, res) => {
      const tmpDir = createManagedTempDir("apsaradub-bgm-");
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 128) {
          return res.status(400).json({ error: "សូមផ្ទុកឯកសារវីដេអូ ឬសំឡេងជាមុនសិន។" });
        }

        const modeParam = getSingleQueryString(req.query.mode) || "clean";
        const safeExt = sanitizeAudioExtHint(getSingleQueryString(req.query.ext), ".mp4");
        const inPath = path.join(tmpDir, `source${safeExt}`);
        const outPath = path.join(tmpDir, "clean_bgm.wav");
        fs.writeFileSync(inPath, rawBuf);
        req.body = undefined;

        // Probe audio stream channels
        let channels = 2;
        try {
          const { stdout } = await execFileAsync(
            "ffprobe",
            [
              "-v",
              "error",
              "-select_streams",
              "a:0",
              "-show_entries",
              "stream=channels",
              "-of",
              "default=noprint_wrappers=1:nokey=1",
              inPath,
            ],
            { timeout: 15000 }
          );
          const parsedCh = parseInt(stdout.trim(), 10);
          if (Number.isFinite(parsedCh) && parsedCh > 0) channels = parsedCh;
        } catch {
          // fallback to assuming 2 channels
        }

        // Measure stereo side-channel energy (L-R) to avoid silence on pseudo-stereo mono sources
        let hasStereoSideEnergy = channels >= 2;
        if (channels >= 2) {
          try {
            const { stderr } = await execFileAsync(
              "ffmpeg",
              [
                "-v",
                "info",
                "-i",
                inPath,
                "-t",
                "12",
                "-af",
                "pan=mono|c0=0.5*c0-0.5*c1,astats=metadata=0:reset=0",
                "-f",
                "null",
                "-",
              ],
              { timeout: 20000 }
            );
            const rmsMatch = stderr.match(/RMS level dB:\s*([-\d.inf]+)/i);
            if (rmsMatch) {
              const val = rmsMatch[1].toLowerCase();
              if (val.includes("inf") || parseFloat(val) < -58) {
                hasStereoSideEnergy = false;
              }
            }
          } catch {
            // keep default
          }
        }

        let filterGraph = "";
        let strategy = "multiband-midside";

        if (!hasStereoSideEnergy) {
          strategy = "spectral-mono";
          // Mono / pseudo-stereo fallback: suppress spoken vocal formant bands (280Hz-3600Hz) while preserving warm bass & high strings
          filterGraph =
            modeParam === "deep"
              ? "asplit=2[low][high];[low]lowpass=f=200,volume=1.05[l];[high]highpass=f=200,bandreject=f=650:t=q:w=0.9,bandreject=f=1500:t=q:w=0.8,bandreject=f=2800:t=q:w=0.9,equalizer=f=4800:t=q:w=1.4:g=3.5[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-25,dynaudnorm=f=150:g=9"
              : "asplit=2[low][high];[low]lowpass=f=210,volume=1.02[l];[high]highpass=f=210,bandreject=f=1100:t=q:w=0.75,bandreject=f=2400:t=q:w=0.85,equalizer=f=420:t=q:w=1.2:g=-7,equalizer=f=4500:t=q:w=1.4:g=2.5[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-26,dynaudnorm=f=150:g=9";
        } else if (modeParam === "deep") {
          // Aggressive Dialogue Strip: tighter center suppression + vocal presence notch + bass preserved
          filterGraph =
            "asplit=2[low][high];[low]lowpass=f=145,volume=0.78[l];[high]highpass=f=145,stereotools=mode=lr>lr:mlev=0.015625:slev=1.35,bandreject=f=950:t=q:w=1.5,equalizer=f=2100:t=q:w=1.2:g=-6,equalizer=f=3400:t=q:w=1.4:g=-4[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-25,dynaudnorm=f=140:g=10";
        } else if (modeParam === "karaoke") {
          // Warm BGM + Drums & Strings preserved
          filterGraph =
            "asplit=2[low][high];[low]lowpass=f=210,volume=0.95[l];[high]highpass=f=210,stereotools=mode=lr>lr:mlev=0.045:slev=1.20[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-30,dynaudnorm=f=160:g=8";
        } else {
          // Clean Balanced Studio Vocal Removal
          filterGraph =
            "asplit=2[low][high];[low]lowpass=f=175,volume=0.88[l];[high]highpass=f=175,stereotools=mode=lr>lr:mlev=0.025:slev=1.25,equalizer=f=1150:t=q:w=1.1:g=-4,equalizer=f=2500:t=q:w=1.3:g=-3.5[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-28,dynaudnorm=f=150:g=9";
        }

        await execFileAsync(
          "ffmpeg",
          [
            "-y",
            "-i",
            inPath,
            "-vn",
            "-af",
            filterGraph,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            outPath,
          ],
          { timeout: 90000 }
        );

        try {
          fs.rmSync(inPath, { force: true });
        } catch {
          // ignore
        }

        res.setHeader("X-Vocal-Removal-Strategy", strategy);
        await sendValidatedFileStream(
          res,
          outPath,
          "audio/wav",
          44,
          'attachment; filename="apsaradub-clean-bgm-48khz.wav"'
        );
      } catch (err) {
        console.error("Vocal removal error:", err);
        if (!res.headersSent) {
          res.status(500).json({
            error:
              err instanceof Error
                ? `មិនអាចដកសំឡេងនិយាយចេញបាន៖ ${err.message}`
                : "Vocal removal failed.",
          });
        }
      } finally {
        cleanupManagedTempDir(tmpDir);
      }
    }
  );

  // Fallback WAV audio extraction when browser decodeAudioData fails on exotic containers (e.g. MKV/HEVC)
  app.post(
    "/api/audio/extract-wav",
    express.raw({ type: "application/octet-stream", limit: "400mb" }),
    async (req, res) => {
      const tmpDir = createManagedTempDir("apsaradub-wav-");
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 128) {
          return res.status(400).json({ error: "Empty media payload." });
        }
        const inPath = path.join(tmpDir, "source.media");
        const outPath = path.join(tmpDir, "audio.wav");
        fs.writeFileSync(inPath, rawBuf);
        req.body = undefined;

        try {
          await execFileAsync(
            "ffmpeg",
            [
              "-y",
              "-i",
              inPath,
              "-vn",
              "-ar",
              "48000",
              "-ac",
              "2",
              "-c:a",
              "pcm_s16le",
              outPath,
            ],
            { timeout: 120000 }
          );
        } catch {
          return res.status(204).end();
        }

        try {
          fs.rmSync(inPath, { force: true });
        } catch {
          // ignore
        }

        if (!fs.existsSync(outPath) || fs.statSync(outPath).size < 64) {
          return res.status(204).end();
        }

        await sendValidatedFileStream(res, outPath, "audio/wav", 64);
      } catch (err) {
        console.error("Extract WAV error:", err);
        if (!res.headersSent) {
          res.status(500).json({ error: "Audio extraction failed." });
        }
      } finally {
        cleanupManagedTempDir(tmpDir);
      }
    }
  );

  // Ultra-fast MP4 muxer for WebCodecs H.264 stream + 48kHz mixed WAV (zero re-encode at HD/FHD)
  // Body format: [4-byte uint32LE videoByteLength][video.mp4 bytes][audio.wav bytes]
  app.post(
    "/api/video/mux-fast",
    express.raw({ type: "application/octet-stream", limit: "400mb" }),
    async (req, res) => {
      const tmpDir = createManagedTempDir("apsaradub-mux-");
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 16) {
          return res.status(400).json({ error: "Mux payload is invalid." });
        }

        const videoLen = rawBuf.readUInt32LE(0);
        if (videoLen < 64 || 4 + videoLen > rawBuf.length) {
          return res.status(400).json({ error: "Invalid video segment length." });
        }

        const videoSlice = rawBuf.subarray(4, 4 + videoLen);
        const audioSlice = rawBuf.subarray(4 + videoLen);

        const clampEven = (val: number) => {
          const clamped = Math.max(360, Math.min(7680, Math.round(val)));
          return clamped % 2 === 0 ? clamped : clamped + 1;
        };
        const targetW = clampEven(Number(getSingleQueryString(req.query.w)) || 1920);
        const targetH = clampEven(Number(getSingleQueryString(req.query.h)) || 1080);
        const canvasW = clampEven(Number(getSingleQueryString(req.query.cw)) || targetW);
        const canvasH = clampEven(Number(getSingleQueryString(req.query.ch)) || targetH);
        const tier = sanitizeExportTier(req.query.tier);
        const speed = getSingleQueryString(req.query.speed).toLowerCase() === "standard" ? "standard" : "turbo";
        const fps = Math.max(24, Math.min(60, Math.round(Number(getSingleQueryString(req.query.fps)) || 30)));

        const videoPath = path.join(tmpDir, "video.mp4");
        const audioPath = path.join(tmpDir, "audio.wav");
        const outPath = path.join(tmpDir, "export.mp4");
        fs.writeFileSync(videoPath, videoSlice);
        const hasAudio = audioSlice.length > 44;
        if (hasAudio) {
          fs.writeFileSync(audioPath, audioSlice);
        }
        req.body = undefined;

        const exactDimensions = canvasW === targetW && canvasH === targetH;
        const args: string[] = ["-y", "-i", videoPath];
        if (hasAudio) {
          args.push("-i", audioPath, "-map", "0:v:0", "-map", "1:a:0");
        } else {
          args.push("-map", "0:v:0");
        }

        if (exactDimensions) {
          // Stream copy video directly — takes ~0.2s without touching pixels
          args.push("-c:v", "copy");
        } else {
          const is8k = tier === "8k" || targetW >= 4320 || targetH >= 4320;
          const scaleFlag = speed === "turbo" ? "bilinear" : is8k ? "bicubic" : "lanczos";
          const vf =
            speed === "standard" && !is8k
              ? `scale=${targetW}:${targetH}:flags=${scaleFlag},unsharp=3:3:0.3:3:3:0.0`
              : `scale=${targetW}:${targetH}:flags=${scaleFlag}`;
          args.push(
            "-vf",
            vf,
            "-vsync",
            "cfr",
            "-r",
            String(fps),
            "-g",
            String(fps * 2),
            "-c:v",
            "libx264",
            "-preset",
            speed === "turbo" ? "ultrafast" : "veryfast",
            ...(speed === "turbo" ? ["-tune", "zerolatency"] : []),
            "-crf",
            speed === "turbo" ? "20" : "18",
            "-threads",
            "0",
            "-pix_fmt",
            "yuv420p"
          );
        }

        if (hasAudio) {
          args.push("-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest");
        }
        args.push("-movflags", "+faststart", outPath);

        await execFileAsync("ffmpeg", args, { timeout: 180000 });

        try {
          fs.rmSync(videoPath, { force: true });
          if (hasAudio) fs.rmSync(audioPath, { force: true });
        } catch {
          // ignore
        }

        await sendValidatedFileStream(
          res,
          outPath,
          "video/mp4",
          256,
          `attachment; filename="apsaradub-${tier}-${targetW}x${targetH}.mp4"`
        );
      } catch (err) {
        console.error("Fast MP4 mux error:", err);
        if (!res.headersSent) {
          res.status(500).json({
            error: err instanceof Error ? err.message : "Fast MP4 mux failed.",
          });
        }
      } finally {
        cleanupManagedTempDir(tmpDir);
      }
    }
  );

  // Transcode & upscale browser-rendered MediaRecorder fallback video to crisp MP4 (H.264 + AAC 48kHz)
  app.post(
    "/api/video/transcode",
    express.raw({ type: "application/octet-stream", limit: "400mb" }),
    async (req, res) => {
      const tmpDir = createManagedTempDir("apsaradub-mp4-");
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 256) {
          return res.status(400).json({ error: "Video payload is empty." });
        }

        const rawW = Number(getSingleQueryString(req.query.w)) || 1920;
        const rawH = Number(getSingleQueryString(req.query.h)) || 1080;
        const clampEven = (val: number) => {
          const clamped = Math.max(360, Math.min(7680, Math.round(val)));
          return clamped % 2 === 0 ? clamped : clamped + 1;
        };
        const targetW = clampEven(rawW);
        const targetH = clampEven(rawH);
        const tier = sanitizeExportTier(req.query.tier);
        const speed = getSingleQueryString(req.query.speed).toLowerCase() === "standard" ? "standard" : "turbo";
        const fps = Math.max(24, Math.min(60, Math.round(Number(getSingleQueryString(req.query.fps)) || 30)));
        const is8k = tier === "8k" || targetW >= 4320 || targetH >= 4320;
        const is4k = !is8k && (tier === "4k" || targetW >= 2160 || targetH >= 2160);
        const is2k = !is8k && !is4k && (tier === "2k" || targetW >= 1440 || targetH >= 1440);

        const inPath = path.join(tmpDir, "render.media");
        const outPath = path.join(tmpDir, "export.mp4");
        fs.writeFileSync(inPath, rawBuf);
        req.body = undefined;

        let srcW = 0;
        let srcH = 0;
        try {
          const { stdout } = await execFileAsync(
            "ffprobe",
            [
              "-v",
              "error",
              "-select_streams",
              "v:0",
              "-show_entries",
              "stream=width,height",
              "-of",
              "csv=p=0",
              inPath,
            ],
            { timeout: 10000 }
          );
          const parts = stdout.trim().split(",");
          srcW = Number(parts[0]) || 0;
          srcH = Number(parts[1]) || 0;
        } catch {
          // Proceed with transcode if ffprobe fails
        }

        const exactSize = srcW === targetW && srcH === targetH;
        const args: string[] = ["-y", "-i", inPath];

        if (!exactSize) {
          const scaleFlag =
            speed === "turbo" ? "bilinear" : is8k ? "bicubic" : "lanczos";
          const vf =
            speed === "standard" && (is2k || is4k)
              ? `scale=${targetW}:${targetH}:flags=${scaleFlag},unsharp=3:3:0.3:3:3:0.0`
              : `scale=${targetW}:${targetH}:flags=${scaleFlag}`;
          args.push("-vf", vf);
        }
        const preset =
          speed === "turbo"
            ? "ultrafast"
            : is8k || is4k
            ? "ultrafast"
            : "veryfast";
        const crf = speed === "turbo" || is8k ? "20" : "18";
        args.push(
          "-vsync",
          "cfr",
          "-r",
          String(fps),
          "-g",
          String(fps * 2),
          "-c:v",
          "libx264",
          "-preset",
          preset,
          ...(speed === "turbo" ? ["-tune", "zerolatency"] : []),
          "-crf",
          crf,
          "-threads",
          "0",
          "-pix_fmt",
          "yuv420p"
        );

        args.push(
          "-movflags",
          "+faststart",
          "-c:a",
          "aac",
          "-b:a",
          "192k",
          "-ar",
          "48000",
          outPath
        );

        await execFileAsync("ffmpeg", args, { timeout: 180000 });

        try {
          fs.rmSync(inPath, { force: true });
        } catch {
          // ignore
        }

        await sendValidatedFileStream(
          res,
          outPath,
          "video/mp4",
          256,
          `attachment; filename="apsaradub-${tier}-${targetW}x${targetH}.mp4"`
        );
      } catch (err) {
        console.error("Video MP4 transcode error:", err);
        if (!res.headersSent) {
          res.status(500).json({
            error: err instanceof Error ? err.message : "MP4 transcode failed.",
          });
        }
      } finally {
        cleanupManagedTempDir(tmpDir);
      }
    }
  );

  // Keyless Batch Translation (preserves full word-by-word meaning & returns segmented words + pairs)
  app.post("/api/stt/translate", async (req, res) => {
    try {
      const { lines, sourceLang = "auto", targetLang = "km", wordByWord = true } = req.body ?? {};
      if (!Array.isArray(lines) || lines.length === 0) {
        return res.status(400).json({ error: "Transcript lines are required." });
      }
      const normalizedLines = lines.map((l: { id?: string; text?: string }, idx: number) => ({
        id: String(l.id || `line_${idx}`),
        text: String(l.text || ""),
      }));
      const srcStr = String(sourceLang || "auto");
      const dstStr = String(targetLang || "km").trim().toLowerCase() || "km";
      const [map, pairsMap] = await Promise.all([
        translateLinesKeylessBatch(normalizedLines, srcStr, dstStr),
        wordByWord && dstStr === "km"
          ? translateWordPairsKeyless(normalizedLines, srcStr, "km").catch(
              () => new Map<string, SttWordPair[]>()
            )
          : Promise.resolve(new Map<string, SttWordPair[]>()),
      ]);
      res.json({
        translations: normalizedLines.map((line) => {
          const rawTranslated = map.get(line.id) || line.text;
          const translatedText =
            dstStr === "km"
              ? normalizeKhmerOrthography(rawTranslated)
              : rawTranslated;
          const det = detectDetailedLanguage(line.text);
          const segmentedWords = segmentSourceWords(line.text);
          const wordPairs = pairsMap.get(line.id);
          return {
            id: line.id,
            translatedText,
            detectedLanguage: det.code,
            detectedLanguageLabel: det.labelKh,
            languageConfidence: det.confidence,
            segmentedWords,
            ...(wordPairs && wordPairs.length > 0 ? { wordPairs } : {}),
          };
        }),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Translation failed.",
      });
    }
  });

  // Keyless Google Docs Voice Typing: Language ID + Word Segmentation + Full Word-by-Word Khmer Translation
  app.post("/api/stt/voice-typing-translate", async (req, res) => {
    try {
      const {
        text = "",
        sourceLang = "auto",
        targetLang = "km",
        segments,
      } = req.body ?? {};
      const cleanText = String(text || "").trim();
      const hasSegments = Array.isArray(segments) && segments.length > 0;
      if (!cleanText && !hasSegments) {
        return res.status(400).json({ error: "Text or transcript segments are required." });
      }
      const src = String(sourceLang || "auto");
      const dst = String(targetLang || "km").trim().toLowerCase() || "km";

      if (hasSegments) {
        const segmentItems: Array<{ id: string; text: string }> = segments.map(
          (s: { id?: string; text?: string }, idx: number) => ({
            id: String(s.id || `vt_${idx}`),
            text: String(s.text || "").trim(),
          })
        );
        const nonEmpty = segmentItems.filter((s) => s.text.length > 0);
        const results = await Promise.all(
          nonEmpty.map(async (seg) => ({
            id: seg.id,
            ...(await segmentAndTranslateWordByWordKeyless(seg.text, src, dst)),
          }))
        );
        const combinedOrig = nonEmpty.map((s) => s.text).join(" ");
        const combinedDet = detectDetailedLanguage(combinedOrig);
        return res.json({
          requiresApiKey: false,
          originalText: combinedOrig,
          detectedLanguage: src !== "auto" ? src.split("-")[0] : combinedDet.code,
          detectedLanguageLabel:
            src !== "auto" ? getLanguageInfoMeta(src).labelKh : combinedDet.labelKh,
          detectedLanguageNative:
            src !== "auto" ? getLanguageInfoMeta(src).nativeLabel : combinedDet.nativeLabel,
          languageConfidence: combinedDet.confidence,
          scripts: combinedDet.scripts,
          segmentedWords: results.flatMap((r) => r.segmentedWords),
          wordPairs: results.flatMap((r) => r.wordPairs),
          khmerText: results.map((r) => r.khmerText).filter(Boolean).join(" "),
          items: results,
        });
      }

      const result = await segmentAndTranslateWordByWordKeyless(cleanText, src, dst);
      return res.json({
        requiresApiKey: false,
        ...result,
      });
    } catch (err) {
      return res.status(500).json({
        error: err instanceof Error ? err.message : "Voice typing translation failed.",
      });
    }
  });

  // Keyless Audio/Video Transcription + Word Segmentation + Clear Language Detection + Full Word-by-Word Khmer Translation
  app.post(
    "/api/stt/transcribe-file",
    express.raw({ type: "application/octet-stream", limit: "250mb" }),
    async (req, res) => {
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 64) {
          return res.status(400).json({ error: "Empty audio/video file payload." });
        }
        const ext = sanitizeAudioExtHint(getSingleQueryString(req.query.ext), ".wav");
        const rawLang = getSingleQueryString(req.query.lang) || "auto";
        const targetLangRaw = (getSingleQueryString(req.query.targetLang) || "km").toLowerCase();
        const rawTier = getSingleQueryString(req.query.tier) || "auto";
        const rawMode = getSingleQueryString(req.query.mode) || "balanced";

        const sttLang: SttLanguage =
          rawLang === "km" ||
          rawLang === "zh" ||
          rawLang === "en" ||
          rawLang === "th" ||
          rawLang === "vi" ||
          rawLang === "ja" ||
          rawLang === "ko"
            ? rawLang
            : "auto";
        const whisperModel: WhisperModelTier =
          rawTier === "whisper-large-v3" ||
          rawTier === "whisper-turbo" ||
          rawTier === "whisper-base"
            ? rawTier
            : "auto";
        const modelMode =
          rawMode === "accurate" ? "accurate" : rawMode === "fast" ? "fast" : "balanced";
        const translateTo =
          targetLangRaw === "en" || targetLangRaw === "zh" || targetLangRaw === "none"
            ? targetLangRaw
            : "km";

        const decoded = await decodeMediaBufferTo16kPcm(rawBuf, ext);
        const sttResult = await transcribeAudioKeyless({
          pcm: decoded.pcm,
          durationSec: decoded.durationSec,
          language: sttLang,
          modelMode,
          whisperModel,
          diarize: true,
          dramaNaming: true,
          translateTo,
          longPhraseMode: false,
        });

        const cleanSegments = enforceNonOverlappingSttSegments(sttResult.segments, 0.06, 0.35);
        const fullOriginalText = cleanSegments.map((s) => s.text).filter(Boolean).join(" ");
        const det = detectDetailedLanguage(fullOriginalText);
        const effectiveLang =
          sttResult.languageUsed && sttResult.languageUsed !== "auto"
            ? sttResult.languageUsed
            : det.code;
        const langMeta = getLanguageInfoMeta(effectiveLang);

        return res.json({
          requiresApiKey: false,
          durationSec: sttResult.durationSec,
          modelUsed: sttResult.modelUsed,
          detectedLanguage: effectiveLang,
          detectedLanguageLabel: langMeta.labelKh,
          detectedLanguageNative: langMeta.nativeLabel,
          languageConfidence: det.confidence,
          scripts: det.scripts,
          originalText: fullOriginalText,
          khmerText: cleanSegments
            .map((s) => s.translatedText || "")
            .filter(Boolean)
            .join(" "),
          segmentedWords: segmentSourceWords(fullOriginalText),
          wordPairs: cleanSegments.flatMap((s) => s.wordPairs || []),
          speakers: sttResult.speakers,
          segments: cleanSegments,
        });
      } catch (err) {
        const formatted = parseFriendlyApiError(err);
        return res.status(formatted.statusCode || 500).json({
          error: formatted.message,
        });
      }
    }
  );

  // Serve persisted Custom Cloned Voice WAV samples safely
  app.get("/assets/custom-voices/:filename", (req, res) => {
    const filename = String(req.params.filename || "");
    if (!isValidCustomVoiceFilename(filename)) {
      return res.status(400).json({ error: "Invalid voice filename." });
    }
    const absPath = resolveContainedFilePath(getCustomVoicesDir(), filename);
    if (!absPath || !fs.existsSync(absPath)) {
      return res.status(404).json({ error: "Custom voice audio not found." });
    }
    const stat = fs.statSync(absPath);
    res.setHeader("Content-Type", "audio/wav");
    res.setHeader("Content-Length", String(stat.size));
    res.setHeader("Cache-Control", "public, max-age=86400");
    const stream = fs.createReadStream(absPath);
    const cleanup = () => stream.destroy();
    req.on("close", cleanup);
    res.on("close", cleanup);
    res.on("error", cleanup);
    stream.on("error", () => {
      if (!res.headersSent) {
        res.status(500).json({ error: "Failed reading custom voice audio." });
      } else {
        res.destroy();
      }
    });
    stream.pipe(res);
  });

  // Kiri-Style Keyless Voice Cloning: List saved custom cloned voices
  app.get("/api/voice-clone/list", (_req, res) => {
    try {
      res.json({ voices: listCustomVoices() });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Failed listing custom cloned voices.",
      });
    }
  });

  // Kiri-Style Keyless Voice Cloning: Analyze uploaded/recorded sample (waveform, acoustic gender/pitch, preview WAV)
  app.post(
    "/api/voice-clone/analyze-sample",
    express.raw({ type: "application/octet-stream", limit: "150mb" }),
    async (req, res) => {
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 64) {
          return res.status(400).json({ error: "Empty audio sample payload." });
        }
        const ext = sanitizeAudioExtHint(getSingleQueryString(req.query.ext), ".wav");
        const prepared = await prepareCleanCloneSampleWav({
          inputBuffer: rawBuf,
          extHint: ext,
          maxDurationSec: 60,
        });
        req.body = undefined;
        res.json({
          durationSec: prepared.durationSec,
          waveformPeaks: prepared.waveformPeaks,
          pitchHz: prepared.pitchHz,
          detectedGender: prepared.detectedGender,
          detectedAgeGroup: prepared.detectedAgeGroup,
          wavBase64: prepared.wavBuffer.toString("base64"),
        });
      } catch (err) {
        res.status(500).json({
          error: err instanceof Error ? err.message : "Failed analyzing voice sample.",
        });
      }
    }
  );

  // Kiri-Style Keyless Voice Cloning: Create & persist custom voice clone (automatic Whisper refText + 48kHz clean WAV + background VoxCPM2 upload)
  app.post(
    "/api/voice-clone/create",
    express.raw({ type: "application/octet-stream", limit: "150mb" }),
    async (req, res) => {
      try {
        let rawBuf: Buffer;
        let ext = ".wav";
        let name = "";
        let gender: "auto" | "female" | "male" = "auto";
        let ageGroup: "auto" | "child" | "teen" | "adult" | "senior" = "auto";
        let languageHint: SttLanguage = "auto";
        let refText = "";
        let trimStartSec: number | undefined;
        let trimEndSec: number | undefined;
        let autoTranscribe = true;

        if (Buffer.isBuffer(req.body)) {
          rawBuf = req.body;
          ext = sanitizeAudioExtHint(getSingleQueryString(req.query.ext), ".wav");
          name = getSingleQueryString(req.query.name).trim();
          const g = getSingleQueryString(req.query.gender) || "auto";
          gender = g === "female" || g === "male" ? g : "auto";
          const a = getSingleQueryString(req.query.ageGroup) || "auto";
          ageGroup =
            a === "child" || a === "teen" || a === "adult" || a === "senior" ? a : "auto";
          languageHint = (getSingleQueryString(req.query.language) as SttLanguage) || "auto";
          refText = getSingleQueryString(req.query.refText).trim();
          const ts = Number(getSingleQueryString(req.query.trimStartSec));
          const te = Number(getSingleQueryString(req.query.trimEndSec));
          if (Number.isFinite(ts) && ts >= 0) trimStartSec = ts;
          if (Number.isFinite(te) && te > 0) trimEndSec = te;
          autoTranscribe = (getSingleQueryString(req.query.autoTranscribe) || "true") !== "false";
          req.body = undefined;
        } else {
          const body = (req.body ?? {}) as Record<string, unknown>;
          const b64 = stripAudioBase64DataUriPrefix(body.audioBase64);
          if (!b64) {
            return res.status(400).json({ error: "Audio sample payload is required." });
          }
          rawBuf = Buffer.from(b64, "base64");
          ext = sanitizeAudioExtHint(body.ext, ".wav");
          name = String(body.name || "").trim();
          const g = String(body.gender || "auto");
          gender = g === "female" || g === "male" ? g : "auto";
          const a = String(body.ageGroup || "auto");
          ageGroup =
            a === "child" || a === "teen" || a === "adult" || a === "senior" ? a : "auto";
          languageHint = (String(body.language || "auto") as SttLanguage) || "auto";
          refText = String(body.refText || "").trim();
          if (typeof body.trimStartSec === "number") trimStartSec = body.trimStartSec;
          if (typeof body.trimEndSec === "number") trimEndSec = body.trimEndSec;
          autoTranscribe = body.autoTranscribe !== false;
        }

        if (rawBuf.length < 128) {
          return res.status(400).json({ error: "Audio sample is empty." });
        }

        const record = await createCustomClonedVoice({
          inputBuffer: rawBuf,
          extHint: ext,
          name,
          gender,
          ageGroup,
          languageHint,
          refText,
          trimStartSec,
          trimEndSec,
          autoTranscribe,
        });

        // Pre-warm upload onto VoxCPM2 Zero-Shot server in background so first generation is instant
        const absWavPath = resolveCustomVoicePath(record.sampleUrl);
        if (absWavPath) {
          void uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, absWavPath).catch(() => {});
        }

        res.json({ voice: record });
      } catch (err) {
        console.error("Voice clone create error:", err);
        res.status(500).json({
          error: err instanceof Error ? err.message : "Failed creating cloned voice.",
        });
      }
    }
  );

  // Update saved custom cloned voice metadata
  app.patch("/api/voice-clone/:id", (req, res) => {
    const id = String(req.params.id || "");
    const updated = updateCustomVoiceMetadata(id, req.body ?? {});
    if (!updated) {
      return res.status(404).json({ error: "Cloned voice not found." });
    }
    res.json({ voice: updated });
  });

  // Delete saved custom cloned voice
  app.delete("/api/voice-clone/:id", (req, res) => {
    const id = String(req.params.id || "");
    const removed = deleteCustomVoice(id);
    if (!removed) {
      return res.status(404).json({ error: "Cloned voice not found." });
    }
    res.json({ deleted: true, id });
  });

  // Kiri-Style Keyless Voice Cloning: Synthesize speech from cloned voice (WAV or MP3 + speed/pitch control)
  app.post("/api/voice-clone/generate", async (req, res) => {
    try {
      const {
        voiceId = "",
        voiceName = "Cloned Voice",
        sampleUrl = "",
        refText = "",
        gender = "female",
        ageGroup = "adult",
        ageYears,
        text = "",
        emotion = "natural",
        breathLevel = "natural",
        preset = "storyteller",
        style = "",
        persona = "",
        engine = "auto",
        localServerUrl = "",
        voxCpm2Model = "",
        listenModelProfile = "",
        geminiTtsModel = "",
        speedRate = 1.0,
        pitchSemitones = 0,
        outputFormat = "mp3",
      } = req.body ?? {};

      const rawCloneText = String(text || "").trim();
      const cleanText = sanitizeTextForSpeech(rawCloneText);
      if (!cleanText) {
        return res.status(400).json({ error: "សូមបញ្ចូលអត្ថបទដើម្បីបង្កើតសំឡេង។" });
      }

      const customVoice = voiceId ? getCustomVoiceById(String(voiceId)) : undefined;
      const effectiveSampleUrl = customVoice?.sampleUrl || String(sampleUrl || "");
      const effectiveRefText = customVoice?.refText || String(refText || "");
      const effectiveVoiceName = customVoice?.name || String(voiceName || "Custom Clone");
      const effectiveGender = customVoice?.gender || String(gender || "female");
      const effectiveAgeGroup = customVoice?.ageGroup || String(ageGroup || "adult");

      const synthResult = await (async () => {
        const result = await synthesizeSingleCueOnServer({
          text: rawCloneText,
          voiceName: effectiveVoiceName,
          sampleUrl: effectiveSampleUrl,
          refText: effectiveRefText,
          gender: effectiveGender,
          ageGroup: effectiveAgeGroup,
          ageYears: customVoice?.ageYears ?? ageYears,
          emotion,
          breathLevel,
          preset,
          style,
          persona: customVoice?.conversationalPersona || persona,
          engine,
          localServerUrl: localServerUrl ? String(localServerUrl) : undefined,
          voxCpm2Model: voxCpm2Model ? String(voxCpm2Model) : undefined,
          listenModelProfile: listenModelProfile ? String(listenModelProfile) : undefined,
          geminiTtsModel: geminiTtsModel ? String(geminiTtsModel) : undefined,
          targetPitchHz: customVoice?.pitchHz,
        } as SynthesizeCueInput & { targetPitchHz?: number });
        return result;
      })();

      let finalWavBuf: Buffer = Buffer.from(synthResult.audioBase64, "base64");
      const numSpeed = Number(speedRate) || 1.0;
      const numPitch = Number(pitchSemitones) || 0;
      if (Math.abs(numSpeed - 1.0) >= 0.015 || Math.abs(numPitch) >= 0.15) {
        finalWavBuf = await applySpeedAndPitchToWav(finalWavBuf, numSpeed, numPitch);
      }

      const finalDurationSec = getWavDurationSec(finalWavBuf);
      const wantMp3 = String(outputFormat).toLowerCase() === "mp3";
      if (wantMp3) {
        const mp3Buf = await transcodeWavToMp3(finalWavBuf);
        return res.json({
          audioBase64: mp3Buf.toString("base64"),
          mimeType: "audio/mpeg",
          format: "mp3",
          wavBase64: finalWavBuf.toString("base64"),
          durationSec: finalDurationSec,
          engineUsed: synthResult.engineUsed,
          voiceName: effectiveVoiceName,
          fallbackReason: synthResult.fallbackReason,
        });
      }

      res.json({
        audioBase64: finalWavBuf.toString("base64"),
        mimeType: "audio/wav",
        format: "wav",
        durationSec: finalDurationSec,
        engineUsed: synthResult.engineUsed,
        voiceName: effectiveVoiceName,
        fallbackReason: synthResult.fallbackReason,
      });
    } catch (err) {
      const explicitCode = (err as { statusCode?: number })?.statusCode;
      const formatted = parseFriendlyApiError(err);
      const status = explicitCode || formatted.statusCode;
      if (status === 400 || status === 403 || status === 429 || status === 503) {
        console.warn("Voice clone generate notice:", formatted.message);
      } else {
        console.error("Voice clone generate error:", err);
      }
      res.status(status).json({ error: formatted.message });
    }
  });

  // Keyless OpenAI Whisper (whisper-large-v3 / whisper-turbo / whisper-base) Status & Auto-Connect
  app.get("/api/whisper/status", (_req, res) => {
    res.json({
      ...getKeylessWhisperStatus(),
      geminiConfigured: Boolean(getGeminiApiKey()),
      geminiBillingUnavailable: geminiQuotaTracker.isProjectUnavailable(),
      geminiCoolingDown: areAllGeminiStudioModelsCoolingDown(),
    });
  });

  app.post("/api/whisper/connect", async (req, res) => {
    try {
      const rawTier = String(req.body?.tier || req.body?.whisperModel || "auto");
      const rawProfile = String(req.body?.profile || "");
      const speedMode = String(req.body?.speedMode || "lightning");
      const tier: WhisperModelTier =
        rawTier === "whisper-large-v3" || rawTier === "whisper-turbo" || rawTier === "whisper-base"
          ? rawTier
          : rawProfile
          ? resolveWhisperTierFromProfile(rawProfile)
          : "auto";
      const modelMode =
        speedMode === "accurate" ? "accurate" : speedMode === "lightning" ? "fast" : "balanced";
      const result = await connectKeylessWhisper(tier, modelMode);
      res.json(result);
    } catch (err) {
      const formatted = parseFriendlyApiError(err);
      res.status(formatted.statusCode || 500).json({
        ok: false,
        requiresApiKey: false,
        error: formatted.message,
        status: getKeylessWhisperStatus(),
      });
    }
  });

  // Social-Video-Downloader API routes (TikTok, Douyin, Bilibili, Kuaishou, YouTube, ShortDrama)
  app.post("/api/ai/branded-thumbnail", (req, res) => {
    void handleAiThumbnail(req, res);
  });
  app.post("/api/translate", (req, res) => {
    void handleSocialTranslateRequest(req, res);
  });
  app.use(async (req, res, next) => {
    if (req.url && req.url.startsWith("/api/")) {
      try {
        const handled = await handleSocialDownloaderApiRequest(req, res);
        if (handled) return;
      } catch (err) {
        next(err);
        return;
      }
    }
    next();
  });

  // Never let unmatched /api routes or Express body-parser errors return HTML <!doctype ...>
  app.use("/api", (_req, res) => {
    res.status(404).json({ error: "API endpoint not found." });
  });

  app.use(
    (
      err: unknown,
      req: express.Request,
      res: express.Response,
      next: express.NextFunction
    ) => {
      if (req.path.startsWith("/api")) {
        if (res.headersSent) return;
        const errObj = err as { status?: number; statusCode?: number };
        const status = Number(errObj?.status || errObj?.statusCode || 500);
        const message =
          err instanceof Error ? err.message : "Internal API error";
        res
          .status(status >= 400 && status < 600 ? status : 500)
          .json({ error: message });
        return;
      }
      next(err);
    }
  );

  const httpServer = http.createServer(app);
  httpServer.keepAliveTimeout = 65_000;
  httpServer.headersTimeout = 66_000;
  httpServer.requestTimeout = 300_000;

  if (!IS_PROD) {
    const { createServer } = await import("vite");
    const vite = await createServer({
      server: {
        middlewareMode: true,
        hmr: false,
        watch: null,
        allowedHosts: true,
        ws: {
          server: httpServer,
          path: "/__vite_ws",
        },
      },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.use((req, res, next) => {
      if (req.method !== "GET" || req.path.startsWith("/api/")) {
        return next();
      }
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  const wss = new WebSocketServer({ noServer: true, maxPayload: 2 * 1024 * 1024 });
  httpServer.on("upgrade", (req, socket, head) => {
    try {
      const url = new URL(req.url || "/", "http://localhost");
      if (url.pathname === "/api/live-listen") {
        wss.handleUpgrade(req, socket, head, (ws) => {
          wss.emit("connection", ws, req);
        });
        return;
      }
      if (url.pathname.startsWith("/__vite_ws")) {
        return;
      }
    } catch {
      // ignore malformed URL
    }
    socket.destroy();
  });

  const translateLivePhraseToKhmer = async (
    text: string,
    genre: string,
    recentTurns: Array<{ originalText: string; khmerText?: string }> = []
  ): Promise<{ khmerText: string; emotion: string }> => {
    const clean = text.trim();
    if (!clean) return { khmerText: "", emotion: "natural" };
    const priorHistory =
      recentTurns.length > 0
        ? `Previous dialogue turns (keep pronouns, honorifics & storyline continuity consistent; DO NOT repeat prior turns):\n${recentTurns
            .slice(-5)
            .map((t) =>
              t.khmerText
                ? `- "${t.originalText}" => "${t.khmerText}"`
                : `- "${t.originalText}"`
            )
            .join("\n")}\n\n`
        : "";
    const liveSysPrompt = `Translate this spoken phrase accurately into clear spoken Cambodian Khmer (${getDramaGenrePrompt(
      genre
    )}) matching the exact meaning of the original speech WITHOUT adding extra unstated words, filler padding, or slash alternatives (e.g. "是的" -> "បាទ", "我" -> "ខ្ញុំ", "你" -> "អ្នក"). Never output Thai script. Return JSON { "km": string, "m": "natural"|"happy_laugh"|"comedic_funny"|"stern_firm"|"sad_tearful"|"angry_intense"|"surprised_gasp" }.`;
    for (const model of [GEMINI_HYDROGEN_MODEL, GEMINI_FLASH_LITE_MODEL] as const) {
      if (geminiQuotaTracker.isCoolingDown(model)) continue;
      try {
        const resp = await getAi().models.generateContent({
          model,
          contents: `${priorHistory}Current spoken phrase to translate:\n"${clean}"`,
          config: {
            httpOptions: { timeout: 15000 },
            systemInstruction: liveSysPrompt,
            thinkingConfig: {
              thinkingLevel: resolveSafeThinkingLevel(
                model,
                model === GEMINI_HYDROGEN_MODEL ? ThinkingLevel.LOW : ThinkingLevel.MINIMAL
              ),
            },
            responseMimeType: "application/json",
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                km: { type: Type.STRING },
                m: { type: Type.STRING },
              },
              required: ["km", "m"],
            },
          },
        });
        const parsed = JSON.parse(resp.text || "{}") as { km?: string; m?: string };
        const km = normalizeFaithfulKhmerTranslation(
          clean,
          polishKhmerDramaPhrasing(
            stripStrayThaiFromKhmer(String(parsed.km || clean).trim())
          ),
          "km"
        );
        return {
          khmerText: km || clean,
          emotion: EMOTION_DIRECTIONS[String(parsed.m || "")] ? String(parsed.m) : "natural",
        };
      } catch (err) {
        if (isDailyQuotaError(err)) {
          geminiQuotaTracker.markDailyQuotaExhausted(model, err);
        }
      }
    }
    return { khmerText: clean, emotion: "natural" };
  };

  wss.on("connection", async (clientWs, req) => {
    clientWs.on("error", () => {
      // suppress socket crash on abrupt client disconnect
    });
    const sendWs = (payload: Record<string, unknown>) => {
      if (clientWs.readyState === WebSocket.OPEN) {
        clientWs.send(JSON.stringify(payload));
      }
    };

    const reqUrl = new URL(req.url || "/api/live-listen", "http://localhost");
    const profile = String(reqUrl.searchParams.get("profile") || "smart_auto");
    const genre = String(reqUrl.searchParams.get("genre") || "palace");
    const rawLangParam = String(reqUrl.searchParams.get("language") || "auto")
      .split("-")[0]
      .trim()
      .toLowerCase();
    const liveLang: SttLanguage =
      rawLangParam === "km" ||
      rawLangParam === "zh" ||
      rawLangParam === "en" ||
      rawLangParam === "th" ||
      rawLangParam === "vi" ||
      rawLangParam === "ja" ||
      rawLangParam === "ko"
        ? rawLangParam
        : "auto";
    let monitorAudio = reqUrl.searchParams.get("monitorAudio") === "true";
    let allowTranslation = reqUrl.searchParams.get("allowTranslation") !== "false";
    const linkedTts = resolveGeminiTtsModelOrder({ listenModelProfileRaw: profile });

    const startKeylessWhisperLive = (
      requestedTier: WhisperModelTier,
      allowHybridGeminiTranslate = false
    ) => {
      const liveSessionKey = `live_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      const tierLabel =
        requestedTier === "auto"
          ? "OpenAI Whisper Auto (large-v3 / turbo / base · គ្មាន API Key)"
          : `OpenAI ${requestedTier} (គ្មាន API Key)`;
      let closedLive = false;
      let preRollFrames: Float32Array[] = [];
      let pcmFrames: Float32Array[] = [];
      let totalSamples = 0;
      let speechActive = false;
      let silenceSamples = 0;
      let flushQueue = Promise.resolve();

      const flushUtterancePcm = () => {
        if (closedLive || pcmFrames.length === 0 || totalSamples < 4800) {
          pcmFrames = [];
          totalSamples = 0;
          speechActive = false;
          silenceSamples = 0;
          return;
        }
        const frames = pcmFrames;
        const len = totalSamples;
        pcmFrames = [];
        totalSamples = 0;
        speechActive = false;
        silenceSamples = 0;

        flushQueue = flushQueue.then(async () => {
          if (closedLive) return;
          // Pad short utterances slightly on both edges so Whisper does not clip initial/final syllables
          const edgePad = len < 16000 ? 1600 : 800;
          const merged = new Float32Array(len + edgePad * 2);
          let off = edgePad;
          for (const f of frames) {
            merged.set(f, off);
            off += f.length;
          }
          const durSec = Number((merged.length / 16000).toFixed(2));
          sendWs({ type: "interaction_status", status: "IDLE" });
          sendWs({ type: "interim", text: `កំពុងបម្លែងសំឡេង (${requestedTier})...` });
          try {
            const stt = await transcribeAudioKeyless({
              pcm: merged,
              durationSec: durSec,
              language: liveLang,
              sessionKey: liveSessionKey,
              modelMode: "fast",
              whisperModel: requestedTier,
              diarize: false,
              longPhraseMode: false,
              translateTo: allowTranslation ? "km" : "none",
              customBatchTranslator:
                allowTranslation && allowHybridGeminiTranslate
                  ? createWhisperWordByWordTranslator("fast", "modern")
                  : undefined,
            });
            for (const seg of stt.segments) {
              const orig = sanitizeTranscriptText(seg.text);
              if (!orig) continue;
              const segDur = Math.max(0.8, Number((seg.endSec - seg.startSec).toFixed(2)));
              const phraseList = splitIntoNonOverlappingPhrases(orig);
              if (phraseList.length <= 1) {
                const km = allowTranslation
                  ? normalizeFaithfulKhmerTranslation(
                      orig,
                      sanitizeTranscriptText(stripStrayThaiFromKhmer(seg.translatedText || orig)),
                      "km"
                    )
                  : "";
                sendWs({
                  type: "cue_final",
                  originalText: orig,
                  khmerText: km,
                  ...(seg.wordPairs && seg.wordPairs.length > 0 ? { wordPairs: seg.wordPairs } : {}),
                  speakerGender: seg.speakerGender,
                  emotion: "natural",
                  durationSec: Math.max(1.0, segDur),
                  resolvedModel: stt.modelUsed,
                  linkedTtsModel: linkedTts.primaryTtsModel,
                });
              } else {
                const totalChars = Math.max(1, phraseList.reduce((acc, p) => acc + p.length, 0));
                for (const phrase of phraseList) {
                  const shareDur = Number(
                    Math.max(0.7, (phrase.length / totalChars) * segDur).toFixed(2)
                  );
                  let km = "";
                  let wordPairs: SttWordPair[] | undefined;
                  if (allowTranslation) {
                    const tr = await segmentAndTranslateWordByWordKeyless(phrase, liveLang, "km");
                    km = tr.khmerText;
                    wordPairs = tr.wordPairs;
                  }
                  sendWs({
                    type: "cue_final",
                    originalText: phrase,
                    khmerText: km,
                    ...(wordPairs && wordPairs.length > 0 ? { wordPairs } : {}),
                    speakerGender: seg.speakerGender,
                    emotion: "natural",
                    durationSec: shareDur,
                    resolvedModel: stt.modelUsed,
                    linkedTtsModel: linkedTts.primaryTtsModel,
                  });
                }
              }
            }
          } catch (err) {
            sendWs({
              type: "error",
              message: parseFriendlyApiError(err).message,
            });
          } finally {
            sendWs({ type: "interim", text: "" });
          }
        });
      };

      void connectKeylessWhisper(requestedTier, "fast")
        .then((conn) => {
          if (closedLive) return;
          sendWs({
            type: "ready",
            profile,
            resolvedModel: conn.repoId,
            routeLabel: `${tierLabel} · ${conn.tier}`,
            linkedTtsModel: linkedTts.primaryTtsModel,
          });
        })
        .catch((err) => {
          if (closedLive) return;
          sendWs({
            type: "error",
            message: parseFriendlyApiError(err).message,
          });
        });

      clientWs.on("message", (raw) => {
        if (closedLive) return;
        try {
          const msg = JSON.parse(raw.toString()) as {
            type?: string;
            audio?: string;
            allowTranslation?: boolean;
          };
          if (msg.type === "audio" && msg.audio) {
            const buf = Buffer.from(msg.audio, "base64");
            const samples = Math.floor(buf.length / 2);
            if (samples <= 0) return;
            const f32 = new Float32Array(samples);
            let sumSq = 0;
            for (let i = 0; i < samples; i++) {
              const v = buf.readInt16LE(i * 2) / 32768;
              f32[i] = v;
              sumSq += v * v;
            }
            const rms = Math.sqrt(sumSq / samples);
            if (rms >= 0.015) {
              if (!speechActive) {
                speechActive = true;
                for (const pre of preRollFrames) {
                  pcmFrames.push(pre);
                  totalSamples += pre.length;
                }
                preRollFrames = [];
                sendWs({ type: "interaction_status", status: "IN_PROGRESS" });
                sendWs({ type: "interim", text: "កំពុងស្តាប់ (OpenAI Whisper)..." });
              }
              silenceSamples = 0;
              pcmFrames.push(f32);
              totalSamples += samples;
            } else if (speechActive) {
              silenceSamples += samples;
              pcmFrames.push(f32);
              totalSamples += samples;
              if (silenceSamples >= 11200) {
                flushUtterancePcm();
              }
            } else {
              preRollFrames.push(f32);
              if (preRollFrames.length > 3) {
                preRollFrames.shift();
              }
            }
            if (totalSamples >= 16000 * 9) {
              flushUtterancePcm();
            }
          } else if (msg.type === "config" && typeof msg.allowTranslation === "boolean") {
            allowTranslation = msg.allowTranslation;
          } else if (msg.type === "flush") {
            flushUtterancePcm();
          }
        } catch {
          // ignore malformed frames
        }
      });

      clientWs.on("close", () => {
        closedLive = true;
        preRollFrames = [];
        pcmFrames = [];
        totalSamples = 0;
      });
    };

    const isStrictGeminiLive = isPureGeminiProfile(profile);
    const isStrictWhisperLive = isPureWhisperProfile(profile);
    const isStrictVoiceTyping = isGoogleVoiceTypingProfile(profile);

    if (isStrictVoiceTyping) {
      sendWs({
        type: "error",
        message:
          "Google Docs Voice Typing ប្រើ Google Web Speech ផ្ទាល់នៅលើ Browser — មិនភ្ជាប់តាម Whisper/Gemini Live ទេ។",
      });
      clientWs.close();
      return;
    }

    if (isStrictWhisperLive) {
      startKeylessWhisperLive(resolveWhisperTierFromProfile(profile), false);
      return;
    }

    if (!getGeminiApiKey()) {
      if (isStrictGeminiLive) {
        sendWs({
          type: "error",
          message:
            "ម៉ូដែល Gemini Live សុទ្ធ ត្រូវការ GEMINI_API_KEY — មិនប្តូរ ឬលាយជាមួយ OpenAI Whisper ទេ។ សូមជ្រើស OpenAI Whisper ដោយឡែក ប្រសិនបើមិនប្រើ API Key។",
        });
        clientWs.close();
        return;
      }
      startKeylessWhisperLive("auto", false);
      return;
    }

    type LiveSpec = {
      model: "gemini-4-live" | "gemini-4-live-translate" | "gemini-3.5-transcribe-live";
      routeLabel: string;
      config: Record<string, unknown>;
    };

    const buildLiveSpec = (targetProfile: string): LiveSpec => {
      if (!allowTranslation) {
        return {
          model: "gemini-3.5-transcribe-live",
          routeLabel: "Gemini 3.5 Transcribe Live · ហាមបកប្រែ",
          config: {
            responseModalities: [Modality.TEXT],
            inputAudioTranscription: {
              languageCodes: [],
            },
          },
        };
      }
      switch (targetProfile) {
        case "gemini_3_5_transcribe_live":
          return {
            model: "gemini-3.5-transcribe-live",
            routeLabel: "Gemini 3.5 Transcribe Live",
            config: {
              responseModalities: [Modality.TEXT],
              inputAudioTranscription: {
                languageCodes: [],
              },
            },
          };
        case "gemini_4_live_translate":
        case "gemini_3_5_live_translate":
          return {
            model: "gemini-4-live-translate",
            routeLabel:
              targetProfile === "gemini_3_5_live_translate"
                ? "Gemini 3.5 Live Translate"
                : "Gemini 4 Live Translate",
            config: {
              responseModalities: [Modality.AUDIO],
              inputAudioTranscription: {},
              outputAudioTranscription: {},
              translationConfig: {
                targetLanguageCode: "km",
                echoTargetLanguage: false,
              },
            },
          };
        case "gemini_3_8_live_thinking":
          return {
            model: "gemini-4-live",
            routeLabel: "Gemini 3.8 Live Extended Thinking",
            config: {
              responseModalities: [Modality.AUDIO],
              thinkingConfig: { thinkingLevel: ThinkingLevel.HIGH },
              inputAudioTranscription: {},
              outputAudioTranscription: {},
              systemInstruction: `You are a Khmer drama live listening & dubbing assistant (${getDramaGenrePrompt(
                genre
              )}). Listen carefully and respond briefly with natural spoken Cambodian Khmer dubbing translation.`,
            },
          };
        case "gemini_2_5_flash_native_audio":
          return {
            model: "gemini-4-live",
            routeLabel: "Gemini 2.5 Flash Native Audio Dialog",
            config: {
              responseModalities: [Modality.AUDIO],
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              inputAudioTranscription: {},
              outputAudioTranscription: {},
              systemInstruction: `Respond as an intimate native-audio conversational Khmer dialog interpreter (${getDramaGenrePrompt(
                genre
              )}). Keep every line warm, expressive, and natural for immediate Khmer dubbing.`,
            },
          };
        case "gemini_robotics_er_2_preview":
          return {
            model: "gemini-4-live",
            routeLabel: "Gemini Robotics ER 2 Preview",
            config: {
              responseModalities: [Modality.AUDIO],
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              inputAudioTranscription: {},
              outputAudioTranscription: {},
              systemInstruction: `Listen with embodied scene-and-action reasoning (${getDramaGenrePrompt(
                genre
              )}). Translate spoken lines and implied scene cues concisely into natural Cambodian Khmer voiceover.`,
            },
          };
        case "gemini_4_live":
        case "gemini_3_8_live":
        case "gemini_3_flash_live":
          return {
            model: "gemini-4-live",
            routeLabel:
              targetProfile === "gemini_3_flash_live"
                ? "Gemini 3 Flash Live"
                : targetProfile === "gemini_3_8_live"
                ? "Gemini 3.8 Live"
                : "Gemini 4 Live",
            config: {
              responseModalities: [Modality.AUDIO],
              thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
              inputAudioTranscription: {},
              outputAudioTranscription: {},
              systemInstruction: `Listen to incoming speech and translate each phrase concisely into natural spoken Cambodian Khmer dubbing (${getDramaGenrePrompt(
                genre
              )}).`,
            },
          };
        case "smart_auto":
        default:
          return monitorAudio
            ? {
                model: "gemini-4-live-translate",
                routeLabel: "Smart Auto · Gemini 4 Live Translate",
                config: {
                  responseModalities: [Modality.AUDIO],
                  inputAudioTranscription: {},
                  outputAudioTranscription: {},
                  translationConfig: {
                    targetLanguageCode: "km",
                    echoTargetLanguage: false,
                  },
                },
              }
            : {
                model: "gemini-3.5-transcribe-live",
                routeLabel: "Smart Auto · Gemini 3.5 Transcribe Live",
                config: {
                  responseModalities: [Modality.TEXT],
                  inputAudioTranscription: {
                    languageCodes: [],
                  },
                },
              };
      }
    };

    let activeSession: Awaited<ReturnType<ReturnType<typeof getLiveAi>["live"]["connect"]>> | null = null;
    let isDisposed = false;
    let pendingInputText = "";
    let pendingOutputText = "";
    let phraseTimer: ReturnType<typeof setTimeout> | null = null;
    let phraseStartMs = Date.now();
    let activeSpec = buildLiveSpec(profile);
    const recentLiveApiTurns: Array<{ originalText: string; khmerText?: string }> = [];

    const commitBufferedPhrase = async () => {
      if (phraseTimer) {
        clearTimeout(phraseTimer);
        phraseTimer = null;
      }
      const orig = pendingInputText.trim();
      const out = pendingOutputText.trim();
      pendingInputText = "";
      pendingOutputText = "";
      if (!orig && !out) return;

      const durSec = Math.max(1.2, Math.min(12, (Date.now() - phraseStartMs) / 1000));
      phraseStartMs = Date.now();

      if (!allowTranslation) {
        sendWs({
          type: "cue_final",
          originalText: orig || out,
          khmerText: "",
          durationSec: Number(durSec.toFixed(2)),
          resolvedModel: activeSpec.model,
          linkedTtsModel: linkedTts.primaryTtsModel,
        });
        return;
      }

      if (out) {
        const cleanOut = polishKhmerDramaPhrasing(stripStrayThaiFromKhmer(out)) || out;
        recentLiveApiTurns.push({ originalText: orig || cleanOut, khmerText: cleanOut });
        if (recentLiveApiTurns.length > 5) recentLiveApiTurns.shift();
        sendWs({
          type: "cue_final",
          originalText: orig || cleanOut,
          khmerText: cleanOut,
          durationSec: Number(durSec.toFixed(2)),
          resolvedModel: activeSpec.model,
          linkedTtsModel: linkedTts.primaryTtsModel,
        });
        return;
      }

      const translated = await translateLivePhraseToKhmer(
        orig,
        genre,
        recentLiveApiTurns.slice(-4)
      );
      const cleanKm = translated.khmerText || orig;
      recentLiveApiTurns.push({ originalText: orig, khmerText: cleanKm });
      if (recentLiveApiTurns.length > 5) recentLiveApiTurns.shift();
      sendWs({
        type: "cue_final",
        originalText: orig,
        khmerText: cleanKm,
        emotion: translated.emotion,
        durationSec: Number(durSec.toFixed(2)),
        resolvedModel: activeSpec.model,
        linkedTtsModel: linkedTts.primaryTtsModel,
      });
    };

    const schedulePhraseCommit = () => {
      if (phraseTimer) clearTimeout(phraseTimer);
      phraseTimer = setTimeout(() => {
        void commitBufferedPhrase();
      }, 1450);
    };

    const connectLive = async (spec: LiveSpec) => {
      return getLiveAi().live.connect({
        model: spec.model,
        config: spec.config,
        callbacks: {
          onmessage: (message: LiveServerMessage) => {
            if (isDisposed) return;
            const content = message.serverContent;
            if (content?.interimInputTranscription?.text) {
              if (!pendingInputText) phraseStartMs = Date.now();
              sendWs({
                type: "interim",
                text: `${pendingInputText} ${content.interimInputTranscription.text}`.trim(),
              });
            }
            if (content?.inputTranscription?.text) {
              if (!pendingInputText) phraseStartMs = Date.now();
              pendingInputText = `${pendingInputText} ${content.inputTranscription.text}`.trim();
              sendWs({
                type: "transcript",
                text: pendingInputText,
              });
              schedulePhraseCommit();
            }
            if (content?.outputTranscription?.text && allowTranslation) {
              pendingOutputText = `${pendingOutputText} ${content.outputTranscription.text}`.trim();
              sendWs({
                type: "output_transcript",
                text: pendingOutputText,
              });
            }
            for (const part of content?.modelTurn?.parts ?? []) {
              if (part.inlineData?.data && monitorAudio && allowTranslation) {
                sendWs({ type: "audio", data: part.inlineData.data });
              }
            }
            if (content?.interrupted) {
              sendWs({ type: "interrupted" });
            }
            const status = content?.interactionStatus;
            if (status === InteractionStatus.IN_PROGRESS || status === InteractionStatus.IDLE) {
              sendWs({
                type: "interaction_status",
                status: status === InteractionStatus.IN_PROGRESS ? "IN_PROGRESS" : "IDLE",
              });
            }
            if (
              content?.turnComplete &&
              (pendingInputText || (allowTranslation && pendingOutputText))
            ) {
              if (
                !status ||
                status === InteractionStatus.IDLE
              ) {
                void commitBufferedPhrase();
              }
            }
          },
          onerror: (errEvent) => {
            if (isDisposed) return;
            if (isProjectTierUnavailableError(errEvent)) {
              markAllGeminiModelsUnavailable();
            }
            const formatted = parseFriendlyApiError(
              errEvent instanceof Error
                ? errEvent
                : (errEvent as { message?: string })?.message || "Gemini Live stream error."
            );
            sendWs({ type: "error", message: formatted.message });
          },
          onclose: () => {
            if (!isDisposed) {
              void commitBufferedPhrase();
            }
          },
        },
      });
    };

    try {
      try {
        activeSession = await connectLive(activeSpec);
      } catch (primaryErr) {
        if (
          (profile === "smart_auto" || !allowTranslation) &&
          activeSpec.model !== "gemini-4-live"
        ) {
          activeSpec = {
            model: "gemini-4-live",
            routeLabel: allowTranslation
              ? "Smart Auto · Gemini 4 Live"
              : "Gemini 4 Live · ហាមបកប្រែ",
            config: allowTranslation
              ? {
                  responseModalities: [Modality.AUDIO],
                  thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
                  inputAudioTranscription: {},
                  outputAudioTranscription: {},
                  systemInstruction: `Listen to incoming speech and translate each phrase concisely into natural spoken Cambodian Khmer dubbing (${getDramaGenrePrompt(
                    genre
                  )}).`,
                }
              : {
                  responseModalities: [Modality.AUDIO],
                  thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
                  inputAudioTranscription: {},
                  systemInstruction:
                    "Listen and transcribe spoken dialogue accurately in the original language only. Do NOT translate into Khmer.",
                },
          };
          activeSession = await connectLive(activeSpec);
        } else {
          throw primaryErr;
        }
      }

      if (isDisposed) {
        activeSession.close();
        return;
      }

      sendWs({
        type: "ready",
        profile,
        resolvedModel: activeSpec.model,
        routeLabel: activeSpec.routeLabel,
        linkedTtsModel: linkedTts.primaryTtsModel,
      });
    } catch (err) {
      if (isProjectTierUnavailableError(err)) {
        markAllGeminiModelsUnavailable();
      }
      if (!isDisposed && !activeSession && profile === "smart_auto") {
        startKeylessWhisperLive("auto", false);
        return;
      }
      const formatted = parseFriendlyApiError(err);
      sendWs({ type: "error", message: formatted.message });
      clientWs.close();
      return;
    }

    clientWs.on("message", (raw) => {
      if (isDisposed || !activeSession) return;
      try {
        const msg = JSON.parse(raw.toString()) as {
          type?: string;
          audio?: string;
          monitorAudio?: boolean;
          allowTranslation?: boolean;
        };
        if (msg.type === "audio" && msg.audio) {
          activeSession.sendRealtimeInput({
            audio: { data: msg.audio, mimeType: "audio/pcm;rate=16000" },
          });
        } else if (msg.type === "config") {
          if (typeof msg.monitorAudio === "boolean") {
            monitorAudio = msg.monitorAudio;
          }
          if (typeof msg.allowTranslation === "boolean") {
            allowTranslation = msg.allowTranslation;
            if (!allowTranslation) {
              pendingOutputText = "";
            }
          }
        } else if (msg.type === "flush") {
          void commitBufferedPhrase();
        }
      } catch {
        // ignore invalid client frames
      }
    });

    clientWs.on("close", () => {
      isDisposed = true;
      if (phraseTimer) {
        clearTimeout(phraseTimer);
        phraseTimer = null;
      }
      if (activeSession) {
        try {
          activeSession.close();
        } catch {
          // ignore
        }
        activeSession = null;
      }
    });
  });

  httpServer.listen(PORT, "0.0.0.0", () => {
    console.log(`ApsaraDub 8K Studio running on http://0.0.0.0:${PORT}`);
    const localKhmerModel = inspectLocalVoxCpm2KhmerModel();
    if (localKhmerModel.ready) {
      console.log(
        `[VoxCPM2-khmer] Local model ready at ${VOXCPM2_KHMER_LOCAL_MODEL_DIR} (${localKhmerModel.completedFiles}/${localKhmerModel.totalFiles} files)`
      );
    }
    // Automatically pull ApsaraVox 23 data & voice assets from sasasyha-hash/KiriVox-Khmer-TTS-Video-Studio.git
    void syncApsaraKiriVoxRepo(cacheDir, true)
      .then((status) => {
        console.log(
          `[ApsaraVox 23] Auto-synced ${status.repoSlug} (${status.syncMethod || "cached"}${
            status.commitSha ? ` @ ${status.commitSha}` : ""
          }, ${status.voiceCount ?? 23} voices, ${status.cachedAudioFiles ?? 0} audio files)`
        );
      })
      .catch((err) => {
        console.warn(
          "[ApsaraVox 23] Background auto-sync skipped:",
          err instanceof Error ? err.message : String(err)
        );
      });
    // Automatically pull & connect standalone voxcpm2-khmer-tts + http://127.0.0.1:8765 local bridge
    void syncVoxCpm2KhmerRepo(false, APSARAVOX_LOCAL_URL)
      .then((status) => {
        console.log(
          `[VoxCPM2-khmer] Auto-synced ${status.repoSlug} (${status.syncMethod}${
            status.commitSha ? ` @ ${status.commitSha}` : ""
          }, ${status.syncedFiles.length} files) | Local bridge ${
            status.localBridgeUrl || APSARAVOX_LOCAL_URL
          }: ${status.localBridgeReady ? "CONNECTED" : "waiting (remote ravuthz-voxcpm-km.hf.space ready)"}`
        );
      })
      .catch((err) => {
        console.warn(
          "[VoxCPM2-khmer] Background auto-sync skipped:",
          err instanceof Error ? err.message : String(err)
        );
      });
    if (!getGeminiApiKey()) {
      void connectKeylessWhisper("auto", "fast")
        .then((conn) => {
          console.log(
            `[OpenAI Whisper Keyless] Auto-connected ${conn.tier} (${conn.repoId}, ${conn.dtype})`
          );
        })
        .catch((err) => {
          console.warn(
            "[OpenAI Whisper Keyless] Background auto-connect skipped:",
            err instanceof Error ? err.message : String(err)
          );
        });
    }
  });
}

createApp();
