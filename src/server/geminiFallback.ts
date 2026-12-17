export type GeminiStudioModel = "gemini-3.5-flash-lite" | "gemini-4-hydrogen";

export const GEMINI_FLASH_LITE_MODEL: GeminiStudioModel = "gemini-3.5-flash-lite";
export const GEMINI_HYDROGEN_MODEL: GeminiStudioModel = "gemini-4-hydrogen";
export const GEMINI_TRANSCRIBE_MODEL = "gemini-3.5-transcribe" as const;

export const DEFAULT_QUOTA_COOLDOWN_MS = 15 * 60 * 1000;

export function isDailyQuotaError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /GenerateRequestsPerDay|PerDay|quotaValue":"10"|quotaValue":"20"|retryDelay":"[0-9]{4,}s/i.test(
    msg
  );
}

export function isProjectTierUnavailableError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /free tier is not available for this project|set up billing to upgrade to the paid tier|project-unavailable|មិនទាន់បើកដំណើរការ Gemini API ឥតគិតថ្លៃ/i.test(
    msg
  );
}

export function isMissingGeminiKeyError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /GEMINI_API_KEY is missing|GEMINI_API_KEY is not configured|មិនទាន់បានកំណត់ GEMINI_API_KEY/i.test(
    msg
  );
}

export function isAuthKeyError(err: unknown): boolean {
  if (isProjectTierUnavailableError(err)) {
    return false;
  }
  const msg = err instanceof Error ? err.message : String(err);
  return /API_KEY_INVALID|PERMISSION_DENIED|API key not valid|GEMINI_API_KEY is missing/i.test(
    msg
  );
}

export function isQuotaOrUnavailableError(err: unknown): boolean {
  if (isProjectTierUnavailableError(err)) {
    return true;
  }
  const msg = err instanceof Error ? err.message : String(err);
  return /429|RESOURCE_EXHAUSTED|quota|503|UNAVAILABLE|ZeroGPU|high demand|504|DEADLINE_EXCEEDED|Deadline expired|timeout|timed out|not configured/i.test(
    msg
  );
}

export function shouldFallbackFromGeminiTtsError(err: unknown): boolean {
  if (
    isMissingGeminiKeyError(err) ||
    isAuthKeyError(err) ||
    isProjectTierUnavailableError(err) ||
    isQuotaOrUnavailableError(err)
  ) {
    return true;
  }
  const msg = err instanceof Error ? err.message : String(err);
  return /empty audio|empty buffer|404|NOT_FOUND|fetch failed|ECONNRESET|ETIMEDOUT/i.test(
    msg
  );
}

export function extractQuotaModelName(err: unknown): string | null {
  const msg = err instanceof Error ? err.message : String(err);
  const jsonModelMatch =
    msg.match(/"model"\s*:\s*"([a-z0-9._-]+)"/i) ||
    msg.match(/\\"model\\"\s*:\s*\\"([a-z0-9._-]+)\\"/i) ||
    msg.match(/model:\s*([a-z0-9._-]+)/i);
  return jsonModelMatch?.[1] ? jsonModelMatch[1].trim() : null;
}

export type GeminiBlockReason = "project_unavailable" | "quota";

export class ModelQuotaTracker {
  private readonly cooldownUntilMs = new Map<string, number>();
  private readonly defaultCooldownMs: number;
  private blockReason: GeminiBlockReason | null = null;
  private blockUntilMs = 0;

  constructor(defaultCooldownMs = DEFAULT_QUOTA_COOLDOWN_MS) {
    this.defaultCooldownMs = defaultCooldownMs;
  }

  markDailyQuotaExhausted(
    attemptedModel: string,
    err?: unknown,
    nowMs = Date.now(),
    cooldownMs = this.defaultCooldownMs
  ): void {
    const until = nowMs + Math.max(1000, cooldownMs);
    if (attemptedModel) {
      this.cooldownUntilMs.set(attemptedModel, until);
    }
    const reportedModel = err ? extractQuotaModelName(err) : null;
    if (reportedModel) {
      this.cooldownUntilMs.set(reportedModel, until);
    }
    if (this.blockReason !== "project_unavailable" || nowMs >= this.blockUntilMs) {
      this.blockReason = "quota";
      this.blockUntilMs = Math.max(this.blockUntilMs, until);
    }
  }

  markAllModelsCoolingDown(
    models: readonly string[],
    nowMs = Date.now(),
    cooldownMs = this.defaultCooldownMs,
    reason: GeminiBlockReason = "quota"
  ): void {
    const until = nowMs + Math.max(1000, cooldownMs);
    for (const model of models) {
      if (model) {
        this.cooldownUntilMs.set(model, until);
      }
    }
    if (
      reason === "project_unavailable" ||
      this.blockReason !== "project_unavailable" ||
      nowMs >= this.blockUntilMs
    ) {
      this.blockReason = reason;
      this.blockUntilMs = until;
    }
  }

  getBlockReason(nowMs = Date.now()): GeminiBlockReason | null {
    if (!this.blockReason) return null;
    if (nowMs >= this.blockUntilMs) {
      this.blockReason = null;
      this.blockUntilMs = 0;
      return null;
    }
    return this.blockReason;
  }

  isProjectUnavailable(nowMs = Date.now()): boolean {
    return this.getBlockReason(nowMs) === "project_unavailable";
  }

  isCoolingDown(model: string, nowMs = Date.now()): boolean {
    const until = this.cooldownUntilMs.get(model);
    if (!until) return false;
    if (nowMs >= until) {
      this.cooldownUntilMs.delete(model);
      if (this.cooldownUntilMs.size === 0 && nowMs >= this.blockUntilMs) {
        this.blockReason = null;
        this.blockUntilMs = 0;
      }
      return false;
    }
    return true;
  }

  clear(model?: string): void {
    if (model) {
      this.cooldownUntilMs.delete(model);
      if (this.cooldownUntilMs.size === 0) {
        this.blockReason = null;
        this.blockUntilMs = 0;
      }
    } else {
      this.cooldownUntilMs.clear();
      this.blockReason = null;
      this.blockUntilMs = 0;
    }
  }
}

export interface StudioFileModelRoute {
  profile: string;
  primaryModel: GeminiStudioModel;
  backupModel: GeminiStudioModel;
  useTranscribePrepass: boolean;
  preferredThinkingLevel: "MINIMAL" | "LOW" | "MEDIUM";
  allGeminiModelsCoolingDown: boolean;
}

export function resolveStudioFileModelRoute(params: {
  modelProfileRaw?: unknown;
  speedModeRaw?: unknown;
  tracker?: ModelQuotaTracker;
  nowMs?: number;
}): StudioFileModelRoute {
  const profile = String(params.modelProfileRaw || "smart_auto");
  const speedMode = String(params.speedModeRaw || "lightning");
  const isAccurate = speedMode === "accurate";
  const nowMs = params.nowMs ?? Date.now();

  let primaryModel: GeminiStudioModel = isAccurate
    ? GEMINI_HYDROGEN_MODEL
    : GEMINI_FLASH_LITE_MODEL;
  let backupModel: GeminiStudioModel = isAccurate
    ? GEMINI_FLASH_LITE_MODEL
    : GEMINI_HYDROGEN_MODEL;
  let useTranscribePrepass = false;
  let preferredThinkingLevel: "MINIMAL" | "LOW" | "MEDIUM" =
    primaryModel === GEMINI_FLASH_LITE_MODEL ? "MINIMAL" : "LOW";

  switch (profile) {
    case "gemini_3_5_transcribe_live":
      useTranscribePrepass = true;
      primaryModel = isAccurate ? GEMINI_HYDROGEN_MODEL : GEMINI_FLASH_LITE_MODEL;
      backupModel = isAccurate ? GEMINI_FLASH_LITE_MODEL : GEMINI_HYDROGEN_MODEL;
      break;
    case "gemini_3_8_live_thinking":
      primaryModel = GEMINI_HYDROGEN_MODEL;
      backupModel = GEMINI_FLASH_LITE_MODEL;
      preferredThinkingLevel = "MEDIUM";
      break;
    case "gemini_4_live":
    case "gemini_4_live_translate":
    case "gemini_3_8_live":
    case "gemini_2_5_flash_native_audio":
    case "gemini_robotics_er_2_preview":
      primaryModel = GEMINI_HYDROGEN_MODEL;
      backupModel = GEMINI_FLASH_LITE_MODEL;
      preferredThinkingLevel = "LOW";
      break;
    case "gemini_3_flash_live":
    case "gemini_3_5_live_translate":
      primaryModel = GEMINI_FLASH_LITE_MODEL;
      backupModel = GEMINI_HYDROGEN_MODEL;
      preferredThinkingLevel = "MINIMAL";
      break;
    case "smart_auto":
    default:
      break;
  }

  const primaryCooling = params.tracker?.isCoolingDown(primaryModel, nowMs) ?? false;
  const backupCooling = params.tracker?.isCoolingDown(backupModel, nowMs) ?? false;

  if (useTranscribePrepass && params.tracker?.isCoolingDown(GEMINI_TRANSCRIBE_MODEL, nowMs)) {
    useTranscribePrepass = false;
  }

  if (primaryCooling && !backupCooling) {
    const prevPrimary = primaryModel;
    primaryModel = backupModel;
    backupModel = prevPrimary;
    if (primaryModel === GEMINI_FLASH_LITE_MODEL) {
      preferredThinkingLevel = "MINIMAL";
    }
  }

  return {
    profile,
    primaryModel,
    backupModel,
    useTranscribePrepass,
    preferredThinkingLevel,
    allGeminiModelsCoolingDown: primaryCooling && backupCooling,
  };
}

export type GeminiTtsModelId =
  | "gemini-3.8-flash-tts"
  | "gemini-3.8-flash-lite-tts";

export const GEMINI_FLASH_TTS_MODEL: GeminiTtsModelId = "gemini-3.8-flash-tts";
export const GEMINI_FLASH_LITE_TTS_MODEL: GeminiTtsModelId =
  "gemini-3.8-flash-lite-tts";

export interface GeminiTtsModelResolution {
  primaryTtsModel: GeminiTtsModelId;
  backupTtsModel: GeminiTtsModelId;
  linkedLiveProfile: string;
  linkedLiveLabel: string;
  liveStyleHint: string;
}

const LIVE_PROFILE_TO_TTS_LINK: Record<
  string,
  {
    label: string;
    defaultTtsModel: GeminiTtsModelId;
    styleHint: string;
  }
> = {
  gemini_4_live: {
    label: "Gemini 4 Live",
    defaultTtsModel: GEMINI_FLASH_TTS_MODEL,
    styleHint:
      "Expressive Gemini 4 Live native conversational pacing with lifelike breaths",
  },
  gemini_4_live_translate: {
    label: "Gemini 4 Live Translate",
    defaultTtsModel: GEMINI_FLASH_TTS_MODEL,
    styleHint:
      "Natural bilingual interpreter dubbing cadence with smooth emotional continuity",
  },
  gemini_3_8_live: {
    label: "Gemini 3.8 Live",
    defaultTtsModel: GEMINI_FLASH_TTS_MODEL,
    styleHint: "Smooth character-consistent Gemini 3.8 dialogue delivery",
  },
  gemini_3_8_live_thinking: {
    label: "Gemini 3.8 Live Extended Thinking",
    defaultTtsModel: GEMINI_FLASH_TTS_MODEL,
    styleHint:
      "Thoughtful, emotionally nuanced dramatic storytelling cadence",
  },
  gemini_3_5_transcribe_live: {
    label: "Gemini 3.5 Transcribe Live",
    defaultTtsModel: GEMINI_FLASH_LITE_TTS_MODEL,
    styleHint: "Crisp, high-clarity rapid voiceover articulation",
  },
  gemini_3_5_live_translate: {
    label: "Gemini 3.5 Live Translate",
    defaultTtsModel: GEMINI_FLASH_LITE_TTS_MODEL,
    styleHint: "Fast responsive live speech translation voiceover",
  },
  gemini_3_flash_live: {
    label: "Gemini 3 Flash Live",
    defaultTtsModel: GEMINI_FLASH_LITE_TTS_MODEL,
    styleHint: "Energetic low-latency fast-paced dialogue delivery",
  },
  gemini_2_5_flash_native_audio: {
    label: "Gemini 2.5 Flash Native Audio Dialog",
    defaultTtsModel: GEMINI_FLASH_TTS_MODEL,
    styleHint:
      "Intimate native audio dialog style with warm breathing and expressive inflections",
  },
  gemini_robotics_er_2_preview: {
    label: "Gemini Robotics ER 2 Preview",
    defaultTtsModel: GEMINI_FLASH_TTS_MODEL,
    styleHint:
      "Clear, attentive spatial narrator and action-aware voice delivery",
  },
  khmer_whisper_keyless: {
    label: "OpenAI Whisper Auto (Keyless)",
    defaultTtsModel: GEMINI_FLASH_LITE_TTS_MODEL,
    styleHint: "Clear natural Khmer dialogue delivery",
  },
  whisper_large_v3: {
    label: "OpenAI Whisper Large-v3 (Keyless)",
    defaultTtsModel: GEMINI_FLASH_TTS_MODEL,
    styleHint: "High-accuracy dramatic Khmer dubbing pacing",
  },
  whisper_turbo: {
    label: "OpenAI Whisper Turbo (Keyless)",
    defaultTtsModel: GEMINI_FLASH_LITE_TTS_MODEL,
    styleHint: "Fast balanced conversational Khmer dialogue delivery",
  },
  whisper_base: {
    label: "OpenAI Whisper Base (Keyless)",
    defaultTtsModel: GEMINI_FLASH_LITE_TTS_MODEL,
    styleHint: "Rapid lightweight Khmer voiceover delivery",
  },
  smart_auto: {
    label: "Smart Auto (Gemini Live)",
    defaultTtsModel: GEMINI_FLASH_TTS_MODEL,
    styleHint: "Balanced natural conversational Khmer drama dubbing",
  },
};

export function resolveGeminiTtsModelOrder(params: {
  geminiTtsModelRaw?: unknown;
  listenModelProfileRaw?: unknown;
}): GeminiTtsModelResolution {
  const rawProfile = String(params.listenModelProfileRaw || "smart_auto").trim();
  const linked =
    LIVE_PROFILE_TO_TTS_LINK[rawProfile] || LIVE_PROFILE_TO_TTS_LINK.smart_auto;
  const linkedLiveProfile = LIVE_PROFILE_TO_TTS_LINK[rawProfile]
    ? rawProfile
    : "smart_auto";

  const requestedModel = String(params.geminiTtsModelRaw || "auto").trim();
  let primaryTtsModel: GeminiTtsModelId = linked.defaultTtsModel;
  if (requestedModel === GEMINI_FLASH_TTS_MODEL) {
    primaryTtsModel = GEMINI_FLASH_TTS_MODEL;
  } else if (requestedModel === GEMINI_FLASH_LITE_TTS_MODEL) {
    primaryTtsModel = GEMINI_FLASH_LITE_TTS_MODEL;
  }

  const backupTtsModel: GeminiTtsModelId =
    primaryTtsModel === GEMINI_FLASH_TTS_MODEL
      ? GEMINI_FLASH_LITE_TTS_MODEL
      : GEMINI_FLASH_TTS_MODEL;

  return {
    primaryTtsModel,
    backupTtsModel,
    linkedLiveProfile,
    linkedLiveLabel: linked.label,
    liveStyleHint: linked.styleHint,
  };
}

export interface ExecuteFallbackOptions<T> {
  primaryModel: GeminiStudioModel;
  backupModel: GeminiStudioModel;
  tracker?: ModelQuotaTracker;
  nowMs?: () => number;
  allowKeylessFallback?: boolean;
  isAborted?: () => boolean;
  canRetryAfterPrimaryError?: () => boolean;
  canFallbackKeylessAfterBackupError?: () => boolean;
  invokeModel: (model: GeminiStudioModel) => Promise<T>;
  runKeylessFallback?: (causeErr?: unknown) => Promise<T>;
  onSwitchModel?: (
    fromModel: GeminiStudioModel,
    toModel: GeminiStudioModel,
    err: unknown
  ) => void;
  onFallbackKeyless?: (lastModel: GeminiStudioModel, err: unknown) => void;
}

export async function executeWithModelAndKeylessFallback<T>(
  opts: ExecuteFallbackOptions<T>
): Promise<{ result: T; modelUsed: string; usedKeylessFallback: boolean }> {
  const now = opts.nowMs ? opts.nowMs() : Date.now();
  const allowKeyless = opts.allowKeylessFallback !== false;
  const primaryCooling = opts.tracker?.isCoolingDown(opts.primaryModel, now) ?? false;
  const backupCooling = opts.tracker?.isCoolingDown(opts.backupModel, now) ?? false;

  if (primaryCooling && backupCooling) {
    const blockReason = opts.tracker?.getBlockReason(now);
    const blockErr =
      blockReason === "project_unavailable"
        ? new Error(
            allowKeyless
              ? "403: គម្រោង Google AI នេះមិនទាន់បើកដំណើរការ Gemini API ឥតគិតថ្លៃទេ — សូមបើក Billing ក្នុង Google AI Studio ឬប្រើមុខងារ Keyless ជំនួស។"
              : "403: គម្រោង Google AI នេះមិនទាន់បើកដំណើរការ Gemini API ឥតគិតថ្លៃទេ — សូមបើក Billing ក្នុង Google AI Studio ឬប្តូរទៅ OpenAI Whisper សុទ្ធ (គ្មាន API Key)។"
          )
        : new Error(
            "429: ម៉ូដែល Gemini ទាំងអស់កំពុងជាប់ Quota Cooldown — មិនប្តូរទៅ Whisper ទេ ដោយសារអ្នកកំពុងជ្រើស Gemini សុទ្ធ។"
          );
    if (allowKeyless && opts.runKeylessFallback) {
      const keylessResult = await opts.runKeylessFallback(blockErr);
      return {
        result: keylessResult,
        modelUsed: "keyless-fallback",
        usedKeylessFallback: true,
      };
    }
    throw blockErr;
  }

  const orderedModels: GeminiStudioModel[] =
    primaryCooling && !backupCooling
      ? [opts.backupModel, opts.primaryModel]
      : [opts.primaryModel, opts.backupModel];
  const uniqueModels = Array.from(new Set(orderedModels));

  let lastErr: unknown;
  for (let i = 0; i < uniqueModels.length; i++) {
    const model = uniqueModels[i];
    if (opts.isAborted?.()) {
      throw lastErr instanceof Error ? lastErr : new Error("Aborted");
    }
    try {
      const result = await opts.invokeModel(model);
      return { result, modelUsed: model, usedKeylessFallback: false };
    } catch (err) {
      lastErr = err;
      if (opts.isAborted?.() || isAuthKeyError(err)) {
        throw err;
      }
      if (isProjectTierUnavailableError(err)) {
        opts.tracker?.markAllModelsCoolingDown(
          [
            GEMINI_FLASH_LITE_MODEL,
            GEMINI_HYDROGEN_MODEL,
            GEMINI_TRANSCRIBE_MODEL,
            opts.primaryModel,
            opts.backupModel,
          ],
          opts.nowMs ? opts.nowMs() : Date.now(),
          undefined,
          "project_unavailable"
        );
        if (
          allowKeyless &&
          opts.runKeylessFallback &&
          (opts.canFallbackKeylessAfterBackupError?.() ?? true)
        ) {
          opts.onFallbackKeyless?.(model, err);
          const keylessResult = await opts.runKeylessFallback(err);
          return {
            result: keylessResult,
            modelUsed: "keyless-fallback",
            usedKeylessFallback: true,
          };
        }
        throw err;
      }
      if (isDailyQuotaError(err)) {
        opts.tracker?.markDailyQuotaExhausted(
          model,
          err,
          opts.nowMs ? opts.nowMs() : Date.now()
        );
      }

      const hasNextModel = i + 1 < uniqueModels.length;
      if (hasNextModel && (opts.canRetryAfterPrimaryError?.() ?? true)) {
        opts.onSwitchModel?.(model, uniqueModels[i + 1], err);
        continue;
      }

      if (
        allowKeyless &&
        opts.runKeylessFallback &&
        isQuotaOrUnavailableError(err) &&
        (opts.canFallbackKeylessAfterBackupError?.() ?? true)
      ) {
        opts.onFallbackKeyless?.(model, err);
        const keylessResult = await opts.runKeylessFallback(err);
        return {
          result: keylessResult,
          modelUsed: "keyless-fallback",
          usedKeylessFallback: true,
        };
      }

      throw err;
    }
  }

  throw lastErr instanceof Error ? lastErr : new Error("Model execution failed.");
}
