export type ListenEngineFamily = "gemini" | "whisper" | "voice_typing" | "auto";

export type OpenAiWhisperTier =
  | "auto"
  | "whisper-large-v3"
  | "whisper-turbo"
  | "whisper-base";

export const PURE_GEMINI_PROFILE_KEYS = [
  "gemini_4_live",
  "gemini_4_live_translate",
  "gemini_3_8_live",
  "gemini_3_8_live_thinking",
  "gemini_3_5_transcribe_live",
  "gemini_3_5_live_translate",
  "gemini_3_flash_live",
  "gemini_2_5_flash_native_audio",
  "gemini_robotics_er_2_preview",
] as const;

export const PURE_WHISPER_PROFILE_KEYS = [
  "khmer_whisper_keyless",
  "whisper_large_v3",
  "whisper_turbo",
  "whisper_base",
] as const;

export type PureGeminiProfileKey = (typeof PURE_GEMINI_PROFILE_KEYS)[number];
export type PureWhisperProfileKey = (typeof PURE_WHISPER_PROFILE_KEYS)[number];

const PURE_GEMINI_SET = new Set<string>(PURE_GEMINI_PROFILE_KEYS);
const PURE_WHISPER_SET = new Set<string>(PURE_WHISPER_PROFILE_KEYS);

export function normalizeListenProfileKey(profile: unknown): string {
  const clean = String(profile || "smart_auto").trim();
  return clean || "smart_auto";
}

export function isPureGeminiProfile(profile: unknown): boolean {
  return PURE_GEMINI_SET.has(normalizeListenProfileKey(profile));
}

export function isPureWhisperProfile(profile: unknown): boolean {
  return PURE_WHISPER_SET.has(normalizeListenProfileKey(profile));
}

export function isGoogleVoiceTypingProfile(profile: unknown): boolean {
  return normalizeListenProfileKey(profile) === "google_docs_voice_typing";
}

export function isSmartAutoProfile(profile: unknown): boolean {
  const key = normalizeListenProfileKey(profile);
  return (
    !PURE_GEMINI_SET.has(key) &&
    !PURE_WHISPER_SET.has(key) &&
    key !== "google_docs_voice_typing"
  );
}

export function getListenEngineFamily(profile: unknown): ListenEngineFamily {
  if (isPureGeminiProfile(profile)) return "gemini";
  if (isPureWhisperProfile(profile)) return "whisper";
  if (isGoogleVoiceTypingProfile(profile)) return "voice_typing";
  return "auto";
}

export function resolveWhisperTierFromProfileKey(profile: unknown): OpenAiWhisperTier {
  const key = normalizeListenProfileKey(profile);
  if (key === "whisper_large_v3") return "whisper-large-v3";
  if (key === "whisper_turbo") return "whisper-turbo";
  if (key === "whisper_base") return "whisper-base";
  return "auto";
}

export function shouldAllowKeylessFallbackForProfile(profile: unknown): boolean {
  return isSmartAutoProfile(profile);
}

export type ServerAudioEngineRoute =
  | "gemini_pure"
  | "gemini_missing_key_error"
  | "whisper_pure"
  | "voice_typing_unsupported_file"
  | "smart_auto_gemini"
  | "smart_auto_whisper";

export function resolveServerAudioEngineRoute(params: {
  profile: unknown;
  useKeyless?: boolean;
  hasGeminiKey: boolean;
  allGeminiModelsCoolingDown?: boolean;
}): ServerAudioEngineRoute {
  const family = getListenEngineFamily(params.profile);
  if (family === "gemini") {
    return params.hasGeminiKey ? "gemini_pure" : "gemini_missing_key_error";
  }
  if (family === "whisper") {
    return "whisper_pure";
  }
  if (family === "voice_typing") {
    return "voice_typing_unsupported_file";
  }
  if (
    Boolean(params.useKeyless) ||
    !params.hasGeminiKey ||
    Boolean(params.allGeminiModelsCoolingDown)
  ) {
    return "smart_auto_whisper";
  }
  return "smart_auto_gemini";
}
