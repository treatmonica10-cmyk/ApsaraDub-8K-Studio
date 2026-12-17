import React, { useEffect, useState } from "react";
import {
  AudioLines,
  CheckCircle2,
  Download,
  ExternalLink,
  Film,
  FolderOpen,
  Loader2,
  Palette,
  RefreshCw,
  RotateCcw,
  Settings,
  Sparkles,
  X,
} from "lucide-react";
import {
  GEMINI_LIVE_TTS_GENERATIONS,
  getListenEngineFamily,
  getNeuralVoiceGenderMeta,
  isPureGeminiProfile,
  isPureWhisperProfile,
  LISTEN_MODEL_PROFILES,
  NEURAL_VOICE_GENDER_MODES,
  PLATFORM_PRESETS,
  PURE_GEMINI_PROFILES,
  PURE_WHISPER_PROFILES,
  RESOLUTION_PRESETS,
  type DramaGenre,
  type DubEngine,
  type GeminiTtsModelChoice,
  type ListenModelProfile,
  type NeuralVoiceGenderMode,
  type PlatformFormat,
  type ResolutionTier,
  type TranscribeSpeedMode,
  type VideoFitMode,
} from "../types/drama";
import { APSARA_REPO_SLUG } from "../utils/apsaraRepoSync";
import { fetchJsonSafe } from "../utils/safeFetchJson";
import {
  DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL,
  VOXCPM2_KHMER_DEFAULT_MODEL,
  VOXCPM2_KHMER_HF_REPO_ID,
  VOXCPM2_KHMER_HF_TREE_URL,
  VOXCPM2_KHMER_MODELS,
  VOXCPM2_KHMER_REPO_FILES,
  VOXCPM2_KHMER_REPO_SLUG,
  formatModelSizeCompact,
  type VoxCpm2KhmerModelStatus,
  type VoxCpm2KhmerSyncStatus,
  type VoxCpm2ModelId,
  type VoxCpm2RepoFilePath,
} from "../utils/voxcpm2KhmerRepo";

export type SettingsPanelThemeId =
  | "midnight"
  | "crystal"
  | "royal"
  | "cyber"
  | "emerald";
export type SettingsButtonStyleId =
  | "orb3d"
  | "neon"
  | "gold"
  | "minimal"
  | "square3d";

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  onResetDefaults: () => void;
  // AI & Listen
  listenModelProfile: ListenModelProfile;
  onChangeListenModelProfile: (val: ListenModelProfile) => void;
  transcribeSpeed: TranscribeSpeedMode;
  onChangeTranscribeSpeed: (val: TranscribeSpeedMode) => void;
  dramaGenre: DramaGenre;
  onChangeDramaGenre: (val: DramaGenre) => void;
  autoExtractOnUpload: boolean;
  onToggleAutoExtractOnUpload: (val: boolean) => void;
  allowKhmerTranslation: boolean;
  onToggleAllowKhmerTranslation: (val: boolean) => void;
  liveMonitorAudio: boolean;
  onToggleLiveMonitorAudio: (val: boolean) => void;
  // Audio & Dubbing
  dubEngine: DubEngine;
  onChangeDubEngine: (val: DubEngine) => void;
  neuralGenderMode?: NeuralVoiceGenderMode;
  onChangeNeuralGenderMode?: (val: NeuralVoiceGenderMode) => void;
  neuralSteadyStyle?: boolean;
  onToggleNeuralSteadyStyle?: (val: boolean) => void;
  geminiTtsModel?: GeminiTtsModelChoice;
  onChangeGeminiTtsModel?: (val: GeminiTtsModelChoice) => void;
  syncedRepoSlug?: string;
  onResyncApsaraRepo?: () => Promise<string | null>;
  voxCpm2SyncStatus?: VoxCpm2KhmerSyncStatus | null;
  voxCpm2Model?: VoxCpm2ModelId;
  onChangeVoxCpm2Model?: (val: VoxCpm2ModelId) => void;
  voxCpm2LocalUrl?: string;
  onChangeVoxCpm2LocalUrl?: (val: string) => void;
  onResyncVoxCpm2?: () => Promise<string | null>;
  voxCpm2KhmerModelStatus?: VoxCpm2KhmerModelStatus | null;
  onDownloadVoxCpm2KhmerModel?: () => Promise<string | null>;
  onCancelVoxCpm2KhmerModel?: () => Promise<void>;
  vocalRemovalMode: "clean" | "deep" | "karaoke";
  onChangeVocalRemovalMode: (val: "clean" | "deep" | "karaoke") => void;
  autoRemoveVocalsOnUpload: boolean;
  onToggleAutoRemoveVocalsOnUpload: (val: boolean) => void;
  autoDucking: boolean;
  onToggleAutoDucking: (val: boolean) => void;
  antiOverlapEnabled: boolean;
  onToggleAntiOverlapEnabled: (val: boolean) => void;
  originalVolume: number;
  onChangeOriginalVolume: (val: number) => void;
  dubVolume: number;
  onChangeDubVolume: (val: number) => void;
  // Video & Export
  resolutionTier: ResolutionTier;
  onChangeResolutionTier: (val: ResolutionTier) => void;
  platformFormat: PlatformFormat;
  onChangePlatformFormat: (val: PlatformFormat) => void;
  videoFitMode: VideoFitMode;
  onChangeVideoFitMode: (val: VideoFitMode) => void;
  showSubtitles: boolean;
  onToggleShowSubtitles: (val: boolean) => void;
  showBilingual: boolean;
  onToggleShowBilingual: (val: boolean) => void;
  subtitleStyle: "kinetic" | "classic";
  onChangeSubtitleStyle: (val: "kinetic" | "classic") => void;
  autoRenderFhdOnDub: boolean;
  onToggleAutoRenderFhdOnDub: (val: boolean) => void;
  batchAutoStart: boolean;
  onToggleBatchAutoStart: (val: boolean) => void;
  batchAutoRemoveVocals: boolean;
  onToggleBatchAutoRemoveVocals: (val: boolean) => void;
  batchAutoRenderFhd: boolean;
  onToggleBatchAutoRenderFhd: (val: boolean) => void;
  autoCleanupAfterDownload: boolean;
  onToggleAutoCleanupAfterDownload: (val: boolean) => void;
  // Appearance
  panelTheme: SettingsPanelThemeId;
  onChangePanelTheme: (val: SettingsPanelThemeId) => void;
  buttonStyle: SettingsButtonStyleId;
  onChangeButtonStyle: (val: SettingsButtonStyleId) => void;
  panelThemeOptions: Array<{
    id: SettingsPanelThemeId;
    label: string;
    bgPreview: string;
    accentPreview: string;
  }>;
  buttonStyleOptions: Array<{
    id: SettingsButtonStyleId;
    label: string;
    previewClass: string;
  }>;
  downloadFolderLabel: string;
  onOpenDownloadFolderModal: () => void;
}

type SettingsTabId = "ai" | "audio" | "export" | "appearance";

const SETTING_TABS: Array<{
  id: SettingsTabId;
  label: string;
  Icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "ai", label: "AI & ស្តាប់ឃ្លា", Icon: Sparkles },
  { id: "audio", label: "សំឡេង & ភ្លេង", Icon: AudioLines },
  { id: "export", label: "វីដេអូ & នាំចេញ", Icon: Film },
  { id: "appearance", label: "រូបរាង Studio", Icon: Palette },
];

const ToggleRow: React.FC<{
  label: string;
  description: string;
  checked: boolean;
  onChange: (next: boolean) => void;
}> = ({ label, description, checked, onChange }) => (
  <div className="py-3 flex items-center justify-between gap-4 border-b border-white/10 last:border-b-0">
    <div className="min-w-0">
      <div className="text-xs font-semibold text-slate-100">{label}</div>
      <div className="text-[11px] text-slate-400 mt-0.5 leading-relaxed">
        {description}
      </div>
    </div>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`shrink-0 px-3 py-1.5 rounded-md border text-xs font-medium transition-colors whitespace-nowrap ${
        checked
          ? "bg-amber-500/20 border-amber-400/60 text-amber-200"
          : "bg-[#0B0E14] border-white/15 text-slate-400 hover:text-white"
      }`}
    >
      {checked ? "បើក" : "បិទ"}
    </button>
  </div>
);

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  onResetDefaults,
  listenModelProfile,
  onChangeListenModelProfile,
  transcribeSpeed,
  onChangeTranscribeSpeed,
  dramaGenre,
  onChangeDramaGenre,
  autoExtractOnUpload,
  onToggleAutoExtractOnUpload,
  allowKhmerTranslation,
  onToggleAllowKhmerTranslation,
  liveMonitorAudio,
  onToggleLiveMonitorAudio,
  dubEngine,
  onChangeDubEngine,
  neuralGenderMode = "mixed",
  onChangeNeuralGenderMode,
  neuralSteadyStyle = true,
  onToggleNeuralSteadyStyle,
  geminiTtsModel = "auto",
  onChangeGeminiTtsModel,
  syncedRepoSlug = APSARA_REPO_SLUG,
  onResyncApsaraRepo,
  voxCpm2SyncStatus,
  voxCpm2Model = VOXCPM2_KHMER_DEFAULT_MODEL,
  onChangeVoxCpm2Model,
  voxCpm2LocalUrl = "",
  onChangeVoxCpm2LocalUrl,
  onResyncVoxCpm2,
  voxCpm2KhmerModelStatus,
  onDownloadVoxCpm2KhmerModel,
  onCancelVoxCpm2KhmerModel,
  vocalRemovalMode,
  onChangeVocalRemovalMode,
  autoRemoveVocalsOnUpload,
  onToggleAutoRemoveVocalsOnUpload,
  autoDucking,
  onToggleAutoDucking,
  antiOverlapEnabled,
  onToggleAntiOverlapEnabled,
  originalVolume,
  onChangeOriginalVolume,
  dubVolume,
  onChangeDubVolume,
  resolutionTier,
  onChangeResolutionTier,
  platformFormat,
  onChangePlatformFormat,
  videoFitMode,
  onChangeVideoFitMode,
  showSubtitles,
  onToggleShowSubtitles,
  showBilingual,
  onToggleShowBilingual,
  subtitleStyle,
  onChangeSubtitleStyle,
  autoRenderFhdOnDub,
  onToggleAutoRenderFhdOnDub,
  batchAutoStart,
  onToggleBatchAutoStart,
  batchAutoRemoveVocals,
  onToggleBatchAutoRemoveVocals,
  batchAutoRenderFhd,
  onToggleBatchAutoRenderFhd,
  autoCleanupAfterDownload,
  onToggleAutoCleanupAfterDownload,
  panelTheme,
  onChangePanelTheme,
  buttonStyle,
  onChangeButtonStyle,
  panelThemeOptions,
  buttonStyleOptions,
  downloadFolderLabel,
  onOpenDownloadFolderModal,
}) => {
  const [activeTab, setActiveTab] = useState<SettingsTabId>("ai");
  const [isResyncingRepo, setIsResyncingRepo] = useState(false);
  const [repoSyncFeedback, setRepoSyncFeedback] = useState<string | null>(null);
  const [isSyncingVoxRepo, setIsSyncingVoxRepo] = useState(false);
  const [voxSyncFeedback, setVoxSyncFeedback] = useState<string | null>(null);
  const [selectedVoxFile, setSelectedVoxFile] = useState<VoxCpm2RepoFilePath | "">("");
  const [voxFileContent, setVoxFileContent] = useState<string>("");
  const [isLoadingVoxFile, setIsLoadingVoxFile] = useState(false);
  const [whisperStatus, setWhisperStatus] = useState<{
    requiresApiKey: boolean;
    turboOptimized?: boolean;
    threads?: number;
    recommendedTier?: "whisper-large-v3" | "whisper-turbo" | "whisper-base";
    geminiConfigured?: boolean;
    active: {
      connected: boolean;
      tier: "whisper-large-v3" | "whisper-turbo" | "whisper-base" | null;
      repoId: string | null;
      dtype: "q4" | "q8" | null;
      lastError: string | null;
    };
    models: Array<{
      tier: "whisper-large-v3" | "whisper-turbo" | "whisper-base";
      repoId: string;
      approxDownloadMb: number;
      cached: boolean;
      loaded: boolean;
      fitsCapacity: boolean;
    }>;
  } | null>(null);
  const [isConnectingWhisper, setIsConnectingWhisper] = useState(false);
  const [whisperFeedback, setWhisperFeedback] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    void fetchJsonSafe<typeof whisperStatus>("/api/whisper/status")
      .then((data) => {
        if (!cancelled && data) setWhisperStatus(data);
      })
      .catch(() => {
        // ignore transient status check errors
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen]);

  const handleConnectWhisperTier = async (
    tier: "auto" | "whisper-large-v3" | "whisper-turbo" | "whisper-base",
    nextProfile?: ListenModelProfile
  ) => {
    if (nextProfile) {
      onChangeListenModelProfile(nextProfile);
    }
    setIsConnectingWhisper(true);
    setWhisperFeedback(null);
    try {
      const res = await fetchJsonSafe<{
        ok?: boolean;
        tier?: string;
        repoId?: string;
        dtype?: string;
        status?: typeof whisperStatus;
        error?: string;
      }>("/api/whisper/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tier, speedMode: transcribeSpeed }),
      });
      if (res?.status) setWhisperStatus(res.status);
      if (res?.ok) {
        setWhisperFeedback(`បានភ្ជាប់ ${res.tier} (${res.repoId}) ដោយគ្មាន API Key រួចរាល់`);
      } else if (res?.error) {
        setWhisperFeedback(res.error);
      }
    } catch (err) {
      setWhisperFeedback(
        err instanceof Error ? err.message : "មិនអាចភ្ជាប់ OpenAI Whisper បានទេ"
      );
    } finally {
      setIsConnectingWhisper(false);
    }
  };

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const selectedModelMeta =
    LISTEN_MODEL_PROFILES.find((p) => p.key === listenModelProfile) ||
    LISTEN_MODEL_PROFILES[0];
  const activeEngineFamily = getListenEngineFamily(listenModelProfile);

  return (
    <div
      className="fixed inset-0 z-[135] bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Setting · ការកំណត់កម្មវិធី"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-2xl max-h-[86vh] flex flex-col rounded-xl bg-[#101520] border border-white/15 shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="px-5 py-4 border-b border-white/10 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-lg bg-sky-500/15 border border-sky-400/40 flex items-center justify-center text-sky-300 shrink-0">
              <Settings className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-white truncate">
                Setting · ការកំណត់កម្មវិធី
              </h2>
              <p className="text-[11px] text-slate-400 truncate">
                គ្រប់គ្រងម៉ូដែល AI សំឡេង ApsaraVox ការនាំចេញ MP4 និងរូបរាង Studio
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onResetDefaults}
              className="px-3 py-1.5 rounded-md border border-white/15 bg-[#0B0E14] hover:bg-white/10 text-xs font-medium text-slate-300 hover:text-white flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>កំណត់ដើម</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="បិទផ្ទាំង Setting"
              className="p-2 rounded-md border border-white/10 bg-[#0B0E14] hover:bg-white/10 text-slate-300 hover:text-white transition-colors shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Category Tabs */}
        <div className="px-5 py-2.5 border-b border-white/10 bg-[#0B0E14]/70 flex items-center gap-1.5 overflow-x-auto shrink-0">
          {SETTING_TABS.map(({ id, label, Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors ${
                  active
                    ? "bg-amber-500 text-slate-950 font-semibold"
                    : "text-slate-300 hover:text-white hover:bg-white/10"
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
          {activeTab === "ai" && (
            <div className="space-y-4">
              <div className="space-y-3 pb-4 border-b border-white/10">
                <div className="flex items-center justify-between gap-2">
                  <div className="text-xs font-semibold text-slate-100">
                    ប្រព័ន្ធស្តាប់សំឡេង &amp; បំបែកឃ្លា (ជ្រើសផ្តាច់ដាច់ពីគ្នា)
                  </div>
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                      activeEngineFamily === "gemini"
                        ? "bg-sky-500/20 border-sky-400/50 text-sky-200"
                        : activeEngineFamily === "whisper"
                        ? "bg-emerald-500/20 border-emerald-400/50 text-emerald-200"
                        : activeEngineFamily === "voice_typing"
                        ? "bg-amber-500/20 border-amber-400/50 text-amber-200"
                        : "bg-white/10 border-white/20 text-slate-200"
                    }`}
                  >
                    {selectedModelMeta.shortLabel}
                  </span>
                </div>

                {/* 4-Way Isolated Engine Family Tabs */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                  {(
                    [
                      ["gemini", "Gemini AI សុទ្ធ", "gemini_4_live", "មិនលាយ Whisper"],
                      ["whisper", "OpenAI Whisper សុទ្ធ", "khmer_whisper_keyless", "គ្មាន Key · មិនលាយ Gemini"],
                      ["voice_typing", "Google Voice Typing", "google_docs_voice_typing", "Web Speech សុទ្ធ"],
                      ["auto", "Smart Auto", "smart_auto", "ប្តូរស្វ័យប្រវត្តិ"],
                    ] as const
                  ).map(([familyKey, title, defaultProf, sub]) => {
                    const selected = activeEngineFamily === familyKey;
                    return (
                      <button
                        key={familyKey}
                        type="button"
                        onClick={() => {
                          if (activeEngineFamily !== familyKey) {
                            onChangeListenModelProfile(defaultProf);
                            if (familyKey === "whisper") {
                              void handleConnectWhisperTier("auto", defaultProf);
                            }
                          }
                        }}
                        className={`px-2.5 py-2 rounded-lg border text-left transition-colors ${
                          selected
                            ? familyKey === "gemini"
                              ? "border-sky-400/70 bg-sky-500/20 text-sky-100"
                              : familyKey === "whisper"
                              ? "border-emerald-400/70 bg-emerald-500/20 text-emerald-100"
                              : familyKey === "voice_typing"
                              ? "border-amber-400/70 bg-amber-500/20 text-amber-100"
                              : "border-white/40 bg-white/15 text-white"
                            : "border-white/10 bg-[#0B0E14] text-slate-300 hover:border-white/25"
                        }`}
                      >
                        <div className="text-[11px] font-semibold truncate">{title}</div>
                        <div className="text-[9.5px] text-slate-400 truncate mt-0.5">{sub}</div>
                      </button>
                    );
                  })}
                </div>

                {/* Engine 1: Pure Gemini */}
                {activeEngineFamily === "gemini" && (
                  <div className="rounded-lg border border-sky-500/35 bg-sky-500/[0.06] p-3 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <label
                        htmlFor="setting-model-profile"
                        className="text-[11px] font-semibold text-sky-200"
                      >
                        ម៉ូដែល Gemini Live &amp; Transcribe សុទ្ធ (៩ ជំនាន់)
                      </label>
                      <span
                        className={`text-[10px] font-medium px-1.5 py-0.5 rounded ${
                          whisperStatus?.geminiConfigured === false
                            ? "bg-rose-500/20 text-rose-300 border border-rose-400/40"
                            : "bg-sky-500/20 text-sky-200 border border-sky-400/40"
                        }`}
                      >
                        {whisperStatus?.geminiConfigured === false
                          ? "មិនទាន់មាន GEMINI_API_KEY"
                          : "Gemini សុទ្ធ · មិនលាយ Whisper"}
                      </span>
                    </div>
                    <select
                      id="setting-model-profile"
                      value={listenModelProfile}
                      onChange={(e) =>
                        onChangeListenModelProfile(e.target.value as ListenModelProfile)
                      }
                      className="w-full px-3 py-2 rounded-lg bg-[#0B0E14] border border-sky-400/40 text-xs font-medium text-slate-100 focus:outline-none focus:border-sky-400"
                    >
                      {PURE_GEMINI_PROFILES.map((prof) => (
                        <option key={prof.key} value={prof.key}>
                          {prof.label}
                        </option>
                      ))}
                    </select>
                    <p className="text-[11px] text-slate-300 leading-relaxed">
                      {selectedModelMeta.description}
                    </p>
                  </div>
                )}

                {/* Engine 2: Pure OpenAI Whisper */}
                {activeEngineFamily === "whisper" && (
                  <div className="rounded-lg border border-emerald-500/35 bg-[#0B0E14]/90 p-3 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="text-[11px] font-semibold text-emerald-200 flex items-center gap-1.5">
                        <Sparkles className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                        <span>OpenAI Whisper សុទ្ធ (គ្មាន API Key · មិនលាយ Gemini)</span>
                      </div>
                      <button
                        type="button"
                        disabled={isConnectingWhisper}
                        onClick={() => {
                          const tier =
                            listenModelProfile === "whisper_large_v3"
                              ? "whisper-large-v3"
                              : listenModelProfile === "whisper_turbo"
                              ? "whisper-turbo"
                              : listenModelProfile === "whisper_base"
                              ? "whisper-base"
                              : "auto";
                          if (!isPureWhisperProfile(listenModelProfile)) {
                            onChangeListenModelProfile("khmer_whisper_keyless");
                          }
                          void handleConnectWhisperTier(tier);
                        }}
                        className="px-2.5 py-1 rounded-md border border-emerald-400/50 bg-emerald-500/20 hover:bg-emerald-500/30 disabled:opacity-60 text-[11px] font-semibold text-emerald-100 inline-flex items-center gap-1.5 transition-colors"
                      >
                        {isConnectingWhisper ? (
                          <Loader2 className="w-3 h-3 animate-spin" />
                        ) : (
                          <RefreshCw className="w-3 h-3" />
                        )}
                        <span>
                          {isConnectingWhisper ? "កំពុងភ្ជាប់..." : "ភ្ជាប់ស្វ័យប្រវត្តិ"}
                        </span>
                      </button>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                      {PURE_WHISPER_PROFILES.map((prof) => {
                        const profKey = prof.key;
                        const tier = prof.whisperTier || "auto";
                        const label = tier === "auto" ? "Auto (ឆ្លាតវៃ)" : prof.shortLabel;
                        const selected = listenModelProfile === profKey;
                        const modelInfo = whisperStatus?.models?.find((m) => m.tier === tier);
                        const isActiveEngine = whisperStatus?.active?.tier === tier;
                        return (
                          <button
                            key={profKey}
                            type="button"
                            onClick={() => void handleConnectWhisperTier(tier, profKey)}
                            className={`px-2 py-1.5 rounded-md border text-left transition-colors ${
                              selected
                                ? "border-emerald-400/70 bg-emerald-500/20 text-emerald-100"
                                : "border-white/10 bg-[#101520] text-slate-300 hover:border-emerald-400/40"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-1 text-[11px] font-semibold">
                              <span className="truncate">{label}</span>
                              {(selected || isActiveEngine) && (
                                <CheckCircle2
                                  className={`w-3 h-3 shrink-0 ${
                                    isActiveEngine ? "text-emerald-400" : "text-sky-300"
                                  }`}
                                />
                              )}
                            </div>
                            <div className="text-[10px] text-slate-400 mt-0.5 truncate">
                              {tier === "auto"
                                ? "large-v3 → turbo → base"
                                : modelInfo
                                ? `${modelInfo.approxDownloadMb}MB · ${
                                    modelInfo.cached
                                      ? "Cached"
                                      : modelInfo.fitsCapacity
                                      ? "រួចរាល់"
                                      : "RAM តូច"
                                  }`
                                : "No API Key"}
                            </div>
                          </button>
                        );
                      })}
                    </div>

                    {whisperStatus && (
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[10.5px] text-slate-300">
                        <span>
                          ស្ថានភាព៖{" "}
                          <strong
                            className={
                              whisperStatus.active?.connected
                                ? "text-emerald-300"
                                : "text-amber-300"
                            }
                          >
                            {whisperStatus.active?.connected && whisperStatus.active?.tier
                              ? `បានភ្ជាប់ (${whisperStatus.active.tier})`
                              : "ត្រៀមភ្ជាប់ស្វ័យប្រវត្តិ (គ្មាន API Key)"}
                          </strong>
                        </span>
                        {whisperStatus.active?.repoId && (
                          <span className="font-mono text-[10px] text-slate-400">
                            {whisperStatus.active.repoId}
                            {whisperStatus.threads ? ` · ${whisperStatus.threads}T Turbo` : ""}
                          </span>
                        )}
                      </div>
                    )}

                    {whisperFeedback && (
                      <div className="rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1.5 text-[11px] text-emerald-200">
                        {whisperFeedback}
                      </div>
                    )}

                    <p className="text-[11px] text-slate-400 leading-relaxed">
                      {selectedModelMeta.description}
                    </p>
                  </div>
                )}

                {/* Engine 3: Pure Google Docs Voice Typing */}
                {activeEngineFamily === "voice_typing" && (
                  <div className="rounded-lg border border-amber-500/35 bg-amber-500/[0.06] p-3 space-y-1.5 text-[11px] text-amber-100">
                    <div className="font-semibold">
                      Google Docs Voice Typing សុទ្ធ (Google Web Speech Recognition · គ្មាន API Key)
                    </div>
                    <p className="text-slate-300 leading-relaxed">
                      {selectedModelMeta.description}
                    </p>
                  </div>
                )}

                {/* Engine 4: Smart Auto */}
                {activeEngineFamily === "auto" && (
                  <div className="rounded-lg border border-white/15 bg-[#0B0E14] p-3 space-y-1.5 text-[11px] text-slate-200">
                    <div className="font-semibold">
                      Smart Auto (ប្តូរស្វ័យប្រវត្តិ Gemini ⇄ OpenAI Whisper)
                    </div>
                    <p className="text-slate-400 leading-relaxed">
                      {selectedModelMeta.description}
                    </p>
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pb-4 border-b border-white/10">
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-100">
                    ល្បឿនស្តាប់ &amp; បកប្រែ
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        ["lightning", "រន្ទះបាញ់"],
                        ["turbo", "Turbo"],
                        ["accurate", "ច្បាស់"],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => onChangeTranscribeSpeed(mode)}
                        className={`px-2 py-2 rounded-md border text-xs font-medium whitespace-nowrap transition-colors ${
                          transcribeSpeed === mode
                            ? "bg-sky-500/20 border-sky-400/60 text-sky-200"
                            : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-100">
                    ប្រភេទរឿងភាគលំនាំដើម
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        ["palace", "បុរាណ/រាជវាំង"],
                        ["wuxia", "គុននិយម"],
                        ["modern", "សម័យទំនើប"],
                      ] as const
                    ).map(([genre, label]) => (
                      <button
                        key={genre}
                        type="button"
                        onClick={() => onChangeDramaGenre(genre)}
                        className={`px-2 py-2 rounded-md border text-xs font-medium whitespace-nowrap transition-colors truncate ${
                          dramaGenre === genre
                            ? "bg-amber-500/20 border-amber-400/60 text-amber-200"
                            : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div>
                <ToggleRow
                  label="បើកផ្ទាំង «អត្ថបទខ្មែរ (អូស/បន្លាយ)» (បិទការបកប្រែតាមតួអង្គ)"
                  description="ពេលចុចបិទ ផ្ទាំងបកប្រែសំឡេងតាមតួអង្គនឹងបើកបកប្រែ និងបង្កើតសំឡេងដោយស្វ័យប្រវត្តិ។ ពេលចុចបើកវិញ នឹងបិទការបកប្រែតាមតួអង្គ និងបើកសំឡេងរួម។"
                  checked={allowKhmerTranslation}
                  onChange={onToggleAllowKhmerTranslation}
                />
                <ToggleRow
                  label="ស្តាប់ & បំបែកឃ្លាស្វ័យប្រវត្តិពេលផ្ទុកវីដេអូ"
                  description="ចាប់ផ្តើមវិភាគសំឡេង និងបកប្រែចិនទៅខ្មែរភ្លាមៗបន្ទាប់ពីផ្ទុកវីដេអូចូល។"
                  checked={autoExtractOnUpload}
                  onChange={onToggleAutoExtractOnUpload}
                />
                <ToggleRow
                  label="ស្តាប់សំឡេង Live Audio Return (Mic Mode)"
                  description="ចាក់សំឡេងឆ្លើយតបពី Gemini Live ពេលកំពុងប្រើមីក្រូហ្វូនផ្ទាល់។"
                  checked={liveMonitorAudio}
                  onChange={onToggleLiveMonitorAudio}
                />
              </div>
            </div>
          )}

          {activeTab === "audio" && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pb-4 border-b border-white/10">
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <div className="text-xs font-semibold text-slate-100">
                      ម៉ាស៊ីនសំឡេងលំនាំដើម
                    </div>
                    {onResyncApsaraRepo && (
                      <button
                        type="button"
                        disabled={isResyncingRepo}
                        onClick={async () => {
                          setIsResyncingRepo(true);
                          setRepoSyncFeedback(null);
                          try {
                            const msg = await onResyncApsaraRepo();
                            if (msg) setRepoSyncFeedback(msg);
                          } finally {
                            setIsResyncingRepo(false);
                          }
                        }}
                        className="text-[11px] text-amber-300 hover:text-amber-200 flex items-center gap-1 transition-colors"
                      >
                        <RefreshCw className={`w-3 h-3 ${isResyncingRepo ? "animate-spin" : ""}`} />
                        <span>ភ្ជាប់ GitHub សាជាថ្មី</span>
                      </button>
                    )}
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                    {(
                      [
                        ["auto", "ApsaraVox 23"],
                        ["voxcpm2", "VoxCPM2-khmer"],
                        ["edge", "Neural ខ្មែរ"],
                        ["gemini-tts", "Gemini TTS"],
                      ] as const
                    ).map(([engine, label]) => (
                      <button
                        key={engine}
                        type="button"
                        onClick={() => onChangeDubEngine(engine)}
                        className={`px-2 py-2 rounded-md border text-xs font-medium whitespace-nowrap transition-colors truncate ${
                          dubEngine === engine
                            ? engine === "gemini-tts"
                              ? "bg-sky-500/25 border-sky-400/70 text-sky-100"
                              : "bg-amber-500/20 border-amber-400/60 text-amber-200"
                            : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  {dubEngine === "edge" && (
                    <div className="p-2.5 rounded-md bg-emerald-500/[0.08] border border-emerald-400/35 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold text-emerald-200">
                          កំណត់សំឡេង Neural ខ្មែរ
                        </span>
                        <span className="text-[10px] font-mono-tabular text-emerald-300">
                          {getNeuralVoiceGenderMeta(neuralGenderMode).edgeVoiceLabel}
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5">
                        {NEURAL_VOICE_GENDER_MODES.map((modeOpt) => (
                          <button
                            key={modeOpt.key}
                            type="button"
                            onClick={() => onChangeNeuralGenderMode?.(modeOpt.key)}
                            className={`px-2 py-1.5 rounded-md border text-[11px] font-medium whitespace-nowrap transition-colors truncate ${
                              neuralGenderMode === modeOpt.key
                                ? "bg-emerald-500/25 border-emerald-400/70 text-emerald-100"
                                : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                            }`}
                          >
                            {modeOpt.label}
                          </button>
                        ))}
                      </div>
                      <p className="text-[11px] text-slate-300">
                        {getNeuralVoiceGenderMeta(neuralGenderMode).description}
                      </p>
                      <button
                        type="button"
                        onClick={() => onToggleNeuralSteadyStyle?.(!neuralSteadyStyle)}
                        className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded-md border text-left transition-colors ${
                          neuralSteadyStyle
                            ? "bg-emerald-500/20 border-emerald-400/65 text-emerald-100"
                            : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="text-[11px] font-medium truncate">
                            រក្សាស្ទីល និងសំឡេងថេរចប់រឿង
                          </div>
                          <div className="text-[10px] text-slate-400">
                            កុំឱ្យប្តូរស្ទីលនិយាយ — សំឡេងមួយណានិយាយ រក្សាសំឡេងនោះចប់មួយរឿង
                          </div>
                        </div>
                        <span
                          className={`shrink-0 px-2 py-0.5 rounded text-[10px] font-semibold whitespace-nowrap ${
                            neuralSteadyStyle
                              ? "bg-emerald-400/25 text-emerald-200"
                              : "bg-white/10 text-slate-400"
                          }`}
                        >
                          {neuralSteadyStyle ? "បើក" : "បិទ"}
                        </span>
                      </button>
                    </div>
                  )}
                  <p className="text-[11px] text-slate-400">
                    {dubEngine === "gemini-tts"
                      ? `Gemini TTS (${geminiTtsModel === "auto" ? selectedModelMeta.linkedTtsModel : geminiTtsModel}) · ភ្ជាប់ ${selectedModelMeta.label}`
                      : dubEngine === "voxcpm2"
                      ? `ភ្ជាប់តែមួយគត់៖ ${VOXCPM2_KHMER_HF_REPO_ID} · ${voxCpm2SyncStatus?.localBridgeUrl || DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL}`
                      : dubEngine === "edge"
                      ? `Neural ខ្មែរ · ${getNeuralVoiceGenderMeta(neuralGenderMode).label}`
                      : `ApsaraVox 23 ភ្ជាប់ ${VOXCPM2_KHMER_HF_REPO_ID} តែមួយគត់ · ${voxCpm2SyncStatus?.localBridgeReady ? `ភ្ជាប់ ${voxCpm2SyncStatus.localBridgeUrl || DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL}` : `${voxCpm2SyncStatus?.localBridgeUrl || DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL} (Auto)`}`}
                  </p>
                </div>

                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-100">
                    កម្រិតដកសំឡេងនិយាយ
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        ["clean", "ស្អាតបំផុត"],
                        ["deep", "ដកខ្លាំង"],
                        ["karaoke", "ភ្លេង & ស្គរ"],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => onChangeVocalRemovalMode(mode)}
                        className={`px-2 py-2 rounded-md border text-xs font-medium whitespace-nowrap transition-colors truncate ${
                          vocalRemovalMode === mode
                            ? "bg-emerald-500/20 border-emerald-400/60 text-emerald-200"
                            : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Gemini TTS linked with 9 Gemini Live Generations */}
              <div className="p-3.5 rounded-lg bg-sky-500/[0.07] border border-sky-500/30 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-xs font-semibold text-sky-200">
                      <Sparkles className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                      <span>Gemini TTS × Gemini Live (៩ ជំនាន់)</span>
                    </div>
                    <p className="text-[11px] text-slate-300 mt-0.5">
                      បង្កើតសំឡេងដោយ Gemini TTS ភ្ជាប់ស្វ័យប្រវត្តិជាមួយជំនាន់ Gemini Live ដែលកំពុងជ្រើស
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => onChangeDubEngine("gemini-tts")}
                    className={`shrink-0 px-2.5 py-1.5 rounded-md border text-[11px] font-semibold transition-colors ${
                      dubEngine === "gemini-tts"
                        ? "bg-sky-500/25 border-sky-400/70 text-sky-100"
                        : "bg-[#0B0E14] border-sky-400/40 text-sky-200 hover:bg-sky-500/20"
                    }`}
                  >
                    {dubEngine === "gemini-tts" ? "កំពុងប្រើ Gemini TTS" : "ជ្រើសប្រើ Gemini TTS"}
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label
                      htmlFor="setting-gemini-tts-live-gen"
                      className="block text-[11px] font-medium text-slate-200"
                    >
                      ភ្ជាប់ជំនាន់ Gemini Live
                    </label>
                    <select
                      id="setting-gemini-tts-live-gen"
                      value={isPureGeminiProfile(listenModelProfile) ? listenModelProfile : ""}
                      onChange={(e) => {
                        if (e.target.value) {
                          onChangeListenModelProfile(e.target.value as ListenModelProfile);
                        }
                      }}
                      className="w-full px-2.5 py-1.5 rounded-md bg-[#0B0E14] border border-white/15 text-xs text-slate-100 focus:outline-none focus:border-sky-400"
                    >
                      {!isPureGeminiProfile(listenModelProfile) && (
                        <option value="" disabled>
                          ជ្រើសជំនាន់ Gemini Live សុទ្ធ...
                        </option>
                      )}
                      {GEMINI_LIVE_TTS_GENERATIONS.map((gen) => (
                        <option key={gen.key} value={gen.key}>
                          {gen.label} ({gen.linkedTtsModel})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-1">
                    <div className="text-[11px] font-medium text-slate-200">
                      ម៉ូដែល Gemini TTS
                    </div>
                    <div className="grid grid-cols-3 gap-1">
                      {(
                        [
                          ["auto", "Auto"],
                          ["gemini-3.8-flash-tts", "3.8 Flash"],
                          ["gemini-3.8-flash-lite-tts", "3.8 Lite"],
                        ] as const
                      ).map(([ttsKey, ttsLabel]) => (
                        <button
                          key={ttsKey}
                          type="button"
                          onClick={() => onChangeGeminiTtsModel?.(ttsKey)}
                          className={`px-2 py-1.5 rounded-md border text-[11px] font-medium transition-colors truncate ${
                            geminiTtsModel === ttsKey
                              ? "bg-sky-500/25 border-sky-400/60 text-sky-100"
                              : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                          }`}
                        >
                          {ttsLabel}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              {/* Standalone VoxCPM2 Khmer-TTS GitHub Auto-Sync */}
              <div className="p-3.5 rounded-lg bg-amber-500/[0.06] border border-amber-500/25 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-xs font-semibold text-amber-200">
                      <Sparkles className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      <span>VoxCPM2 Standalone · {voxCpm2SyncStatus?.repoSlug || VOXCPM2_KHMER_REPO_SLUG}</span>
                    </div>
                    <p className="text-[11px] text-slate-300 mt-0.5">
                      ទាញកូដ និងភ្ជាប់ដោយស្វ័យប្រវត្តិពី GitHub ({voxCpm2SyncStatus?.syncMethod || "git-pull"}
                      {voxCpm2SyncStatus?.commitSha ? ` · ${voxCpm2SyncStatus.commitSha.slice(0, 7)}` : ""}
                      {voxCpm2SyncStatus?.syncedFiles?.length ? ` · ${voxCpm2SyncStatus.syncedFiles.length} files` : ""})
                    </p>
                  </div>
                  {onResyncVoxCpm2 && (
                    <button
                      type="button"
                      disabled={isSyncingVoxRepo}
                      onClick={async () => {
                        setIsSyncingVoxRepo(true);
                        setVoxSyncFeedback(null);
                        try {
                          const msg = await onResyncVoxCpm2();
                          if (msg) setVoxSyncFeedback(msg);
                        } finally {
                          setIsSyncingVoxRepo(false);
                        }
                      }}
                      className="shrink-0 px-2.5 py-1.5 rounded-md bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-[11px] font-medium text-amber-100 flex items-center gap-1.5 transition-colors disabled:opacity-60"
                    >
                      <RefreshCw className={`w-3 h-3 ${isSyncingVoxRepo ? "animate-spin" : ""}`} />
                      <span>ទាញកូដ & ភ្ជាប់សាជាថ្មី</span>
                    </button>
                  )}
                </div>

                {voxSyncFeedback && (
                  <p className="text-[11px] text-emerald-300 bg-emerald-500/10 border border-emerald-500/25 rounded px-2.5 py-1.5">
                    {voxSyncFeedback}
                  </p>
                )}

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label className="block text-[11px] font-medium text-slate-200">
                      ម៉ូដែល VoxCPM2-khmer (តែមួយគត់)
                    </label>
                    <select
                      value={VOXCPM2_KHMER_DEFAULT_MODEL}
                      onChange={(e) => onChangeVoxCpm2Model?.(e.target.value as VoxCpm2ModelId)}
                      aria-label="ម៉ូដែល VoxCPM2-khmer តែមួយគត់"
                      className="w-full px-2.5 py-1.5 rounded-md bg-[#0B0E14] border border-white/15 text-xs text-slate-100 focus:outline-none focus:border-amber-400"
                    >
                      {VOXCPM2_KHMER_MODELS.map((model) => (
                        <option key={model.id} value={model.id}>
                          {model.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <label className="block text-[11px] font-medium text-slate-200">
                        Local Bridge URL (ភ្ជាប់ស្វ័យប្រវត្តិ)
                      </label>
                      <span
                        className={`text-[10px] font-medium px-1.5 py-0.5 rounded ${
                          voxCpm2SyncStatus?.localBridgeReady
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-amber-500/15 text-amber-200"
                        }`}
                      >
                        {voxCpm2SyncStatus?.localBridgeReady
                          ? "ភ្ជាប់ 127.0.0.1:8765"
                          : "រង់ចាំ Local · ប្រើ Space"}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <input
                        type="url"
                        value={voxCpm2LocalUrl || DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL}
                        onChange={(e) => onChangeVoxCpm2LocalUrl?.(e.target.value)}
                        placeholder={DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL}
                        aria-label="Localhost Bridge URL សម្រាប់ VoxCPM2-khmer"
                        className="w-full px-2.5 py-1.5 rounded-md bg-[#0B0E14] border border-white/15 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-400"
                      />
                      <button
                        type="button"
                        onClick={() => onChangeVoxCpm2LocalUrl?.(DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL)}
                        title="ប្រើ Default http://127.0.0.1:8765"
                        className="shrink-0 px-2 py-1.5 rounded-md bg-white/5 hover:bg-white/10 border border-white/15 text-[10.5px] text-slate-200"
                      >
                        8765
                      </button>
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="text-[10.5px] text-slate-400">
                    Localhost Bridge:{" "}
                    <span className={voxCpm2SyncStatus?.localBridgeReady ? "text-emerald-300 font-medium" : "text-amber-200"}>
                      {voxCpm2SyncStatus?.localBridgeReady
                        ? `បានភ្ជាប់ (${voxCpm2SyncStatus.localBridgeUrl || DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL})`
                        : `${voxCpm2SyncStatus?.localBridgeUrl || DEFAULT_VOXCPM2_LOCAL_BRIDGE_URL} (${voxCpm2SyncStatus?.localPythonReady ? "Python Local រួចរាល់" : "Cloud Space ស្វ័យប្រវត្តិ"})`}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <select
                      value={selectedVoxFile}
                      onChange={async (e) => {
                        const filePath = e.target.value as VoxCpm2RepoFilePath | "";
                        setSelectedVoxFile(filePath);
                        if (!filePath) {
                          setVoxFileContent("");
                          return;
                        }
                        setIsLoadingVoxFile(true);
                        try {
                          const fileRes = await fetchJsonSafe<{ content?: string }>(
                            `/api/voxcpm2/file?path=${encodeURIComponent(filePath)}`,
                            {},
                            { fallbackError: "មិនអាចបើកឯកសារបានទេ" }
                          );
                          setVoxFileContent(fileRes.content || "");
                        } catch (err) {
                          setVoxFileContent(
                            err instanceof Error ? err.message : "មិនអាចបើកឯកសារបានទេ"
                          );
                        } finally {
                          setIsLoadingVoxFile(false);
                        }
                      }}
                      aria-label="មើលកូដពី voxcpm2-khmer-tts"
                      className="px-2 py-1 rounded bg-[#0B0E14] border border-white/15 text-[11px] text-slate-200 focus:outline-none focus:border-amber-400"
                    >
                      <option value="">មើលកូដដែលបានទាញ...</option>
                      {VOXCPM2_KHMER_REPO_FILES.map((filePath) => (
                        <option key={filePath} value={filePath}>
                          {filePath}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {selectedVoxFile && (
                  <pre className="max-h-40 overflow-auto p-2.5 rounded-md bg-[#0B0E14] border border-white/10 text-[10.5px] leading-relaxed font-mono text-slate-300 whitespace-pre-wrap break-all">
                    {isLoadingVoxFile ? "កំពុងផ្ទុកកូដ..." : voxFileContent}
                  </pre>
                )}

                {/* Hugging Face ravuthz/VoxCPM2-khmer Model Download & Auto-Activation */}
                <div className="pt-2.5 border-t border-amber-500/20 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <a
                        href={VOXCPM2_KHMER_HF_TREE_URL}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1.5 text-[11.5px] font-semibold text-amber-100 hover:text-amber-300 transition-colors"
                      >
                        <span>ម៉ូដែល ravuthz/VoxCPM2-khmer (Hugging Face)</span>
                        <ExternalLink className="w-3 h-3 shrink-0" />
                      </a>
                      <p className="text-[10.5px] text-slate-400">
                        ទាញយក Model Weights ពេញលេញ ហើយបើកដំណើរការ VoxCPM2-khmer ដោយស្វ័យប្រវត្តិ
                        {voxCpm2KhmerModelStatus
                          ? ` (${voxCpm2KhmerModelStatus.completedFiles}/${voxCpm2KhmerModelStatus.totalFiles} files · ${formatModelSizeCompact(
                              voxCpm2KhmerModelStatus.downloadedBytes
                            )} / ${formatModelSizeCompact(voxCpm2KhmerModelStatus.totalBytes)})`
                          : ""}
                      </p>
                    </div>

                    {onDownloadVoxCpm2KhmerModel && (
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => void onDownloadVoxCpm2KhmerModel()}
                          className={`shrink-0 px-3 py-1.5 rounded-md border text-[11px] font-semibold flex items-center gap-1.5 transition-colors ${
                            voxCpm2KhmerModelStatus?.ready
                              ? "bg-emerald-500/20 border-emerald-400/50 text-emerald-200 hover:bg-emerald-500/30"
                              : voxCpm2KhmerModelStatus?.status === "downloading"
                              ? "bg-sky-500/20 border-sky-400/50 text-sky-100"
                              : "bg-gradient-to-r from-amber-500/25 to-emerald-500/25 hover:from-amber-500/35 hover:to-emerald-500/35 border-amber-400/50 text-amber-100"
                          }`}
                        >
                          {voxCpm2KhmerModelStatus?.status === "downloading" ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : voxCpm2KhmerModelStatus?.ready ? (
                            <CheckCircle2 className="w-3.5 h-3.5" />
                          ) : (
                            <Download className="w-3.5 h-3.5" />
                          )}
                          <span>
                            {voxCpm2KhmerModelStatus?.status === "downloading"
                              ? `កំពុងទាញយក (${voxCpm2KhmerModelStatus.progressPct}%)`
                              : voxCpm2KhmerModelStatus?.ready
                              ? "រួចរាល់ · ដំណើរការស្វ័យប្រវត្តិ"
                              : voxCpm2KhmerModelStatus?.downloadedBytes &&
                                voxCpm2KhmerModelStatus.downloadedBytes > 0
                              ? `បន្តទាញយក VoxCPM2-khmer (${voxCpm2KhmerModelStatus.progressPct}%)`
                              : "ទាញយក VoxCPM2-khmer"}
                          </span>
                        </button>
                        {voxCpm2KhmerModelStatus?.status === "downloading" &&
                          onCancelVoxCpm2KhmerModel && (
                            <button
                              type="button"
                              onClick={() => void onCancelVoxCpm2KhmerModel()}
                              className="px-2 py-1.5 rounded-md bg-rose-500/20 hover:bg-rose-500/30 border border-rose-400/40 text-[11px] text-rose-200"
                            >
                              បោះបង់
                            </button>
                          )}
                      </div>
                    )}
                  </div>

                  {voxCpm2KhmerModelStatus?.status === "downloading" && (
                    <div className="space-y-1">
                      <div className="h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
                        <div
                          className="h-full bg-gradient-to-r from-amber-400 to-emerald-400 transition-all duration-300"
                          style={{
                            width: `${Math.min(100, voxCpm2KhmerModelStatus.progressPct)}%`,
                          }}
                        />
                      </div>
                      <div className="flex items-center justify-between text-[10px] text-slate-300 font-mono-tabular">
                        <span className="truncate">
                          ឯកសារបច្ចុប្បន្ន៖ {voxCpm2KhmerModelStatus.currentFile || "..."}
                        </span>
                        <span>
                          {voxCpm2KhmerModelStatus.speedMbps
                            ? `${voxCpm2KhmerModelStatus.speedMbps} MB/s`
                            : "កំពុងភ្ជាប់..."}
                        </span>
                      </div>
                    </div>
                  )}

                  {voxCpm2KhmerModelStatus?.error && (
                    <p className="text-[10.5px] text-rose-300 bg-rose-500/10 border border-rose-500/25 rounded px-2 py-1">
                      {voxCpm2KhmerModelStatus.error}
                    </p>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pb-4 border-b border-white/10">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-100">
                      កម្រិតសំឡេងវីដេអូដើម
                    </span>
                    <span className="font-mono-tabular text-amber-300">
                      {Math.round(originalVolume * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={originalVolume}
                    onChange={(e) => onChangeOriginalVolume(Number(e.target.value))}
                    className="w-full accent-amber-400"
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-100">
                      កម្រិតសំឡេងបញ្ចូលខ្មែរ
                    </span>
                    <span className="font-mono-tabular text-sky-300">
                      {Math.round(dubVolume * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={dubVolume}
                    onChange={(e) => onChangeDubVolume(Number(e.target.value))}
                    className="w-full accent-sky-400"
                  />
                </div>
              </div>

              <div>
                <ToggleRow
                  label="ដកសំឡេងនិយាយស្វ័យប្រវត្តិ (ទុកតែភ្លេង)"
                  description="ដកសំឡេងចិនដើមដោយស្វ័យប្រវត្តិពេលផ្ទុកវីដេអូចូល Studio។"
                  checked={autoRemoveVocalsOnUpload}
                  onChange={onToggleAutoRemoveVocalsOnUpload}
                />
                <ToggleRow
                  label="Auto Ducking (បន្ថយសំឡេងដើមពេលតួនិយាយ)"
                  description="បន្ទាបសំឡេងភ្លេង/សំឡេងដើមបន្តិចនៅពេលមានឃ្លាបញ្ចូលសំឡេងខ្មែរ។"
                  checked={autoDucking}
                  onChange={onToggleAutoDucking}
                />
                <ToggleRow
                  label="ការពារឃ្លាសំឡេងជាន់គ្នា (Anti-Overlap)"
                  description="រុញ និងតម្រៀបឃ្លាលើ Timeline ដោយស្វ័យប្រវត្តិកុំឱ្យសំឡេងតួអង្គជាន់គ្នា។"
                  checked={antiOverlapEnabled}
                  onChange={onToggleAntiOverlapEnabled}
                />
              </div>
            </div>
          )}

          {activeTab === "export" && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pb-4 border-b border-white/10">
                <div className="space-y-2">
                  <label
                    htmlFor="setting-resolution-tier"
                    className="text-xs font-semibold text-slate-100 block"
                  >
                    កម្រិតគុណភាពវីដេអូ (Resolution)
                  </label>
                  <select
                    id="setting-resolution-tier"
                    value={resolutionTier}
                    onChange={(e) =>
                      onChangeResolutionTier(e.target.value as ResolutionTier)
                    }
                    className="w-full px-3 py-2 rounded-lg bg-[#0B0E14] border border-white/15 text-xs font-medium text-slate-100 focus:outline-none focus:border-amber-400"
                  >
                    {Object.values(RESOLUTION_PRESETS).map((preset) => (
                      <option key={preset.key} value={preset.key}>
                        {preset.label} ({preset.shortEdge}p)
                      </option>
                    ))}
                  </select>
                </div>

                <div className="space-y-2">
                  <label
                    htmlFor="setting-platform-format"
                    className="text-xs font-semibold text-slate-100 block"
                  >
                    ទម្រង់ Platform / Aspect Ratio
                  </label>
                  <select
                    id="setting-platform-format"
                    value={platformFormat}
                    onChange={(e) =>
                      onChangePlatformFormat(e.target.value as PlatformFormat)
                    }
                    className="w-full px-3 py-2 rounded-lg bg-[#0B0E14] border border-white/15 text-xs font-medium text-slate-100 focus:outline-none focus:border-amber-400"
                  >
                    {Object.values(PLATFORM_PRESETS).map((preset) => (
                      <option key={preset.key} value={preset.key}>
                        {preset.label} ({preset.ratioLabel})
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pb-4 border-b border-white/10">
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-100">
                    ការរៀបចំស៊ុមវីដេអូ (Fit Mode)
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        ["blur-fit", "ព្រិលផ្ទៃក្រោយ (ពេញស៊ុម)"],
                        ["crop-fill", "កាត់ពេញអេក្រង់ (Fill)"],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => onChangeVideoFitMode(mode)}
                        className={`px-2 py-2 rounded-md border text-xs font-medium transition-colors truncate ${
                          videoFitMode === mode
                            ? "bg-amber-500/20 border-amber-400/60 text-amber-200"
                            : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-100">
                    ស្ទីលអក្សររត់ (Subtitle Style)
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        ["kinetic", "Kinetic លោតតាមពាក្យ"],
                        ["classic", "Classic ស្តង់ដារ"],
                      ] as const
                    ).map(([st, label]) => (
                      <button
                        key={st}
                        type="button"
                        onClick={() => onChangeSubtitleStyle(st)}
                        className={`px-2 py-2 rounded-md border text-xs font-medium transition-colors truncate ${
                          subtitleStyle === st
                            ? "bg-sky-500/20 border-sky-400/60 text-sky-200"
                            : "bg-[#0B0E14] border-white/10 text-slate-400 hover:text-white"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div>
                <ToggleRow
                  label="បង្ហាញអក្សរក្នុងវីដេអូ (Subtitles ON/OFF)"
                  description="បើក ឬបិទអក្សររត់ទាំងអស់ (ខ្មែរ ចិន និងឈ្មោះតួអង្គ) ទាំងលើ Stage មើលសាកល្បង និងពេល Export MP4។"
                  checked={showSubtitles}
                  onChange={onToggleShowSubtitles}
                />
                <ToggleRow
                  label="បង្ហាញអក្សរ ២ ភាសា (ចិន + ខ្មែរ)"
                  description="បង្ហាញទាំងអក្សរដើមភាសាចិន និងអក្សរបកប្រែភាសាខ្មែរលើវីដេអូ និង SRT។"
                  checked={showBilingual}
                  onChange={onToggleShowBilingual}
                />
                <ToggleRow
                  label="Render MP4 ស្វ័យប្រវត្តិក្រោយបញ្ចូលសំឡេង"
                  description="ចាប់ផ្តើម Turbo MP4 Render ភ្លាមៗបន្ទាប់ពីបង្កើតសំឡេង ApsaraVox ចប់។"
                  checked={autoRenderFhdOnDub}
                  onChange={onToggleAutoRenderFhdOnDub}
                />
                <ToggleRow
                  label="ដំណើរការ Batch Queue ស្វ័យប្រវត្តិ"
                  description="ចាប់ផ្តើមបកប្រែ និងបញ្ចូលសំឡេងវីដេអូច្រើនភាគភ្លាមៗពេលបញ្ចូលក្នុងបញ្ជី។"
                  checked={batchAutoStart}
                  onChange={onToggleBatchAutoStart}
                />
                <ToggleRow
                  label="ដកសំឡេងនិយាយ & Render ស្វ័យប្រវត្តិក្នុង Batch"
                  description="ដកភ្លេងសុទ្ធ និងនាំចេញ MP4 ស្វ័យប្រវត្តិសម្រាប់ភាគនីមួយៗក្នុង Batch។"
                  checked={batchAutoRemoveVocals && batchAutoRenderFhd}
                  onChange={(val) => {
                    onToggleBatchAutoRemoveVocals(val);
                    onToggleBatchAutoRenderFhd(val);
                  }}
                />
                <ToggleRow
                  label="សម្អាតអង្គចងចាំស្វ័យប្រវត្តិក្រោយទាញយក"
                  description="បញ្ចេញទិន្នន័យសំឡេង និង Blob បណ្តោះអាសន្នក្រោយទាញយក MP4 រួចរាល់។"
                  checked={autoCleanupAfterDownload}
                  onChange={onToggleAutoCleanupAfterDownload}
                />
                <div className="py-3 flex items-center justify-between gap-4 border-t border-white/10">
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-slate-100">
                      Folder រក្សាទុកឯកសារទាញយក
                    </div>
                    <div className="text-[11px] text-amber-300/90 mt-0.5 truncate">
                      ទីតាំងបច្ចុប្បន្ន៖ {downloadFolderLabel}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={onOpenDownloadFolderModal}
                    className="shrink-0 px-3 py-1.5 rounded-md border border-amber-400/50 bg-amber-500/15 hover:bg-amber-500/25 text-amber-200 text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors"
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                    <span>ជ្រើស Folder...</span>
                  </button>
                </div>
              </div>
            </div>
          )}

          {activeTab === "appearance" && (
            <div className="space-y-5">
              <div className="space-y-2 pb-4 border-b border-white/10">
                <div className="text-xs font-semibold text-slate-100">
                  ស្ទីលផ្ទាំងកម្មវិធី (៥ ស្ទីល)
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {panelThemeOptions.map((opt) => {
                    const active = panelTheme === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => onChangePanelTheme(opt.id)}
                        className={`px-3 py-2.5 rounded-lg border text-xs flex items-center justify-between gap-2 transition-colors ${
                          active
                            ? "bg-amber-500/20 border-amber-400/70 text-amber-200 font-semibold"
                            : "bg-[#0B0E14] border-white/10 text-slate-200 hover:border-white/25"
                        }`}
                      >
                        <span className="flex items-center gap-2.5 min-w-0">
                          <span
                            className="w-4 h-4 rounded border border-white/30 shrink-0 flex items-center justify-center"
                            style={{ backgroundColor: opt.bgPreview }}
                          >
                            <span
                              className="w-1.5 h-1.5 rounded-full"
                              style={{ backgroundColor: opt.accentPreview }}
                            />
                          </span>
                          <span className="truncate">{opt.label}</span>
                        </span>
                        <span className="text-[10px] shrink-0">
                          {active ? "កំពុងប្រើ" : ""}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-xs font-semibold text-slate-100">
                  ស្ទីលប៊ូតុង (៥ ស្ទីល)
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {buttonStyleOptions.map((opt) => {
                    const active = buttonStyle === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => onChangeButtonStyle(opt.id)}
                        className={`px-3 py-2.5 rounded-lg border text-xs flex items-center justify-between gap-2 transition-colors ${
                          active
                            ? "bg-sky-500/20 border-sky-400/70 text-sky-200 font-semibold"
                            : "bg-[#0B0E14] border-white/10 text-slate-200 hover:border-white/25"
                        }`}
                      >
                        <span className="flex items-center gap-2.5 min-w-0">
                          <span className={`w-4 h-4 shrink-0 ${opt.previewClass}`} />
                          <span className="truncate">{opt.label}</span>
                        </span>
                        <span className="text-[10px] shrink-0">
                          {active ? "កំពុងប្រើ" : ""}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="px-5 py-3 border-t border-white/10 bg-[#0B0E14]/80 flex items-center justify-between gap-3 shrink-0">
          <span className="text-[11px] text-slate-400">
            ការផ្លាស់ប្តូរត្រូវបានរក្សាទុកស្វ័យប្រវត្តិ
          </span>
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-1.5 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold whitespace-nowrap transition-colors"
          >
            រួចរាល់
          </button>
        </div>
      </div>
    </div>
  );
};
