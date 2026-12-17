import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  BookmarkPlus,
  Check,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Trash2,
  Users,
  Wand2,
} from "lucide-react";
import {
  APSARA_VOICES,
  EMOTION_MODES,
  type ApsaraVoice,
  type EmotionKey,
  type PresetKey,
} from "../data/apsaraCatalog";
import type { CharacterProfile, SpeakerAgeGroup } from "../types/drama";
import {
  APSARA_REPO_SLUG,
  type SyncedManifestResponse,
} from "../utils/apsaraRepoSync";
import { fetchJsonSafe } from "../utils/safeFetchJson";
import {
  buildCustomPresetAssignments,
  buildEnsembleAssignments,
  CAST_ENSEMBLE_PRESETS,
  CHARACTER_VOICE_PRESETS,
  createCustomCastPreset,
  FEATURED_SPEAKING_STYLES,
  getActivePresetIdForCharacter,
  getPresetsForCharacter,
  loadCustomCastPresets,
  resolveCharacterVoicePreset,
  saveCustomCastPresets,
  type CastEnsemblePreset,
  type CharacterVoiceAssignment,
  type CharacterVoicePreset,
  type CustomCastPreset,
} from "../utils/voiceCastingPresets";

interface VoiceCastingPanelProps {
  characters: CharacterProfile[];
  voices?: ApsaraVoice[];
  syncedRepoSlug?: string;
  syncedAt?: string | null;
  onManifestSynced?: (data: SyncedManifestResponse) => void;
  onAssignVoiceToCharacter: (characterId: string, voiceId: string) => void;
  onAssignVoicePresetToCharacter?: (
    characterId: string,
    voiceId: string,
    emotion?: EmotionKey,
    preset?: PresetKey
  ) => void;
  onAssignVoiceBatch?: (
    assignments: CharacterVoiceAssignment[],
    presetLabel?: string
  ) => void;
  onAddCharacter: (
    name: string,
    gender: "female" | "male",
    voiceId: string,
    ageGroup?: SpeakerAgeGroup
  ) => void;
}

type VoiceFilter = "all" | "clone" | "female" | "male" | "khmer" | "english";

function formatAgeLabelKhmer(ageGroup?: SpeakerAgeGroup): string {
  if (ageGroup === "child") return "ក្មេង";
  if (ageGroup === "teen") return "យុវវ័យ";
  if (ageGroup === "senior") return "ចាស់";
  return "ពេញវ័យ";
}

export const VoiceCastingPanel: React.FC<VoiceCastingPanelProps> = ({
  characters,
  voices = APSARA_VOICES,
  syncedRepoSlug = APSARA_REPO_SLUG,
  syncedAt,
  onManifestSynced,
  onAssignVoiceToCharacter,
  onAssignVoicePresetToCharacter,
  onAssignVoiceBatch,
  onAddCharacter,
}) => {
  const [filter, setFilter] = useState<VoiceFilter>("all");
  const [search, setSearch] = useState("");
  const [activeCharId, setActiveCharId] = useState<string>(characters[0]?.id || "");
  const [playingVoiceId, setPlayingVoiceId] = useState<string | null>(null);
  const [syncMessage, setSyncMessage] = useState<string | null>(() =>
    syncedAt ? `បានភ្ជាប់សាជាថ្មីពី ${syncedRepoSlug}` : null
  );
  const [isSyncing, setIsSyncing] = useState(false);

  const [newCharName, setNewCharName] = useState("");
  const [newCharGender, setNewCharGender] = useState<"female" | "male">("female");
  const [newCharAgeGroup, setNewCharAgeGroup] = useState<SpeakerAgeGroup>("adult");
  const [newCharPresetId, setNewCharPresetId] = useState<string>("auto");

  const [showAllCharPresets, setShowAllCharPresets] = useState(false);
  const [activeEnsembleId, setActiveEnsembleId] = useState<string | null>(null);
  const [presetFeedback, setPresetFeedback] = useState<string | null>(null);
  const [customPresets, setCustomPresets] = useState<CustomCastPreset[]>(() =>
    loadCustomCastPresets()
  );
  const [isSavingCustomPreset, setIsSavingCustomPreset] = useState(false);
  const [customPresetName, setCustomPresetName] = useState("");

  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    if (characters.length > 0 && !characters.some((c) => c.id === activeCharId)) {
      setActiveCharId(characters[0].id);
    }
  }, [characters, activeCharId]);

  useEffect(() => {
    return () => {
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
    };
  }, []);

  const customCloneCount = useMemo(
    () => voices.filter((v) => v.isCustomClone).length,
    [voices]
  );

  const filteredVoices = useMemo(() => {
    return voices.filter((v) => {
      if (filter === "clone" && !v.isCustomClone) return false;
      if (filter === "female" && v.gender !== "female") return false;
      if (filter === "male" && v.gender !== "male") return false;
      if (filter === "khmer" && v.language !== "Khmer") return false;
      if (filter === "english" && v.language !== "English") return false;
      if (search.trim()) {
        const q = search.trim().toLowerCase();
        return (
          v.name.toLowerCase().includes(q) ||
          v.khmerRole.toLowerCase().includes(q) ||
          (v.ageLabel || "").toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [voices, filter, search]);

  const handlePreviewVoice = (voice: ApsaraVoice) => {
    if (playingVoiceId === voice.id && audioRef.current) {
      audioRef.current.pause();
      setPlayingVoiceId(null);
      return;
    }
    if (audioRef.current) {
      audioRef.current.pause();
    }
    const audio = new Audio(voice.sampleUrl);
    audioRef.current = audio;
    setPlayingVoiceId(voice.id);
    audio.onended = () => setPlayingVoiceId(null);
    audio.onerror = () => setPlayingVoiceId(null);
    void audio.play().catch(() => setPlayingVoiceId(null));
  };

  const handleSyncGithub = async () => {
    setIsSyncing(true);
    setSyncMessage(null);
    try {
      const data = await fetchJsonSafe<SyncedManifestResponse>(
        "/api/apsara/manifest?force=1",
        {},
        { fallbackError: "មិនអាចភ្ជាប់ GitHub បានទេ" }
      );
      onManifestSynced?.(data);
      const repoLabel = data.repoSlug || APSARA_REPO_SLUG;
      const totalLabel = data.totalCatalogVoices ?? voices.length;
      const sha = data.commitSha ? ` · ${data.commitSha}` : "";
      const audioCount =
        typeof data.cachedAudioFiles === "number" && data.cachedAudioFiles > 0
          ? ` · ${data.cachedAudioFiles} audio`
          : "";
      setSyncMessage(
        `បានទាញយក ${data.voiceCount ?? 23} សំឡេងដើម (សរុប ${totalLabel} សំឡេង) ពី ${repoLabel}${sha}${audioCount}`
      );
    } catch (err) {
      setSyncMessage(
        err instanceof Error ? err.message : "មិនអាចភ្ជាប់ GitHub បានទេ"
      );
    } finally {
      setIsSyncing(false);
    }
  };

  const applyCharacterVoicePreset = (
    char: CharacterProfile,
    preset: CharacterVoicePreset
  ) => {
    const resolved = resolveCharacterVoicePreset(preset, voices);
    if (!resolved) return;
    setActiveEnsembleId(null);
    if (onAssignVoicePresetToCharacter) {
      onAssignVoicePresetToCharacter(
        char.id,
        resolved.voice.id,
        resolved.emotion,
        resolved.preset
      );
    } else {
      onAssignVoiceToCharacter(char.id, resolved.voice.id);
    }
    setPresetFeedback(
      `បានអនុវត្ត Preset «${preset.label}» (${resolved.voice.name}) ឱ្យ «${char.name}»`
    );
  };

  const applyCharacterSpeakingStyle = (
    char: CharacterProfile,
    emotion: EmotionKey,
    preset?: PresetKey,
    styleLabel?: string
  ) => {
    setActiveEnsembleId(null);
    if (onAssignVoicePresetToCharacter) {
      onAssignVoicePresetToCharacter(char.id, char.defaultVoiceId, emotion, preset);
    } else {
      onAssignVoiceToCharacter(char.id, char.defaultVoiceId);
    }
    const label = styleLabel || EMOTION_MODES[emotion]?.khmerLabel || emotion;
    setPresetFeedback(`បានប្តូរស្ទីលនិយាយ «${label}» ឱ្យ «${char.name}»`);
  };

  const applyEnsemblePreset = (ensemble: CastEnsemblePreset) => {
    const assignments = buildEnsembleAssignments(ensemble, characters, voices);
    if (assignments.length === 0) return;
    setActiveEnsembleId(ensemble.id);
    if (onAssignVoiceBatch) {
      onAssignVoiceBatch(assignments, ensemble.label);
    } else if (assignments[0]) {
      onAssignVoiceToCharacter(assignments[0].characterId, assignments[0].voiceId);
    }
    setPresetFeedback(
      `បានរៀបចំឈុតសំឡេង «${ensemble.label}» សម្រាប់តួអង្គទាំង ${assignments.length}`
    );
  };

  const applyCustomPreset = (custom: CustomCastPreset) => {
    const assignments = buildCustomPresetAssignments(custom, characters, voices);
    if (assignments.length === 0) {
      setPresetFeedback(`មិនមានតួអង្គត្រូវគ្នាសម្រាប់ឈុត «${custom.name}» ទេ`);
      return;
    }
    setActiveEnsembleId(custom.id);
    if (onAssignVoiceBatch) {
      onAssignVoiceBatch(assignments, custom.name);
    } else if (assignments[0]) {
      onAssignVoiceToCharacter(assignments[0].characterId, assignments[0].voiceId);
    }
    setPresetFeedback(
      `បានទាញយកឈុតសំឡេង «${custom.name}» សម្រាប់តួអង្គ ${assignments.length}`
    );
  };

  const handleSaveCustomPreset = () => {
    if (characters.length === 0) return;
    const created = createCustomCastPreset(
      customPresetName.trim() || `ឈុតតួអង្គ ${customPresets.length + 1}`,
      characters
    );
    const next = [created, ...customPresets].slice(0, 12);
    setCustomPresets(next);
    saveCustomCastPresets(next);
    setActiveEnsembleId(created.id);
    setCustomPresetName("");
    setIsSavingCustomPreset(false);
    setPresetFeedback(`បានរក្សាទុកឈុតសំឡេង «${created.name}»`);
  };

  const handleDeleteCustomPreset = (presetId: string) => {
    const next = customPresets.filter((p) => p.id !== presetId);
    setCustomPresets(next);
    saveCustomCastPresets(next);
    if (activeEnsembleId === presetId) {
      setActiveEnsembleId(null);
    }
  };

  const activeChar = characters.find((c) => c.id === activeCharId) || characters[0];

  const activeCharPresets = useMemo(
    () => getPresetsForCharacter(activeChar, showAllCharPresets),
    [activeChar, showAllCharPresets]
  );

  const activeCharMatchedPresetId = useMemo(
    () => getActivePresetIdForCharacter(activeChar, voices),
    [activeChar, voices]
  );

  const newCharPresetOptions = useMemo(
    () =>
      getPresetsForCharacter(
        { gender: newCharGender, ageGroup: newCharAgeGroup },
        false
      ),
    [newCharGender, newCharAgeGroup]
  );

  return (
    <div className="w-full px-2 sm:px-3 md:px-4 pt-6 pb-6 space-y-6">
      {/* Top Character Roster + GitHub Sync Bar */}
      <div className="bg-[#121722] border border-white/10 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-white/10">
          <div>
            <h2 className="text-lg font-semibold text-white">
              បន្ទប់រៀបចំសំឡេងតួអង្គ — ApsaraVox Studio ({voices.length} សំឡេង)
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              ភ្ជាប់សាជាថ្មីពី {syncedRepoSlug} · ជ្រើសតួអង្គ រួចជ្រើស Preset សំឡេង ឬសំឡេង ApsaraVox / Clone ផ្ទាល់ខ្លួន។
            </p>
          </div>

          <div className="flex items-center gap-3">
            {syncMessage && (
              <span className="text-xs text-emerald-300">{syncMessage}</span>
            )}
            <button
              type="button"
              onClick={handleSyncGithub}
              disabled={isSyncing}
              className="px-3.5 py-2 rounded border border-white/10 bg-white/5 hover:bg-white/10 text-xs font-medium text-slate-200 flex items-center gap-2 transition-colors whitespace-nowrap shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isSyncing ? "animate-spin" : ""}`} />
              <span>ផ្ទៀងផ្ទាត់សំឡេងពី GitHub</span>
            </button>
          </div>
        </div>

        {/* Ensemble Voice Selection Presets Bar */}
        {characters.length > 0 && (
          <div className="pt-4 pb-3 border-b border-white/10 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
                <Wand2 className="w-3.5 h-3.5 text-amber-400" />
                <span>ឈុត Preset សំឡេងសម្រាប់តួអង្គទាំងអស់</span>
              </div>
              <div className="flex items-center gap-2">
                {presetFeedback && (
                  <span className="text-xs text-emerald-300">{presetFeedback}</span>
                )}
                {!isSavingCustomPreset ? (
                  <button
                    type="button"
                    onClick={() => setIsSavingCustomPreset(true)}
                    className="px-2.5 py-1 rounded border border-white/10 bg-white/5 hover:bg-white/10 text-xs text-slate-200 flex items-center gap-1.5 transition-colors whitespace-nowrap"
                  >
                    <BookmarkPlus className="w-3.5 h-3.5 text-amber-400" />
                    <span>រក្សាទុកឈុតបច្ចុប្បន្ន</span>
                  </button>
                ) : (
                  <div className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={customPresetName}
                      onChange={(e) => setCustomPresetName(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") handleSaveCustomPreset();
                        if (e.key === "Escape") setIsSavingCustomPreset(false);
                      }}
                      placeholder="ឈ្មោះឈុតសំឡេង..."
                      className="px-2.5 py-1 rounded bg-[#0B0E14] border border-amber-500/40 text-xs text-white focus:outline-none w-40"
                    />
                    <button
                      type="button"
                      onClick={handleSaveCustomPreset}
                      className="px-2.5 py-1 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold transition-colors"
                    >
                      រក្សាទុក
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setIsSavingCustomPreset(false);
                        setCustomPresetName("");
                      }}
                      className="px-2 py-1 rounded bg-white/5 hover:bg-white/10 text-xs text-slate-300 transition-colors"
                    >
                      បោះបង់
                    </button>
                  </div>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {CAST_ENSEMBLE_PRESETS.map((ensemble) => {
                const isSelected = activeEnsembleId === ensemble.id;
                return (
                  <button
                    key={ensemble.id}
                    type="button"
                    title={ensemble.description}
                    onClick={() => applyEnsemblePreset(ensemble)}
                    className={`px-3 py-1.5 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                      isSelected
                        ? "bg-amber-500/20 border-amber-500/60 text-amber-200"
                        : "bg-[#0B0E14] border-white/10 text-slate-300 hover:border-amber-500/40 hover:text-white"
                    }`}
                  >
                    <Sparkles className="w-3 h-3 text-amber-400 shrink-0" />
                    <span>{ensemble.label}</span>
                  </button>
                );
              })}

              {customPresets.map((custom) => {
                const isSelected = activeEnsembleId === custom.id;
                return (
                  <div
                    key={custom.id}
                    className={`inline-flex items-center rounded-md border text-xs transition-colors ${
                      isSelected
                        ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-200"
                        : "bg-[#0B0E14] border-white/15 text-slate-200 hover:border-white/30"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => applyCustomPreset(custom)}
                      className="px-2.5 py-1.5 font-medium whitespace-nowrap"
                    >
                      {custom.name}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteCustomPreset(custom.id)}
                      title="លុបឈុតសំឡេងនេះ"
                      aria-label={`លុបឈុត ${custom.name}`}
                      className="pr-2 pl-1 py-1.5 text-slate-400 hover:text-rose-400 transition-colors"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Drama Characters List */}
        <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-4 gap-3 pt-4">
          {characters.map((char) => {
            const assignedVoice =
              voices.find((v) => v.id === char.defaultVoiceId) || voices[0];
            const isSelected = char.id === activeChar?.id;
            const isPreviewingCharVoice =
              assignedVoice && playingVoiceId === assignedVoice.id;
            const matchedPresetId = getActivePresetIdForCharacter(char, voices);
            const charPresetOptions = getPresetsForCharacter(char, true);

            return (
              <div
                key={char.id}
                role="button"
                tabIndex={0}
                onClick={() => setActiveCharId(char.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setActiveCharId(char.id);
                  }
                }}
                className={`text-left p-3.5 rounded-lg border transition-colors cursor-pointer flex flex-col justify-between gap-2.5 ${
                  isSelected
                    ? "bg-amber-500/12 border-amber-500/60"
                    : "bg-[#0B0E14] border-white/10 hover:border-white/25"
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-white truncate">
                      {char.name}
                    </span>
                    <span className="text-[11px] text-slate-400 shrink-0">
                      {char.gender === "female" ? "ស្រី" : "ប្រុស"} ·{" "}
                      {formatAgeLabelKhmer(char.ageGroup)}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1 truncate">
                    {char.roleLabel}
                  </p>
                </div>

                <div className="pt-2 border-t border-white/10 space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="text-slate-400 shrink-0">សំឡេងបច្ចុប្បន្ន</span>
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="font-medium text-amber-300 truncate">
                        {assignedVoice?.name || "—"}
                      </span>
                      {assignedVoice && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            handlePreviewVoice(assignedVoice);
                          }}
                          title={`ស្ដាប់សំឡេង ${assignedVoice.name}`}
                          aria-label={`ស្ដាប់សំឡេង ${assignedVoice.name}`}
                          className={`p-1 rounded border transition-colors shrink-0 ${
                            isPreviewingCharVoice
                              ? "bg-amber-500 text-slate-950 border-amber-400"
                              : "bg-white/5 border-white/10 text-slate-300 hover:text-white hover:bg-white/10"
                          }`}
                        >
                          {isPreviewingCharVoice ? (
                            <Square className="w-2.5 h-2.5" />
                          ) : (
                            <Play className="w-2.5 h-2.5" />
                          )}
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Quick Voice Preset & Speaking Style Selectors on Character Card */}
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="space-y-1.5"
                  >
                    <select
                      aria-label={`Preset សំឡេងសម្រាប់ ${char.name}`}
                      value={matchedPresetId || ""}
                      onChange={(e) => {
                        const preset = CHARACTER_VOICE_PRESETS.find(
                          (p) => p.id === e.target.value
                        );
                        if (preset) {
                          setActiveCharId(char.id);
                          applyCharacterVoicePreset(char, preset);
                        }
                      }}
                      className="w-full px-2 py-1.5 rounded bg-[#121722] border border-white/10 text-[11px] text-slate-200 focus:outline-none focus:border-amber-500/60"
                    >
                      <option value="">
                        Preset សំឡេងតួអង្គ ({assignedVoice?.name || "ផ្ទាល់ខ្លួន"})
                      </option>
                      {charPresetOptions.map((preset) => {
                        const resolved = resolveCharacterVoicePreset(preset, voices);
                        return (
                          <option key={preset.id} value={preset.id}>
                            {preset.label} ({resolved?.voice.name || "Auto"})
                          </option>
                        );
                      })}
                    </select>

                    <select
                      aria-label={`ស្ទីលនិយាយសម្រាប់ ${char.name}`}
                      value={char.defaultEmotion || "natural"}
                      onChange={(e) => {
                        const nextEmotion = e.target.value as EmotionKey;
                        const featured = FEATURED_SPEAKING_STYLES.find(
                          (s) => s.emotion === nextEmotion
                        );
                        setActiveCharId(char.id);
                        applyCharacterSpeakingStyle(
                          char,
                          nextEmotion,
                          featured?.preset
                        );
                      }}
                      className="w-full px-2 py-1 rounded bg-[#121722] border border-white/10 text-[11px] text-amber-200/90 focus:outline-none focus:border-amber-500/60"
                    >
                      {Object.values(EMOTION_MODES).map((em) => (
                        <option key={em.key} value={em.key}>
                          ស្ទីល៖ {em.khmerLabel}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>
            );
          })}

          {/* Add New Character Form */}
          <div className="p-3.5 rounded-lg border border-dashed border-white/15 bg-[#0B0E14]/60 flex flex-col justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs font-medium text-slate-300">
              <Users className="w-3.5 h-3.5 text-amber-400" />
              <span>បន្ថែមតួអង្គថ្មី</span>
            </div>
            <div className="flex items-center gap-1.5">
              <input
                type="text"
                value={newCharName}
                onChange={(e) => setNewCharName(e.target.value)}
                placeholder="ឈ្មោះតួអង្គ..."
                className="flex-1 min-w-0 px-2.5 py-1.5 rounded bg-[#121722] border border-white/10 text-xs text-white focus:outline-none focus:border-amber-500/60"
              />
              <select
                value={newCharGender}
                onChange={(e) => {
                  setNewCharGender(e.target.value as "female" | "male");
                  setNewCharPresetId("auto");
                }}
                className="px-2 py-1.5 rounded bg-[#121722] border border-white/10 text-xs text-slate-200"
              >
                <option value="female">ស្រី</option>
                <option value="male">ប្រុស</option>
              </select>
              <select
                value={newCharAgeGroup}
                onChange={(e) => {
                  setNewCharAgeGroup(e.target.value as SpeakerAgeGroup);
                  setNewCharPresetId("auto");
                }}
                className="px-2 py-1.5 rounded bg-[#121722] border border-white/10 text-xs text-slate-200"
              >
                <option value="adult">ពេញវ័យ</option>
                <option value="senior">ចាស់</option>
                <option value="teen">យុវវ័យ</option>
                <option value="child">ក្មេង</option>
              </select>
            </div>
            <select
              aria-label="ជ្រើស Preset សំឡេងចាប់ផ្តើម"
              value={newCharPresetId}
              onChange={(e) => setNewCharPresetId(e.target.value)}
              className="w-full px-2 py-1.5 rounded bg-[#121722] border border-white/10 text-[11px] text-slate-300 focus:outline-none focus:border-amber-500/60"
            >
              <option value="auto">Preset ស្វ័យប្រវត្តិតាមភេទ និងវ័យ</option>
              {newCharPresetOptions.map((preset) => {
                const resolved = resolveCharacterVoicePreset(preset, voices);
                return (
                  <option key={preset.id} value={preset.id}>
                    {preset.label} · {resolved?.voice.name || "Auto"}
                  </option>
                );
              })}
            </select>
            <button
              type="button"
              onClick={() => {
                if (!newCharName.trim()) return;
                const chosenPreset =
                  newCharPresetId !== "auto"
                    ? CHARACTER_VOICE_PRESETS.find((p) => p.id === newCharPresetId)
                    : undefined;
                const resolvedPresetVoice = chosenPreset
                  ? resolveCharacterVoicePreset(chosenPreset, voices)?.voice.id
                  : undefined;

                const voiceMap: Record<string, string> = {
                  "female:child": "12966",
                  "male:child": "16985",
                  "female:teen": "40",
                  "male:teen": "86",
                  "female:senior": "85",
                  "male:senior": "89",
                  "female:adult": "16994",
                  "male:adult": "16993",
                };
                const fallbackVoice =
                  resolvedPresetVoice ||
                  voiceMap[`${newCharGender}:${newCharAgeGroup}`] ||
                  (newCharGender === "female" ? "16994" : "16993");
                onAddCharacter(
                  newCharName.trim(),
                  newCharGender,
                  fallbackVoice,
                  newCharAgeGroup
                );
                setNewCharName("");
                setNewCharPresetId("auto");
              }}
              className="w-full py-1.5 rounded bg-white/10 hover:bg-white/15 text-xs font-medium text-white transition-colors"
            >
              + បន្ថែមតួអង្គ
            </button>
          </div>
        </div>

        {/* Active Character Speaking Style & Role Presets Strip */}
        {activeChar && (
          <div className="mt-4 pt-4 border-t border-white/10 space-y-3">
            {/* Quick Speaking Style Bar */}
            <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-white/5">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-slate-200">
                  ស្ទីលនិយាយសម្រាប់ «{activeChar.name}»៖
                </span>
                {FEATURED_SPEAKING_STYLES.map((style) => {
                  const isActiveStyle = activeChar.defaultEmotion === style.emotion;
                  return (
                    <button
                      key={style.id}
                      type="button"
                      onClick={() =>
                        applyCharacterSpeakingStyle(
                          activeChar,
                          style.emotion,
                          style.preset,
                          style.label
                        )
                      }
                      className={`px-2.5 py-1 rounded border text-xs font-medium transition-colors whitespace-nowrap ${
                        isActiveStyle
                          ? "bg-amber-500 text-slate-950 border-amber-400 font-semibold"
                          : "bg-[#0B0E14] border-white/10 text-slate-200 hover:border-amber-500/40"
                      }`}
                    >
                      {style.label}
                    </button>
                  );
                })}
              </div>

              <select
                aria-label={`ជ្រើសស្ទីលនិយាយទាំងអស់សម្រាប់ ${activeChar.name}`}
                value={activeChar.defaultEmotion || "natural"}
                onChange={(e) => {
                  const nextEmotion = e.target.value as EmotionKey;
                  const featured = FEATURED_SPEAKING_STYLES.find(
                    (s) => s.emotion === nextEmotion
                  );
                  applyCharacterSpeakingStyle(
                    activeChar,
                    nextEmotion,
                    featured?.preset
                  );
                }}
                className="px-2.5 py-1 rounded bg-[#0B0E14] border border-white/10 text-xs text-slate-200 focus:outline-none focus:border-amber-500/60"
              >
                {Object.values(EMOTION_MODES).map((em) => (
                  <option key={em.key} value={em.key}>
                    ស្ទីល៖ {em.khmerLabel}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-semibold text-white">
                  Preset សំឡេងរហ័សសម្រាប់ «{activeChar.name}»
                </span>
                <span className="text-slate-400">
                  ({activeChar.gender === "female" ? "ស្រី" : "ប្រុស"} ·{" "}
                  {formatAgeLabelKhmer(activeChar.ageGroup)})
                </span>
              </div>
              <button
                type="button"
                onClick={() => setShowAllCharPresets((prev) => !prev)}
                className="text-xs text-amber-300 hover:text-amber-200 transition-colors"
              >
                {showAllCharPresets
                  ? "បង្ហាញតែ Preset សមស្រប"
                  : `បង្ហាញ Preset ទាំងអស់ (${CHARACTER_VOICE_PRESETS.length})`}
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
              {activeCharPresets.map((preset) => {
                const resolved = resolveCharacterVoicePreset(preset, voices);
                if (!resolved) return null;
                const isActivePreset =
                  activeCharMatchedPresetId === preset.id ||
                  activeChar.defaultVoiceId === resolved.voice.id;
                const isPlayingPreset = playingVoiceId === resolved.voice.id;

                return (
                  <div
                    key={preset.id}
                    className={`p-2.5 rounded-lg border transition-colors flex items-center justify-between gap-2 ${
                      isActivePreset
                        ? "bg-amber-500/15 border-amber-500/60"
                        : "bg-[#0B0E14] border-white/10 hover:border-white/25"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => applyCharacterVoicePreset(activeChar, preset)}
                      className="flex-1 min-w-0 text-left"
                    >
                      <div className="flex items-center gap-1.5">
                        {isActivePreset && (
                          <Check className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                        )}
                        <span className="text-xs font-semibold text-white truncate">
                          {preset.label}
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5 truncate">
                        {preset.subtitle}
                      </p>
                    </button>

                    <button
                      type="button"
                      onClick={() => handlePreviewVoice(resolved.voice)}
                      title={`ស្ដាប់គំរូ ${resolved.voice.name}`}
                      aria-label={`ស្ដាប់គំរូ ${resolved.voice.name}`}
                      className={`p-1.5 rounded border text-xs transition-colors shrink-0 ${
                        isPlayingPreset
                          ? "bg-amber-500 text-slate-950 border-amber-400"
                          : "bg-white/5 border-white/10 text-slate-300 hover:text-white hover:bg-white/10"
                      }`}
                    >
                      {isPlayingPreset ? (
                        <Square className="w-3 h-3" />
                      ) : (
                        <Play className="w-3 h-3" />
                      )}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Filter & Search Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-[#121722] border border-white/10 rounded-lg">
          {(
            [
              ["all", `ទាំងអស់ (${voices.length})`],
              ...(customCloneCount > 0
                ? ([["clone", `Clone ផ្ទាល់ខ្លួន (${customCloneCount})`]] as Array<[VoiceFilter, string]>)
                : []),
              ["female", "សំឡេងស្រី"],
              ["male", "សំឡេងប្រុស"],
              ["khmer", "ភាសាខ្មែរ"],
              ["english", "ភាសាអង់គ្លេស"],
            ] as Array<[VoiceFilter, string]>
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setFilter(key)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                filter === key
                  ? "bg-amber-500 text-slate-950 font-semibold"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-72">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="ស្វែងរកឈ្មោះ ឬតួនាទីសំឡេង..."
            className="w-full pl-9 pr-3 py-2 rounded-lg bg-[#121722] border border-white/10 text-xs text-white focus:outline-none focus:border-amber-500/60"
          />
        </div>
      </div>

      {/* ApsaraVox Voices Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {filteredVoices.map((voice) => {
          const isAssignedToActive = activeChar?.defaultVoiceId === voice.id;
          const isPlayingThis = playingVoiceId === voice.id;
          return (
            <div
              key={voice.id}
              className={`p-4 rounded-lg border transition-colors flex flex-col justify-between gap-3 ${
                isAssignedToActive
                  ? "bg-amber-500/10 border-amber-500/50"
                  : "bg-[#121722] border-white/10 hover:border-white/20"
              }`}
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-white">{voice.name}</h3>
                    <div className="flex items-center gap-2 text-xs text-slate-400 mt-0.5">
                      <span>{voice.gender === "female" ? "សំឡេងស្រី" : "សំឡេងប្រុស"}</span>
                      <span aria-hidden="true">·</span>
                      <span>{voice.ageLabel || voice.category}</span>
                      <span aria-hidden="true">·</span>
                      <span>{voice.language}</span>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => handlePreviewVoice(voice)}
                    className={`px-2.5 py-1.5 rounded border text-xs font-medium flex items-center gap-1.5 transition-colors shrink-0 ${
                      isPlayingThis
                        ? "bg-amber-500 text-slate-950 border-amber-400"
                        : "bg-white/5 border-white/10 text-slate-200 hover:bg-white/10"
                    }`}
                  >
                    {isPlayingThis ? (
                      <>
                        <Square className="w-3 h-3" />
                        <span>បញ្ឈប់</span>
                      </>
                    ) : (
                      <>
                        <Play className="w-3 h-3" />
                        <span>ស្ដាប់គំរូ</span>
                      </>
                    )}
                  </button>
                </div>

                <p className="text-xs text-amber-200/90 mt-2.5 font-medium">
                  {voice.khmerRole}
                </p>
                <p className="text-xs text-slate-400 mt-1 line-clamp-2 leading-relaxed">
                  {voice.conversationalSample.replace(/<[^>]+>/g, "")}
                </p>
              </div>

              {activeChar && (
                <button
                  type="button"
                  onClick={() => onAssignVoiceToCharacter(activeChar.id, voice.id)}
                  className={`w-full py-2 rounded text-xs font-medium flex items-center justify-center gap-1.5 transition-colors ${
                    isAssignedToActive
                      ? "bg-emerald-500/20 border border-emerald-500/40 text-emerald-300"
                      : "bg-white/5 hover:bg-amber-500 hover:text-slate-950 border border-white/10 text-slate-200"
                  }`}
                >
                  {isAssignedToActive && <Check className="w-3.5 h-3.5" />}
                  <span>
                    {isAssignedToActive
                      ? `កំពុងប្រើសម្រាប់ «${activeChar.name}»`
                      : `ជ្រើសឱ្យតួអង្គ «${activeChar.name}»`}
                  </span>
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};

