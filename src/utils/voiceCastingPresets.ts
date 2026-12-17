import type { ApsaraVoice, EmotionKey, PresetKey } from "../data/apsaraCatalog.ts";
import type { CharacterProfile, SpeakerAgeGroup } from "../types/drama.ts";

export interface CharacterVoicePreset {
  id: string;
  label: string;
  subtitle: string;
  gender: "female" | "male";
  ageGroup: SpeakerAgeGroup;
  language: "Khmer" | "English";
  preferredVoiceIds: string[];
  defaultEmotion: EmotionKey;
  defaultPreset: PresetKey;
}

export interface CastEnsemblePreset {
  id: string;
  label: string;
  description: string;
  femalePools: Record<SpeakerAgeGroup, string[]>;
  malePools: Record<SpeakerAgeGroup, string[]>;
  emotionByAge?: Partial<Record<SpeakerAgeGroup, EmotionKey>>;
}

export interface CustomCastPresetAssignment {
  characterId: string;
  characterName: string;
  voiceId: string;
  emotion?: EmotionKey;
}

export interface CustomCastPreset {
  id: string;
  name: string;
  createdAt: string;
  assignments: CustomCastPresetAssignment[];
}

export interface CharacterVoiceAssignment {
  characterId: string;
  voiceId: string;
  emotion?: EmotionKey;
  preset?: PresetKey;
}

export interface SpeakingStyleOption {
  id: string;
  label: string;
  emotion: EmotionKey;
  preset: PresetKey;
}

export const FEATURED_SPEAKING_STYLES: SpeakingStyleOption[] = [
  {
    id: "natural",
    label: "និយាយធម្មតា",
    emotion: "natural",
    preset: "natural_casual",
  },
  {
    id: "comedic",
    label: "និយាយបែបកំប្លែង",
    emotion: "comedic_funny",
    preset: "comedic",
  },
  {
    id: "stern",
    label: "និយាយម៉ឺងម៉ាត់",
    emotion: "stern_firm",
    preset: "stern_serious",
  },
  {
    id: "laughing",
    label: "សើចសប្បាយ",
    emotion: "happy_laugh",
    preset: "short_reel",
  },
];

export const CUSTOM_CAST_PRESETS_STORAGE_KEY =
  "apsaradub_custom_voice_cast_presets_v1";

export const CHARACTER_VOICE_PRESETS: CharacterVoicePreset[] = [
  {
    id: "palace_heroine",
    label: "ព្រះនាង / តួឯកស្រីទន់ភ្លន់",
    subtitle: "Sota · មានមនោសញ្ចេតនា",
    gender: "female",
    ageGroup: "adult",
    language: "Khmer",
    preferredVoiceIds: ["16994", "91", "88"],
    defaultEmotion: "sad_tearful",
    defaultPreset: "storyteller",
  },
  {
    id: "lyrical_actress",
    label: "នារីនិទាន & ស្នេហារ៉ូមែនទិក",
    subtitle: "Maly · ទឹកដមផ្អែមល្ហែម",
    gender: "female",
    ageGroup: "adult",
    language: "Khmer",
    preferredVoiceIds: ["91", "16994", "88"],
    defaultEmotion: "natural",
    defaultPreset: "storyteller",
  },
  {
    id: "noble_hostess",
    label: "ពិធីការិនី / ស្ត្រីឆ្លាតវៃ",
    subtitle: "Soklin · ច្បាស់លាស់ ម៉ឺងម៉ាត់",
    gender: "female",
    ageGroup: "adult",
    language: "Khmer",
    preferredVoiceIds: ["16991", "90", "88"],
    defaultEmotion: "stern_firm",
    defaultPreset: "stern_serious",
  },
  {
    id: "comedic_female",
    label: "នារីនិយាយបែបកំប្លែង",
    subtitle: "Bosba · កំប្លុកកំប្លែង លេងសើច",
    gender: "female",
    ageGroup: "teen",
    language: "Khmer",
    preferredVoiceIds: ["40", "12966", "91"],
    defaultEmotion: "comedic_funny",
    defaultPreset: "comedic",
  },
  {
    id: "natural_female",
    label: "នារីនិយាយធម្មតា",
    subtitle: "Maly · សន្ទនាធម្មជាតិ ប្រចាំថ្ងៃ",
    gender: "female",
    ageGroup: "adult",
    language: "Khmer",
    preferredVoiceIds: ["91", "88", "16994"],
    defaultEmotion: "natural",
    defaultPreset: "natural_casual",
  },
  {
    id: "youthful_girl",
    label: "នារីវ័យក្មេងសើចសប្បាយ",
    subtitle: "Nita · ស្រស់ស្រាយ សើចសប្បាយ",
    gender: "female",
    ageGroup: "teen",
    language: "Khmer",
    preferredVoiceIds: ["12966", "40", "91"],
    defaultEmotion: "happy_laugh",
    defaultPreset: "short_reel",
  },
  {
    id: "sweet_child_girl",
    label: "កុមារី / ប្អូនស្រីតូច",
    subtitle: "Nita · ផ្អែមស្រួយ គួរឱ្យស្រឡាញ់",
    gender: "female",
    ageGroup: "child",
    language: "Khmer",
    preferredVoiceIds: ["12966", "40", "16987"],
    defaultEmotion: "happy_laugh",
    defaultPreset: "short_reel",
  },
  {
    id: "warm_elder_female",
    label: "ម្តាយ / អ្នកគ្រូកក់ក្តៅ",
    subtitle: "Mey · លួងលោម ទន់ភ្លន់",
    gender: "female",
    ageGroup: "senior",
    language: "Khmer",
    preferredVoiceIds: ["16987", "85", "88"],
    defaultEmotion: "empathetic_comfort",
    defaultPreset: "teacher",
  },
  {
    id: "hero_lead_male",
    label: "តួឯកប្រុសមនោសញ្ចេតនា",
    subtitle: "Sophon · ស៊ីជម្រៅ កក់ក្តៅ",
    gender: "male",
    ageGroup: "adult",
    language: "Khmer",
    preferredVoiceIds: ["16993", "16989", "36"],
    defaultEmotion: "natural",
    defaultPreset: "storyteller",
  },
  {
    id: "commander_male",
    label: "មេទ័ព / និយាយម៉ឺងម៉ាត់",
    subtitle: "Arun · ម៉ឺងម៉ាត់ អំណាច ដាច់ខាត",
    gender: "male",
    ageGroup: "adult",
    language: "Khmer",
    preferredVoiceIds: ["93", "36", "89"],
    defaultEmotion: "stern_firm",
    defaultPreset: "stern_serious",
  },
  {
    id: "comedic_male",
    label: "បុរសនិយាយបែបកំប្លែង",
    subtitle: "Dara · កំប្លែង លេងសើច រស់រវើក",
    gender: "male",
    ageGroup: "teen",
    language: "Khmer",
    preferredVoiceIds: ["16985", "86", "87"],
    defaultEmotion: "comedic_funny",
    defaultPreset: "comedic",
  },
  {
    id: "natural_male",
    label: "បុរសនិយាយធម្មតា",
    subtitle: "Seth · សន្ទនាធម្មជាតិ ប្រចាំថ្ងៃ",
    gender: "male",
    ageGroup: "adult",
    language: "Khmer",
    preferredVoiceIds: ["16989", "36", "95"],
    defaultEmotion: "natural",
    defaultPreset: "natural_casual",
  },
  {
    id: "wise_elder_male",
    label: "រាជគ្រូ / ព្រឹទ្ធាចារ្យ",
    subtitle: "Oudom · មានទឹកដម ចាស់ទុំ",
    gender: "male",
    ageGroup: "senior",
    language: "Khmer",
    preferredVoiceIds: ["89", "94", "95"],
    defaultEmotion: "empathetic_comfort",
    defaultPreset: "news_anchor",
  },
  {
    id: "energetic_youth_male",
    label: "យុវជនសើចសប្បាយ",
    subtitle: "Setha · រហ័សរហួន សើចសប្បាយ",
    gender: "male",
    ageGroup: "teen",
    language: "Khmer",
    preferredVoiceIds: ["86", "16985", "87"],
    defaultEmotion: "happy_laugh",
    defaultPreset: "short_reel",
  },
  {
    id: "gentle_brother_male",
    label: "បងប្រុសសុភាព / ស្នេហាស្ងប់",
    subtitle: "Chanda · ស្រទន់ ស្ងប់ស្ងាត់",
    gender: "male",
    ageGroup: "adult",
    language: "Khmer",
    preferredVoiceIds: ["95", "16989", "94"],
    defaultEmotion: "empathetic_comfort",
    defaultPreset: "teacher",
  },
  {
    id: "english_female_lead",
    label: "English Female Lead",
    subtitle: "Emma · Warm Conversational",
    gender: "female",
    ageGroup: "adult",
    language: "English",
    preferredVoiceIds: ["18355", "18356"],
    defaultEmotion: "natural",
    defaultPreset: "teacher",
  },
  {
    id: "english_male_lead",
    label: "English Male Lead",
    subtitle: "James · Deep Storyteller",
    gender: "male",
    ageGroup: "adult",
    language: "English",
    preferredVoiceIds: ["18354", "18353"],
    defaultEmotion: "natural",
    defaultPreset: "storyteller",
  },
];

export const CAST_ENSEMBLE_PRESETS: CastEnsemblePreset[] = [
  {
    id: "smart_auto",
    label: "ស្វ័យប្រវត្តិតាមភេទ & អាយុ",
    description: "ផ្គូផ្គងសំឡេងខ្មែរតាមភេទ និងវ័យតួអង្គនីមួយៗដោយស្វ័យប្រវត្តិ (មិនជាន់សំឡេង)",
    femalePools: {
      child: ["12966", "40", "16987"],
      teen: ["40", "12966", "91"],
      adult: ["16994", "91", "16991", "90", "88"],
      senior: ["85", "16987", "88"],
    },
    malePools: {
      child: ["16985", "86", "87"],
      teen: ["86", "16985", "87"],
      adult: ["16993", "93", "36", "16989", "95"],
      senior: ["89", "94", "95"],
    },
  },
  {
    id: "palace_drama",
    label: "រឿងបុរាណរាជវាំង",
    description: "សំឡេងនិទានមនោសញ្ចេតនាជ្រាលជ្រៅសម្រាប់តួអង្គរាជវាំង",
    femalePools: {
      child: ["12966", "40"],
      teen: ["40", "12966", "91"],
      adult: ["16994", "91", "90", "88"],
      senior: ["16987", "85", "88"],
    },
    malePools: {
      child: ["16985", "86"],
      teen: ["86", "16985", "87"],
      adult: ["16993", "89", "93", "16989"],
      senior: ["89", "94", "95"],
    },
  },
  {
    id: "wuxia_action",
    label: "គុននិយម & យុទ្ធសិល្ប៍",
    description: "សំឡេងម៉ឺងម៉ាត់ ស្វាហាប់ និងមានថាមពលសម្រាប់ឈុតប្រយុទ្ធ",
    femalePools: {
      child: ["12966", "40"],
      teen: ["40", "12966"],
      adult: ["16991", "90", "16994", "91"],
      senior: ["85", "16987"],
    },
    malePools: {
      child: ["87", "16985"],
      teen: ["87", "16985", "86"],
      adult: ["93", "36", "16993", "87"],
      senior: ["94", "89", "95"],
    },
  },
  {
    id: "modern_romance",
    label: "ស្នេហាសម័យទំនើប",
    description: "សំឡេងសន្ទនាធម្មជាតិ ក្មេងជាងវ័យ និងរស់រវើកសម្រាប់រឿងសម័យ",
    femalePools: {
      child: ["12966", "40"],
      teen: ["40", "12966", "91"],
      adult: ["91", "40", "12966", "16994", "16987"],
      senior: ["16987", "88", "85"],
    },
    malePools: {
      child: ["16985", "86"],
      teen: ["16985", "86", "87"],
      adult: ["16989", "16985", "86", "36", "16993"],
      senior: ["94", "95", "89"],
    },
  },
  {
    id: "comedy_laughing",
    label: "កំប្លែង & សើចសប្បាយ",
    description: "សំឡេងលេងសើច រស់រវើក កំប្លុកកំប្លែង និងសើចសប្បាយសម្រាប់រឿងកំប្លែង",
    femalePools: {
      child: ["12966", "40"],
      teen: ["40", "12966"],
      adult: ["40", "12966", "91"],
      senior: ["85", "16987"],
    },
    malePools: {
      child: ["16985", "86"],
      teen: ["16985", "86", "87"],
      adult: ["16985", "86", "87", "94"],
      senior: ["94", "89"],
    },
    emotionByAge: {
      child: "happy_laugh",
      teen: "comedic_funny",
      adult: "comedic_funny",
      senior: "happy_laugh",
    },
  },
  {
    id: "podcast_narration",
    label: "ផតខាស & និទានរឿង",
    description: "សំឡេងពិធីករ និងអ្នកនិទានច្បាស់លាស់សម្រាប់បទបង្ហាញ និងរឿងនិទាន",
    femalePools: {
      child: ["12966", "88"],
      teen: ["90", "40"],
      adult: ["90", "16991", "88", "91"],
      senior: ["85", "16987"],
    },
    malePools: {
      child: ["87", "16985"],
      teen: ["87", "86"],
      adult: ["93", "36", "16993", "95"],
      senior: ["89", "94", "95"],
    },
  },
  {
    id: "english_dub",
    label: "English Dub Cast",
    description: "Assigns English ApsaraVox voices across all characters",
    femalePools: {
      child: ["18356", "18355"],
      teen: ["18356", "18355"],
      adult: ["18355", "18356"],
      senior: ["18355", "18356"],
    },
    malePools: {
      child: ["18353", "18354"],
      teen: ["18353", "18354"],
      adult: ["18354", "18353"],
      senior: ["18354", "18353"],
    },
  },
];

export function resolveVoiceFromPool(
  preferredIds: string[],
  voices: ApsaraVoice[],
  gender?: "female" | "male",
  usedVoiceIds?: Set<string>
): ApsaraVoice | null {
  if (voices.length === 0) return null;

  for (const id of preferredIds) {
    const match = voices.find((v) => v.id === id);
    if (match && (!usedVoiceIds || !usedVoiceIds.has(match.id))) {
      return match;
    }
  }

  for (const id of preferredIds) {
    const match = voices.find((v) => v.id === id);
    if (match) return match;
  }

  const genderPool = gender
    ? voices.filter((v) => v.gender === gender)
    : voices;
  const searchPool = genderPool.length > 0 ? genderPool : voices;

  if (usedVoiceIds) {
    const unused = searchPool.find((v) => !usedVoiceIds.has(v.id));
    if (unused) return unused;
  }

  return searchPool[0] || voices[0] || null;
}

export function resolveCharacterVoicePreset(
  preset: CharacterVoicePreset,
  voices: ApsaraVoice[]
): { voice: ApsaraVoice; emotion: EmotionKey; preset: PresetKey } | null {
  const voice = resolveVoiceFromPool(
    preset.preferredVoiceIds,
    voices,
    preset.gender
  );
  if (!voice) return null;
  return {
    voice,
    emotion: preset.defaultEmotion,
    preset: preset.defaultPreset,
  };
}

export function getPresetsForCharacter(
  character: Pick<CharacterProfile, "gender" | "ageGroup"> | undefined,
  showAll = false
): CharacterVoicePreset[] {
  if (!character || showAll) {
    return CHARACTER_VOICE_PRESETS;
  }
  const sameGender = CHARACTER_VOICE_PRESETS.filter(
    (p) => p.gender === character.gender
  );
  const age = character.ageGroup || "adult";
  return [...sameGender].sort((a, b) => {
    const aExact = a.ageGroup === age ? 0 : 1;
    const bExact = b.ageGroup === age ? 0 : 1;
    if (aExact !== bExact) return aExact - bExact;
    const aLang = a.language === "Khmer" ? 0 : 1;
    const bLang = b.language === "Khmer" ? 0 : 1;
    return aLang - bLang;
  });
}

export function getActivePresetIdForCharacter(
  character: Pick<CharacterProfile, "gender" | "ageGroup" | "defaultVoiceId"> | undefined,
  voices: ApsaraVoice[]
): string | null {
  if (!character) return null;
  const exactGenderMatch = CHARACTER_VOICE_PRESETS.find((preset) => {
    if (preset.gender !== character.gender) return false;
    const resolved = resolveCharacterVoicePreset(preset, voices);
    return resolved?.voice.id === character.defaultVoiceId;
  });
  if (exactGenderMatch) return exactGenderMatch.id;

  const anyMatch = CHARACTER_VOICE_PRESETS.find((preset) => {
    const resolved = resolveCharacterVoicePreset(preset, voices);
    return resolved?.voice.id === character.defaultVoiceId;
  });
  return anyMatch?.id || null;
}

export function buildEnsembleAssignments(
  ensemble: CastEnsemblePreset,
  characters: CharacterProfile[],
  voices: ApsaraVoice[]
): CharacterVoiceAssignment[] {
  if (characters.length === 0 || voices.length === 0) return [];

  const usedVoiceIds = new Set<string>();
  return characters.map((char) => {
    const age: SpeakerAgeGroup = char.ageGroup || "adult";
    const pool =
      char.gender === "female"
        ? ensemble.femalePools[age] || ensemble.femalePools.adult
        : ensemble.malePools[age] || ensemble.malePools.adult;
    const matched = resolveVoiceFromPool(pool, voices, char.gender, usedVoiceIds);
    if (matched) {
      usedVoiceIds.add(matched.id);
    }
    const emotion = ensemble.emotionByAge?.[age];
    return {
      characterId: char.id,
      voiceId: matched?.id || char.defaultVoiceId,
      ...(emotion ? { emotion } : {}),
    };
  });
}

export function buildCustomPresetAssignments(
  customPreset: CustomCastPreset,
  characters: CharacterProfile[],
  voices: ApsaraVoice[]
): CharacterVoiceAssignment[] {
  if (characters.length === 0 || voices.length === 0) return [];
  const validVoiceIds = new Set(voices.map((v) => v.id));

  const assignments: CharacterVoiceAssignment[] = [];
  for (const char of characters) {
    const byId = customPreset.assignments.find(
      (a) => a.characterId === char.id
    );
    const byName =
      byId ||
      customPreset.assignments.find(
        (a) =>
          a.characterName.trim().toLowerCase() ===
          char.name.trim().toLowerCase()
      );
    if (byName && validVoiceIds.has(byName.voiceId)) {
      assignments.push({
        characterId: char.id,
        voiceId: byName.voiceId,
        ...(byName.emotion ? { emotion: byName.emotion } : {}),
      });
    }
  }
  return assignments;
}

export function createCustomCastPreset(
  name: string,
  characters: CharacterProfile[]
): CustomCastPreset {
  const cleanName = name.trim() || "ឈុតសំឡេងផ្ទាល់ខ្លួន";
  return {
    id: `custom_cast_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    name: cleanName,
    createdAt: new Date().toISOString(),
    assignments: characters.map((c) => ({
      characterId: c.id,
      characterName: c.name,
      voiceId: c.defaultVoiceId,
      emotion: c.defaultEmotion,
    })),
  };
}

export function loadCustomCastPresets(): CustomCastPreset[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(CUSTOM_CAST_PRESETS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is CustomCastPreset =>
        Boolean(item) &&
        typeof item.id === "string" &&
        typeof item.name === "string" &&
        Array.isArray(item.assignments)
    );
  } catch {
    return [];
  }
}

export function saveCustomCastPresets(presets: CustomCastPreset[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(
      CUSTOM_CAST_PRESETS_STORAGE_KEY,
      JSON.stringify(presets)
    );
  } catch {
    // Ignore storage quota errors
  }
}
