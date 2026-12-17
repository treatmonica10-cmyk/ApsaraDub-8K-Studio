export type NeuralVoiceGenderMode = "mixed" | "male_only" | "female_only";

export const DEFAULT_NEURAL_STEADY_STYLE = true;

export interface NeuralVoiceGenderModeMeta {
  key: NeuralVoiceGenderMode;
  label: string;
  shortLabel: string;
  edgeVoiceLabel: string;
  description: string;
}

export const DEFAULT_NEURAL_VOICE_GENDER_MODE: NeuralVoiceGenderMode = "mixed";

export const NEURAL_VOICE_GENDER_MODES: NeuralVoiceGenderModeMeta[] = [
  {
    key: "male_only",
    label: "ប្រុសសុទ្ធ",
    shortLabel: "ប្រុសសុទ្ធ",
    edgeVoiceLabel: "km-KH-PisethNeural",
    description: "ប្រើសំឡេងប្រុស Neural ខ្មែរ (Piseth) តែមួយចប់រឿង",
  },
  {
    key: "female_only",
    label: "ស្រីសុទ្ធ",
    shortLabel: "ស្រីសុទ្ធ",
    edgeVoiceLabel: "km-KH-SreymomNeural",
    description: "ប្រើសំឡេងស្រី Neural ខ្មែរ (Sreymom) តែមួយចប់រឿង",
  },
  {
    key: "mixed",
    label: "ស្រីប្រុសរួមគ្នា",
    shortLabel: "ស្រីប្រុសរួមគ្នា",
    edgeVoiceLabel: "Piseth + Sreymom",
    description: "បំបែកសំឡេងស្រី និងប្រុសរួមគ្នាតាមតួអង្គនីមួយៗ",
  },
];

const FEMALE_TO_MALE_VOICE_NAME: Record<string, string> = {
  sota: "Sophon",
  maly: "Arun",
  mey: "Seth",
  nita: "Setha",
  neary: "Oudom",
  phanin: "Rithy",
  soklin: "Bora",
  bosba: "Borey",
  theary: "Chanda",
  emma: "James",
  olivia: "Ethan",
};

const MALE_TO_FEMALE_VOICE_NAME: Record<string, string> = {
  sophon: "Sota",
  arun: "Maly",
  seth: "Mey",
  setha: "Nita",
  oudom: "Neary",
  rithy: "Phanin",
  bora: "Soklin",
  borey: "Bosba",
  chanda: "Theary",
  dara: "Sota",
  james: "Emma",
  ethan: "Olivia",
};

export function normalizeNeuralVoiceGenderMode(
  raw: unknown
): NeuralVoiceGenderMode {
  if (raw === "male_only" || raw === "female_only" || raw === "mixed") {
    return raw;
  }
  return DEFAULT_NEURAL_VOICE_GENDER_MODE;
}

export function normalizeNeuralSteadyStyle(raw: unknown): boolean {
  if (typeof raw === "boolean") return raw;
  if (raw === "false" || raw === "0") return false;
  if (raw === "true" || raw === "1") return true;
  return DEFAULT_NEURAL_STEADY_STYLE;
}

export function getNeuralVoiceGenderMeta(
  mode: NeuralVoiceGenderMode
): NeuralVoiceGenderModeMeta {
  return (
    NEURAL_VOICE_GENDER_MODES.find((m) => m.key === mode) ||
    NEURAL_VOICE_GENDER_MODES[2]
  );
}

export function resolveEffectiveNeuralGender(
  mode: NeuralVoiceGenderMode,
  originalGender?: string | null
): "male" | "female" {
  if (mode === "male_only") return "male";
  if (mode === "female_only") return "female";
  return originalGender === "male" ? "male" : "female";
}

export function pickCounterpartVoiceNameForGender(
  currentVoiceName: string | undefined,
  targetGender: "male" | "female"
): string {
  const clean = String(currentVoiceName || "").trim();
  const key = clean.toLowerCase();
  if (targetGender === "male") {
    return FEMALE_TO_MALE_VOICE_NAME[key] || "Arun";
  }
  return MALE_TO_FEMALE_VOICE_NAME[key] || "Maly";
}

export interface NeuralVoiceMinimal {
  id: string;
  name: string;
  gender: "female" | "male";
  sampleUrl?: string;
  refText?: string;
  conversationalPersona?: string;
  ageGroup?: string;
  ageYears?: number;
  pitchHz?: number;
}

/**
 * Resolves the effective client voice & style parameters when synthesizing a cue or
 * narration line under the selected DubEngine, NeuralVoiceGenderMode, and steady-style lock.
 */
export function resolveVoiceForDubSynthesis<T extends NeuralVoiceMinimal>(params: {
  engine: string;
  neuralGenderMode?: NeuralVoiceGenderMode | unknown;
  neuralSteadyStyle?: boolean;
  voice: T;
  voices: T[];
  emotion?: string;
  breathLevel?: string;
  preset?: string;
}): {
  voice: T;
  gender: "female" | "male";
  voiceName: string;
  targetPitchHz: number | undefined;
  forcedGender?: "female" | "male";
  steadyStyle: boolean;
  emotion: string;
  breathLevel: string;
  preset: string;
  ageGroup: string | undefined;
  ageYears: number | undefined;
} {
  const mode = normalizeNeuralVoiceGenderMode(params.neuralGenderMode);
  const steadyStyle =
    params.engine === "edge"
      ? normalizeNeuralSteadyStyle(params.neuralSteadyStyle)
      : false;
  const baseEmotion = params.emotion || "natural";
  const baseBreath = params.breathLevel || "natural";
  const basePreset = params.preset || "storyteller";

  if (params.engine !== "edge") {
    return {
      voice: params.voice,
      gender: params.voice.gender === "male" ? "male" : "female",
      voiceName: params.voice.name,
      targetPitchHz: params.voice.pitchHz,
      steadyStyle: false,
      emotion: baseEmotion,
      breathLevel: baseBreath,
      preset: basePreset,
      ageGroup: params.voice.ageGroup,
      ageYears: params.voice.ageYears,
    };
  }

  // When steadyStyle is enabled on Neural Khmer, lock speaking style + canonicalize
  // voice identity per gender so the exact same voice & tone speak through the whole story.
  if (steadyStyle) {
    const targetGender: "female" | "male" =
      mode === "male_only"
        ? "male"
        : mode === "female_only"
        ? "female"
        : params.voice.gender === "male"
        ? "male"
        : "female";
    const canonicalName = targetGender === "male" ? "Arun" : "Maly";
    const canonicalVoice =
      params.voices.find(
        (v) =>
          v.gender === targetGender &&
          v.name.toLowerCase() === canonicalName.toLowerCase()
      ) ||
      params.voices.find((v) => v.gender === targetGender) ||
      params.voice;

    return {
      voice: canonicalVoice,
      gender: targetGender,
      voiceName: canonicalName,
      targetPitchHz: undefined,
      forcedGender: mode === "mixed" ? undefined : targetGender,
      steadyStyle: true,
      emotion: "natural",
      breathLevel: "subtle",
      preset: "natural_casual",
      ageGroup: undefined,
      ageYears: undefined,
    };
  }

  if (mode === "mixed") {
    return {
      voice: params.voice,
      gender: params.voice.gender === "male" ? "male" : "female",
      voiceName: params.voice.name,
      targetPitchHz: params.voice.pitchHz,
      steadyStyle: false,
      emotion: baseEmotion,
      breathLevel: baseBreath,
      preset: basePreset,
      ageGroup: params.voice.ageGroup,
      ageYears: params.voice.ageYears,
    };
  }

  const targetGender: "female" | "male" =
    mode === "male_only" ? "male" : "female";
  if (params.voice.gender === targetGender) {
    return {
      voice: params.voice,
      gender: targetGender,
      voiceName: params.voice.name,
      targetPitchHz: params.voice.pitchHz,
      forcedGender: targetGender,
      steadyStyle: false,
      emotion: baseEmotion,
      breathLevel: baseBreath,
      preset: basePreset,
      ageGroup: params.voice.ageGroup,
      ageYears: params.voice.ageYears,
    };
  }

  const preferredName = pickCounterpartVoiceNameForGender(
    params.voice.name,
    targetGender
  );
  const mappedVoice =
    params.voices.find(
      (v) =>
        v.gender === targetGender &&
        v.name.toLowerCase() === preferredName.toLowerCase()
    ) ||
    params.voices.find((v) => v.gender === targetGender) ||
    params.voice;

  const isMatchedGender = mappedVoice.gender === targetGender;
  return {
    voice: mappedVoice,
    gender: targetGender,
    voiceName: isMatchedGender ? mappedVoice.name : preferredName,
    targetPitchHz: isMatchedGender ? mappedVoice.pitchHz : undefined,
    forcedGender: targetGender,
    steadyStyle: false,
    emotion: baseEmotion,
    breathLevel: baseBreath,
    preset: basePreset,
    ageGroup: isMatchedGender ? mappedVoice.ageGroup : undefined,
    ageYears: isMatchedGender ? mappedVoice.ageYears : undefined,
  };
}

/**
 * Server-side safeguard ensuring Edge Neural synthesis & acoustic matching
 * strictly respect `neuralGenderMode` ("male_only", "female_only", "mixed")
 * and `neuralSteadyStyle` (consistent voice + unchanging speaking style).
 */
export function resolveServerNeuralVoiceOverride(params: {
  engine: string;
  neuralGenderMode?: NeuralVoiceGenderMode | unknown;
  neuralSteadyStyle?: boolean | unknown;
  voiceName: string;
  gender: string;
  targetPitchHz?: number;
  emotion?: string;
  breathLevel?: string;
  preset?: string;
  ageGroup?: string;
  ageYears?: number;
}): {
  mode: NeuralVoiceGenderMode;
  steadyStyle: boolean;
  gender: "female" | "male";
  voiceName: string;
  targetPitchHz: number | undefined;
  emotion: string;
  breathLevel: string;
  preset: string;
  ageGroup: string | undefined;
  ageYears: number | undefined;
  forcedGender?: "female" | "male";
} {
  const mode = normalizeNeuralVoiceGenderMode(params.neuralGenderMode);
  const steadyStyle =
    params.engine === "edge"
      ? normalizeNeuralSteadyStyle(params.neuralSteadyStyle)
      : false;
  const baseGender: "female" | "male" =
    params.gender === "male" ? "male" : "female";
  const baseEmotion = params.emotion || "natural";
  const baseBreath = params.breathLevel || "natural";
  const basePreset = params.preset || "storyteller";

  if (params.engine !== "edge") {
    return {
      mode,
      steadyStyle: false,
      gender: baseGender,
      voiceName: params.voiceName,
      targetPitchHz: params.targetPitchHz,
      emotion: baseEmotion,
      breathLevel: baseBreath,
      preset: basePreset,
      ageGroup: params.ageGroup,
      ageYears: params.ageYears,
    };
  }

  if (steadyStyle) {
    const effectiveGender: "female" | "male" =
      mode === "male_only"
        ? "male"
        : mode === "female_only"
        ? "female"
        : baseGender;
    return {
      mode,
      steadyStyle: true,
      gender: effectiveGender,
      voiceName: effectiveGender === "male" ? "Arun" : "Maly",
      targetPitchHz: undefined,
      emotion: "natural",
      breathLevel: "subtle",
      preset: "natural_casual",
      ageGroup: undefined,
      ageYears: undefined,
      forcedGender: mode === "mixed" ? undefined : effectiveGender,
    };
  }

  if (mode === "mixed") {
    return {
      mode,
      steadyStyle: false,
      gender: baseGender,
      voiceName: params.voiceName,
      targetPitchHz: params.targetPitchHz,
      emotion: baseEmotion,
      breathLevel: baseBreath,
      preset: basePreset,
      ageGroup: params.ageGroup,
      ageYears: params.ageYears,
    };
  }

  const forcedGender: "female" | "male" =
    mode === "male_only" ? "male" : "female";

  if (baseGender === forcedGender) {
    return {
      mode,
      steadyStyle: false,
      gender: forcedGender,
      voiceName: params.voiceName,
      targetPitchHz: params.targetPitchHz,
      emotion: baseEmotion,
      breathLevel: baseBreath,
      preset: basePreset,
      ageGroup: params.ageGroup,
      ageYears: params.ageYears,
      forcedGender,
    };
  }

  const mappedVoiceName = pickCounterpartVoiceNameForGender(
    params.voiceName,
    forcedGender
  );

  return {
    mode,
    steadyStyle: false,
    gender: forcedGender,
    voiceName: mappedVoiceName,
    targetPitchHz: undefined,
    emotion: baseEmotion,
    breathLevel: baseBreath,
    preset: basePreset,
    ageGroup: params.ageGroup,
    ageYears: params.ageYears,
    forcedGender,
  };
}
