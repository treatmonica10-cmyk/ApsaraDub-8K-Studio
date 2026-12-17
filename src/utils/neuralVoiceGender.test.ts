import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_NEURAL_STEADY_STYLE,
  NEURAL_VOICE_GENDER_MODES,
  normalizeNeuralSteadyStyle,
  normalizeNeuralVoiceGenderMode,
  resolveEffectiveNeuralGender,
  resolveServerNeuralVoiceOverride,
  resolveVoiceForDubSynthesis,
  type NeuralVoiceMinimal,
} from "./neuralVoiceGender.ts";
import { resolveEdgeAndGttsLanguage } from "./ttsLanguageRouting.ts";

const SAMPLE_VOICES: NeuralVoiceMinimal[] = [
  { id: "v1", name: "Sota", gender: "female", pitchHz: 188, ageGroup: "adult" },
  { id: "v2", name: "Maly", gender: "female", pitchHz: 186, ageGroup: "teen" },
  { id: "v3", name: "Sophon", gender: "male", pitchHz: 127, ageGroup: "senior" },
  { id: "v4", name: "Arun", gender: "male", pitchHz: 118, ageGroup: "adult" },
];

describe("neuralVoiceGender", () => {
  it("exposes Khmer modes for male_only, female_only, and mixed", () => {
    const keys = NEURAL_VOICE_GENDER_MODES.map((m) => m.key);
    assert.deepEqual(keys, ["male_only", "female_only", "mixed"]);
    assert.equal(NEURAL_VOICE_GENDER_MODES[0].label, "ប្រុសសុទ្ធ");
    assert.equal(NEURAL_VOICE_GENDER_MODES[1].label, "ស្រីសុទ្ធ");
    assert.equal(NEURAL_VOICE_GENDER_MODES[2].label, "ស្រីប្រុសរួមគ្នា");
    assert.equal(DEFAULT_NEURAL_STEADY_STYLE, true);
  });

  it("normalizes unknown values cleanly", () => {
    assert.equal(normalizeNeuralVoiceGenderMode(undefined), "mixed");
    assert.equal(normalizeNeuralVoiceGenderMode("other"), "mixed");
    assert.equal(normalizeNeuralVoiceGenderMode("male_only"), "male_only");
    assert.equal(normalizeNeuralVoiceGenderMode("female_only"), "female_only");
    assert.equal(normalizeNeuralSteadyStyle(undefined), true);
    assert.equal(normalizeNeuralSteadyStyle(false), false);
    assert.equal(normalizeNeuralSteadyStyle("false"), false);
  });

  it("locks steady speaking style and single consistent male voice across whole story in male_only mode", () => {
    const fromSota = resolveVoiceForDubSynthesis({
      engine: "edge",
      neuralGenderMode: "male_only",
      neuralSteadyStyle: true,
      voice: SAMPLE_VOICES[0], // Sota (female)
      voices: SAMPLE_VOICES,
      emotion: "sad_tearful",
      breathLevel: "expressive",
      preset: "storyteller",
    });
    const fromSophon = resolveVoiceForDubSynthesis({
      engine: "edge",
      neuralGenderMode: "male_only",
      neuralSteadyStyle: true,
      voice: SAMPLE_VOICES[2], // Sophon (senior male)
      voices: SAMPLE_VOICES,
      emotion: "angry_intense",
      breathLevel: "natural",
      preset: "comedic",
    });

    assert.equal(fromSota.gender, "male");
    assert.equal(fromSophon.gender, "male");
    // Same canonical voice, emotion, preset, breath, and pitch across every cue!
    assert.equal(fromSota.voiceName, "Arun");
    assert.equal(fromSophon.voiceName, "Arun");
    assert.equal(fromSota.emotion, "natural");
    assert.equal(fromSophon.emotion, "natural");
    assert.equal(fromSota.preset, "natural_casual");
    assert.equal(fromSophon.preset, "natural_casual");
    assert.equal(fromSota.breathLevel, "subtle");
    assert.equal(fromSota.ageGroup, undefined);
    assert.equal(fromSophon.ageGroup, undefined);
    assert.equal(fromSota.steadyStyle, true);

    const route = resolveEdgeAndGttsLanguage("សួស្តីអ្នកទាំងអស់គ្នា", "km", fromSota.gender);
    assert.equal(route.edgeVoiceId, "km-KH-PisethNeural");
  });

  it("locks steady speaking style and single consistent female voice across whole story in female_only mode", () => {
    const resolved = resolveVoiceForDubSynthesis({
      engine: "edge",
      neuralGenderMode: "female_only",
      neuralSteadyStyle: true,
      voice: SAMPLE_VOICES[2], // senior male Sophon
      voices: SAMPLE_VOICES,
      emotion: "whisper_secret",
      preset: "short_reel",
    });
    assert.equal(resolved.gender, "female");
    assert.equal(resolved.voiceName, "Maly");
    assert.equal(resolved.emotion, "natural");
    assert.equal(resolved.preset, "natural_casual");
    assert.equal(resolved.ageGroup, undefined);
    assert.equal(resolved.steadyStyle, true);

    const route = resolveEdgeAndGttsLanguage("សួស្តីអ្នកទាំងអស់គ្នា", "km", resolved.gender);
    assert.equal(route.edgeVoiceId, "km-KH-SreymomNeural");
  });

  it("preserves individual speaker gender in mixed mode while still keeping steady style when locked", () => {
    const femaleRes = resolveVoiceForDubSynthesis({
      engine: "edge",
      neuralGenderMode: "mixed",
      neuralSteadyStyle: true,
      voice: SAMPLE_VOICES[0],
      voices: SAMPLE_VOICES,
      emotion: "happy_laugh",
    });
    const maleRes = resolveVoiceForDubSynthesis({
      engine: "edge",
      neuralGenderMode: "mixed",
      neuralSteadyStyle: true,
      voice: SAMPLE_VOICES[2],
      voices: SAMPLE_VOICES,
      emotion: "angry_intense",
    });
    assert.equal(femaleRes.gender, "female");
    assert.equal(femaleRes.voiceName, "Maly");
    assert.equal(femaleRes.emotion, "natural");
    assert.equal(maleRes.gender, "male");
    assert.equal(maleRes.voiceName, "Arun");
    assert.equal(maleRes.emotion, "natural");
    assert.equal(resolveEffectiveNeuralGender("mixed", "male"), "male");
    assert.equal(resolveEffectiveNeuralGender("mixed", "female"), "female");
  });

  it("allows dynamic counterpart voices when neuralSteadyStyle is turned off", () => {
    const resolved = resolveVoiceForDubSynthesis({
      engine: "edge",
      neuralGenderMode: "male_only",
      neuralSteadyStyle: false,
      voice: SAMPLE_VOICES[0], // Sota -> Sophon
      voices: SAMPLE_VOICES,
      emotion: "sad_tearful",
      preset: "storyteller",
    });
    assert.equal(resolved.steadyStyle, false);
    assert.equal(resolved.voiceName, "Sophon");
    assert.equal(resolved.emotion, "sad_tearful");
    assert.equal(resolved.preset, "storyteller");
  });

  it("enforces steady server overrides for edge only", () => {
    const autoRes = resolveVoiceForDubSynthesis({
      engine: "auto",
      neuralGenderMode: "male_only",
      neuralSteadyStyle: true,
      voice: SAMPLE_VOICES[0],
      voices: SAMPLE_VOICES,
      emotion: "sad_tearful",
    });
    assert.equal(autoRes.gender, "female");
    assert.equal(autoRes.voiceName, "Sota");
    assert.equal(autoRes.emotion, "sad_tearful");
    assert.equal(autoRes.steadyStyle, false);

    const srvOverride = resolveServerNeuralVoiceOverride({
      engine: "edge",
      neuralGenderMode: "male_only",
      neuralSteadyStyle: true,
      voiceName: "Sota",
      gender: "female",
      targetPitchHz: 188,
      emotion: "crying_sobbing",
      ageGroup: "senior",
      preset: "storyteller",
    });
    assert.equal(srvOverride.steadyStyle, true);
    assert.equal(srvOverride.gender, "male");
    assert.equal(srvOverride.voiceName, "Arun");
    assert.equal(srvOverride.emotion, "natural");
    assert.equal(srvOverride.preset, "natural_casual");
    assert.equal(srvOverride.ageGroup, undefined);
    assert.equal(srvOverride.targetPitchHz, undefined);
    assert.equal(srvOverride.forcedGender, "male");
  });
});
