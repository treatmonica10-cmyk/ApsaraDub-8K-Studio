import assert from "node:assert/strict";
import test from "node:test";
import { APSARA_BASE_VOICES } from "../data/apsaraCatalog.ts";
import { INITIAL_CHARACTERS } from "../data/sampleDrama.ts";
import {
  buildCustomPresetAssignments,
  buildEnsembleAssignments,
  CAST_ENSEMBLE_PRESETS,
  CHARACTER_VOICE_PRESETS,
  createCustomCastPreset,
  getActivePresetIdForCharacter,
  getPresetsForCharacter,
  resolveCharacterVoicePreset,
} from "./voiceCastingPresets.ts";

test("Every character voice preset resolves to an existing voice in APSARA_BASE_VOICES", () => {
  for (const preset of CHARACTER_VOICE_PRESETS) {
    const resolved = resolveCharacterVoicePreset(preset, APSARA_BASE_VOICES);
    assert.ok(resolved, `Preset ${preset.id} should resolve to a voice`);
    assert.equal(resolved.voice.gender, preset.gender);
    assert.equal(resolved.voice.language, preset.language);
    assert.equal(resolved.emotion, preset.defaultEmotion);
  }
});

test("Ensemble presets assign distinct voices across initial characters respecting gender and age", () => {
  const smartAuto = CAST_ENSEMBLE_PRESETS.find((p) => p.id === "smart_auto");
  assert.ok(smartAuto);

  const assignments = buildEnsembleAssignments(
    smartAuto,
    INITIAL_CHARACTERS,
    APSARA_BASE_VOICES
  );
  assert.equal(assignments.length, INITIAL_CHARACTERS.length);

  const voiceIds = assignments.map((a) => a.voiceId);
  assert.equal(new Set(voiceIds).size, INITIAL_CHARACTERS.length);

  for (let i = 0; i < INITIAL_CHARACTERS.length; i++) {
    const char = INITIAL_CHARACTERS[i];
    const assigned = APSARA_BASE_VOICES.find((v) => v.id === assignments[i].voiceId);
    assert.ok(assigned);
    assert.equal(assigned.gender, char.gender);
  }
});

test("Wuxia action preset assigns distinct action-oriented voices to all characters", () => {
  const wuxia = CAST_ENSEMBLE_PRESETS.find((p) => p.id === "wuxia_action");
  assert.ok(wuxia);

  const assignments = buildEnsembleAssignments(
    wuxia,
    INITIAL_CHARACTERS,
    APSARA_BASE_VOICES
  );
  assert.equal(assignments.length, INITIAL_CHARACTERS.length);
  // Princess (female adult) -> Soklin (16991), General (male adult) -> Arun (93), Chancellor (male senior) -> Bora (94)
  assert.equal(assignments[0].voiceId, "16991");
  assert.equal(assignments[1].voiceId, "93");
  assert.equal(assignments[2].voiceId, "94");
});

test("getPresetsForCharacter prioritizes matching gender and age group", () => {
  const femaleTeenPresets = getPresetsForCharacter(
    { gender: "female", ageGroup: "teen" },
    false
  );
  assert.ok(femaleTeenPresets.length > 0);
  assert.ok(femaleTeenPresets.every((p) => p.gender === "female"));
  assert.equal(femaleTeenPresets[0].ageGroup, "teen");
  assert.ok(
    femaleTeenPresets[0].id === "comedic_female" ||
      femaleTeenPresets[0].id === "youthful_girl"
  );

  const allPresets = getPresetsForCharacter(
    { gender: "female", ageGroup: "teen" },
    true
  );
  assert.equal(allPresets.length, CHARACTER_VOICE_PRESETS.length);
});

test("getActivePresetIdForCharacter detects matching preset for character voice", () => {
  const princessPresetId = getActivePresetIdForCharacter(
    INITIAL_CHARACTERS[0],
    APSARA_BASE_VOICES
  );
  assert.equal(princessPresetId, "palace_heroine");

  const generalPresetId = getActivePresetIdForCharacter(
    INITIAL_CHARACTERS[1],
    APSARA_BASE_VOICES
  );
  assert.equal(generalPresetId, "hero_lead_male");
});

test("Custom cast preset snapshots and restores character voice assignments", () => {
  const custom = createCustomCastPreset("My Palace Cast", INITIAL_CHARACTERS);
  assert.equal(custom.name, "My Palace Cast");
  assert.equal(custom.assignments.length, INITIAL_CHARACTERS.length);

  const modifiedChars = INITIAL_CHARACTERS.map((c) => ({
    ...c,
    defaultVoiceId: "40",
  }));
  const restored = buildCustomPresetAssignments(
    custom,
    modifiedChars,
    APSARA_BASE_VOICES
  );
  assert.equal(restored.length, INITIAL_CHARACTERS.length);
  assert.equal(restored[0].voiceId, INITIAL_CHARACTERS[0].defaultVoiceId);
  assert.equal(restored[1].voiceId, INITIAL_CHARACTERS[1].defaultVoiceId);
  assert.equal(restored[2].voiceId, INITIAL_CHARACTERS[2].defaultVoiceId);
});

test("Comedic, stern, laughing, and natural speaking styles are configured and resolve cleanly", () => {
  const expectedIds = new Set([
    "comedic_female",
    "comedic_male",
    "commander_male",
    "noble_hostess",
    "natural_female",
    "natural_male",
  ]);
  for (const id of expectedIds) {
    const found = CHARACTER_VOICE_PRESETS.find((p) => p.id === id);
    assert.ok(found, `Expected preset ${id}`);
    const resolved = resolveCharacterVoicePreset(found, APSARA_BASE_VOICES);
    assert.ok(resolved);
    assert.equal(resolved.preset, found.defaultPreset);
  }

  const comedyEnsemble = CAST_ENSEMBLE_PRESETS.find(
    (p) => p.id === "comedy_laughing"
  );
  assert.ok(comedyEnsemble);
  const assignments = buildEnsembleAssignments(
    comedyEnsemble,
    INITIAL_CHARACTERS,
    APSARA_BASE_VOICES
  );
  assert.equal(assignments.length, INITIAL_CHARACTERS.length);
  assert.equal(assignments[0].emotion, "comedic_funny");
});

