import assert from "node:assert/strict";
import test from "node:test";
import type { DramaCue } from "../types/drama";
import {
  isSameCharacterCue,
  joinContinuousDialogueText,
  mergeConsecutiveSameSpeakerCues,
} from "./cueTiming";

function makeCue(overrides: Partial<DramaCue>): DramaCue {
  return {
    id: overrides.id || "cue_1",
    startSec: overrides.startSec ?? 0,
    endSec: overrides.endSec ?? 2,
    speakerId: overrides.speakerId ?? "spk_1",
    speakerName: overrides.speakerName ?? "ព្រះនាង",
    speakerGender: overrides.speakerGender ?? "female",
    speakerAgeGroup: overrides.speakerAgeGroup ?? "adult",
    chineseText: overrides.chineseText ?? "",
    khmerText: overrides.khmerText ?? "",
    voiceId: overrides.voiceId ?? "16994",
    emotion: overrides.emotion ?? "natural",
    breathLevel: overrides.breathLevel ?? "natural",
    preset: overrides.preset ?? "storyteller",
    fitToCue: overrides.fitToCue ?? true,
    ...overrides,
  };
}

test("joinContinuousDialogueText joins CJK punctuation cleanly and separates Khmer/Latin clauses", () => {
  assert.equal(joinContinuousDialogueText("你好。", "我是公主。"), "你好。我是公主。");
  assert.equal(joinContinuousDialogueText("你好", "我是公主"), "你好 我是公主");
  assert.equal(
    joinContinuousDialogueText("សួស្តីអ្នកទាំងអស់គ្នា។", "តើថ្ងៃនេះយ៉ាងម៉េចដែរ?"),
    "សួស្តីអ្នកទាំងអស់គ្នា។ តើថ្ងៃនេះយ៉ាងម៉េចដែរ?"
  );
});

test("isSameCharacterCue matches same character and rejects different genders", () => {
  assert.equal(
    isSameCharacterCue(
      { speakerId: "spk_1", speakerName: "ព្រះនាង", speakerGender: "female" },
      { speakerId: "spk_1", speakerName: "ព្រះនាង", speakerGender: "female" }
    ),
    true
  );
  assert.equal(
    isSameCharacterCue(
      { speakerId: "spk_1", speakerName: "ព្រះនាង", speakerGender: "female" },
      { speakerId: "spk_2", speakerName: "មេទ័ព", speakerGender: "male" }
    ),
    false
  );
});

test("mergeConsecutiveSameSpeakerCues merges same character across brief pauses & chunk boundaries while keeping turns separate", () => {
  const cues: DramaCue[] = [
    makeCue({
      id: "c1",
      startSec: 1.0,
      endSec: 8.5,
      speakerId: "spk_a",
      speakerName: "ព្រះនាង",
      speakerGender: "female",
      chineseText: "这件事我早就知道了。",
      khmerText: "រឿងនេះខ្ញុំដឹងយូរហើយ។",
      wordPairs: [{ src: "这件事", km: "រឿងនេះ" }],
      translations: { en: "I already knew this." },
      dubAudioBase64: "stale",
    }),
    makeCue({
      id: "c2",
      startSec: 9.2,
      endSec: 18.4,
      speakerId: "spk_a",
      speakerName: "ព្រះនាង",
      speakerGender: "female",
      chineseText: "只是不想说出来而已。",
      khmerText: "គ្រាន់តែមិនចង់និយាយចេញប៉ុណ្ណោះ។",
      wordPairs: [{ src: "只是", km: "គ្រាន់តែ" }],
      translations: { en: "I just didn't want to say it." },
    }),
    makeCue({
      id: "c3",
      startSec: 19.0,
      endSec: 25.0,
      speakerId: "spk_b",
      speakerName: "មេទ័ព",
      speakerGender: "male",
      chineseText: "属下明白。",
      khmerText: "ទូលបង្គំយល់ហើយ។",
    }),
    makeCue({
      id: "c4",
      startSec: 25.5,
      endSec: 32.0,
      speakerId: "spk_a",
      speakerName: "ព្រះនាង",
      speakerGender: "female",
      chineseText: "那我们走吧。",
      khmerText: "អញ្ចឹងពួកយើងទៅចុះ។",
    }),
  ];

  const res = mergeConsecutiveSameSpeakerCues(cues, { maxGapSec: 4.0 });
  assert.equal(res.mergedCount, 1);
  assert.equal(res.cues.length, 3);

  assert.equal(res.cues[0].startSec, 1.0);
  assert.equal(res.cues[0].endSec, 18.4);
  assert.equal(res.cues[0].chineseText, "这件事我早就知道了。只是不想说出来而已。");
  assert.equal(res.cues[0].khmerText, "រឿងនេះខ្ញុំដឹងយូរហើយ។ គ្រាន់តែមិនចង់និយាយចេញប៉ុណ្ណោះ។");
  assert.equal(res.cues[0].wordPairs?.length, 2);
  assert.equal(res.cues[0].translations?.en, "I already knew this. I just didn't want to say it.");
  assert.equal(res.cues[0].dubAudioBase64, undefined);

  assert.equal(res.cues[1].speakerId, "spk_b");
  assert.equal(res.cues[2].speakerId, "spk_a");
  assert.equal(res.cues[2].startSec, 25.5);
});

test("mergeConsecutiveSameSpeakerCues does not merge same speaker across long >4s silent scene breaks", () => {
  const cues: DramaCue[] = [
    makeCue({
      id: "s1",
      startSec: 1.0,
      endSec: 4.0,
      speakerId: "spk_a",
      speakerName: "ព្រះនាង",
      khmerText: "ឈុតទីមួយ។",
    }),
    makeCue({
      id: "s2",
      startSec: 12.5,
      endSec: 16.0,
      speakerId: "spk_a",
      speakerName: "ព្រះនាង",
      khmerText: "ឈុតទីពីរ។",
    }),
  ];
  const res = mergeConsecutiveSameSpeakerCues(cues, { maxGapSec: 4.0 });
  assert.equal(res.mergedCount, 0);
  assert.equal(res.cues.length, 2);
});
