import assert from "node:assert/strict";
import test from "node:test";
import {
  applyVoiceTypingPunctuation,
  dedupeVoiceTypingTranscript,
  resolveVoiceTypingBcp47,
  resolveVoiceTypingEntriesNoOverlap,
  splitIntoNonOverlappingPhrases,
  VOICE_TYPING_LANGUAGES,
} from "./googleVoiceTyping.ts";

test("applyVoiceTypingPunctuation converts spoken punctuation without dropping words", () => {
  assert.equal(
    applyVoiceTypingPunctuation("Hello world comma how are you question mark"),
    "Hello world, how are you?"
  );
  assert.equal(
    applyVoiceTypingPunctuation("សួស្តី សញ្ញាក្បៀស តើអ្នកទៅណា សញ្ញាសួរ"),
    "សួស្តី, តើអ្នកទៅណា?"
  );
  assert.equal(applyVoiceTypingPunctuation("今天很开心 句号"), "今天很开心。");
});

test("resolveVoiceTypingBcp47 and VOICE_TYPING_LANGUAGES support Khmer, Chinese, English, and auto", () => {
  assert.equal(resolveVoiceTypingBcp47("km-KH"), "km-KH");
  assert.equal(resolveVoiceTypingBcp47("zh-CN"), "zh-CN");
  assert.ok(resolveVoiceTypingBcp47("auto").length >= 2);
  const codes = VOICE_TYPING_LANGUAGES.map((l) => l.code);
  assert.ok(codes.includes("auto"));
  assert.ok(codes.includes("km-KH"));
  assert.ok(codes.includes("zh-CN"));
  assert.ok(codes.includes("en-US"));
});

test("splitIntoNonOverlappingPhrases splits multi-sentence speech cleanly without breaking decimals", () => {
  assert.deepEqual(splitIntoNonOverlappingPhrases("是的。我来了！真的吗？"), [
    "是的。",
    "我来了！",
    "真的吗？",
  ]);
  assert.deepEqual(
    splitIntoNonOverlappingPhrases("Version 3.14 is ready. Please check it."),
    ["Version 3.14 is ready.", "Please check it."]
  );
});

test("dedupeVoiceTypingTranscript eliminates Web Speech reconnect overlap echoes", () => {
  assert.equal(dedupeVoiceTypingTranscript("是的。", "是的"), "");
  assert.equal(dedupeVoiceTypingTranscript("我喜欢这个", "我喜欢这个，太好了"), "太好了");
  assert.equal(dedupeVoiceTypingTranscript("是的", "我来了"), "我来了");
});

test("resolveVoiceTypingEntriesNoOverlap shifts colliding phrase timestamps strictly monotonically", () => {
  const resolved = resolveVoiceTypingEntriesNoOverlap(
    [
      { id: "a", startSec: 0, endSec: 2.0 },
      { id: "b", startSec: 1.2, endSec: 2.5 },
      { id: "c", startSec: 1.8, endSec: 2.0 },
    ],
    0.08,
    0.45
  );
  assert.equal(resolved.length, 3);
  for (let i = 1; i < resolved.length; i++) {
    assert.ok(
      resolved[i].startSec >= resolved[i - 1].endSec + 0.08,
      `Entry ${i} start (${resolved[i].startSec}) overlaps prev end (${resolved[i - 1].endSec})`
    );
    assert.ok(resolved[i].endSec - resolved[i].startSec >= 0.45);
  }
});
