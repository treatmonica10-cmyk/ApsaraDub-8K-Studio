import test from "node:test";
import assert from "node:assert/strict";
import {
  detectDetailedLanguage,
  normalizeKhmerOrthography,
  segmentSourceWords,
  segmentTextTokensPreserveAll,
} from "./khmerOrthography.ts";

test("normalizeKhmerOrthography fixes misordered Coeng, register shifters, decomposed vowels, and cluster ZWSP", () => {
  // Visual-order typing: ប៉ុនែ្ត -> ប៉ុន្តែ, ហេតុអី្វ -> ហេតុអ្វី, ដូចេ្នះ -> ដូច្នេះ
  assert.equal(normalizeKhmerOrthography("ប៉ុនែ្ត"), "ប៉ុន្តែ");
  assert.equal(normalizeKhmerOrthography("ហេតុអី្វ"), "ហេតុអ្វី");
  assert.equal(normalizeKhmerOrthography("ដូចេ្នះ"), "ដូច្នេះ");

  // Decomposed vowels: េ + ា -> ោ, េ + ី -> ើ
  assert.equal(normalizeKhmerOrthography("ទ\u17C1\u17B6"), "ទោ");
  assert.equal(normalizeKhmerOrthography("ល\u17C1\u17B8ក"), "លើក");

  // Register shifter typed after vowel: មែ៉ -> ម៉ែ
  assert.equal(normalizeKhmerOrthography("ម\u17C2\u17C9"), "ម៉ែ");

  // Cluster-breaking zero-width space removed before vowels/coengs
  assert.equal(normalizeKhmerOrthography("ស\u200Bួស\u200B្តី"), "សួស្តី");
});

test("normalizeKhmerOrthography fixes common Khmer spelling errors and strips Thai leakage", () => {
  assert.equal(
    normalizeKhmerOrthography("សំលេងរបស់មិត្តភក្រ្តគឺសំខាន់សំរាប់ឥលូវនេះ។ สวัสดี"),
    "សំឡេងរបស់មិត្តភក្តិគឺសំខាន់សម្រាប់ឥឡូវនេះ។"
  );
  assert.equal(
    normalizeKhmerOrthography("អគុណច្រើន អនុញ្ញាតិអោយខ្ញុំជំរាបលាសិន។"),
    "អរគុណច្រើន អនុញ្ញាតឱ្យខ្ញុំជម្រាបលាសិន។"
  );
  assert.equal(
    normalizeKhmerOrthography("កំលាំងនិងតំលៃនៃជោគជយ័គឺខ្ញុំក៍ដឹងដែរ។"),
    "កម្លាំងនិងតម្លៃនៃជោគជ័យគឺខ្ញុំក៏ដឹងដែរ។"
  );
  assert.equal(
    normalizeKhmerOrthography("ប្រលងដោយប្រយ័ត្ន័ និងរយះពេលលំអិតសំរេចផលស្វ័យប្រវត្ត។"),
    "ប្រឡងដោយប្រយ័ត្ន និងរយៈពេលលម្អិតសម្រេចផលស្វ័យប្រវត្តិ។"
  );
});

test("segmentTextTokensPreserveAll and segmentSourceWords preserve words across languages without chopping", () => {
  const zhTokens = segmentTextTokensPreserveAll("你今天为什么不说话？");
  assert.equal(zhTokens.join(""), "你今天为什么不说话？");
  assert.ok(zhTokens.includes("今天") || zhTokens.includes("为什么"));

  const zhWords = segmentSourceWords("你今天为什么不说话？");
  assert.ok(zhWords.length >= 4 && zhWords.length <= 7);
  assert.ok(!zhWords.includes("？"));

  const enTokens = segmentTextTokensPreserveAll("Hello world, keep speaking!");
  assert.equal(enTokens.join(""), "Hello world, keep speaking!");
  assert.deepEqual(segmentSourceWords("Hello world, keep speaking!"), [
    "Hello",
    "world",
    "keep",
    "speaking",
  ]);

  // Mixed-script sentence preserves every English, Chinese, and Khmer word cleanly
  const mixed = "Today 我们ទៅសាលា";
  assert.equal(segmentTextTokensPreserveAll(mixed).join(""), mixed);
  const mixedWords = segmentSourceWords(mixed);
  assert.ok(mixedWords.includes("Today"));
  assert.ok(mixedWords.includes("我们"));
  assert.ok(mixedWords.some((w) => w.includes("ទៅ") || w.includes("សាលា")));

  // Long 26-word sentence retains every single word (no 18-word truncation)
  const long26 =
    "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four twenty-five twenty-six";
  assert.ok(segmentSourceWords(long26).length >= 26);
});

test("detectDetailedLanguage clearly identifies Khmer, Chinese, Japanese, Korean, Thai, Vietnamese, and English", () => {
  assert.equal(detectDetailedLanguage("សួស្តី តើអ្នកសុខសប្បាយជាទេ?").code, "km");
  assert.equal(detectDetailedLanguage("你今天为什么不说话？").code, "zh");
  assert.equal(detectDetailedLanguage("こんにちは、元気ですか。").code, "ja");
  assert.equal(detectDetailedLanguage("안녕하세요 오늘 날씨가 좋네요").code, "ko");
  assert.equal(detectDetailedLanguage("สวัสดีครับ วันนี้เป็นอย่างไรบ้าง").code, "th");
  assert.equal(detectDetailedLanguage("Xin chào bạn hôm nay thế nào?").code, "vi");
  assert.equal(detectDetailedLanguage("Please keep every single word intact.").code, "en");
  assert.ok(detectDetailedLanguage("Please keep every single word intact.").confidence >= 0.8);
});

