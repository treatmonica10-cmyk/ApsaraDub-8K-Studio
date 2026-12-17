const THAI_SCRIPT_RE = /[\u0E00-\u0E7F]+/g;
const LAO_SCRIPT_RE = /[\u0E80-\u0EFF]+/g;
const REPLACEMENT_CHAR_RE = /\uFFFD+/g;

/**
 * Normalizes Khmer Unicode canonical ordering, fixes decomposed vowels, removes
 * cluster-breaking zero-width characters, and corrects unambiguous Khmer spelling
 * errors (អក្ខរាវិរុទ្ធ) according to standard Chuon Nath / RAC orthography.
 */
export function normalizeKhmerOrthography(text: string): string {
  let out = String(text || "");
  if (!out) return "";

  // 1. Strip stray Thai/Lao script and replacement characters that sometimes leak from ASR/translators
  out = out
    .replace(THAI_SCRIPT_RE, "")
    .replace(LAO_SCRIPT_RE, "")
    .replace(REPLACEMENT_CHAR_RE, "");

  // 2. Remove zero-width joiners/spaces/BOM that break Khmer clusters (causing dotted circles)
  out = out
    .replace(/\uFEFF/g, "")
    .replace(/[\u200B\u200C]+(?=[\u17B6-\u17D3\u17DD])/g, "")
    .replace(/([\u17D2\u17C9\u17CA])[\u200B\u200C]+/g, "$1")
    .replace(/[\u200B\u200C]{2,}/g, "\u200B")
    // Strip invisible inherent vowels if leaked
    .replace(/[\u17B4\u17B5]/g, "");

  // 3. Reorder misordered Khmer clusters within each syllable:
  // Coeng (\u17D2 + consonant/indep-vowel) MUST precede register shifters (\u17C9,\u17CA),
  // dependent vowels (\u17B6-\u17C5), and signs (\u17C6-\u17D1,\u17D3,\u17DD).
  // Restricting the intervening span to non-consonant marks guarantees we never cross syllable boundaries.
  for (let pass = 0; pass < 3; pass++) {
    const next = out
      // Decomposed Khmer vowels -> precomposed standard codepoints
      .replace(/\u17C1\u17B6/g, "\u17C4") // េ + ា -> ោ
      .replace(/\u17C1\u17B8/g, "\u17BE") // េ + ី -> ើ
      // Move Coeng+Consonant before any dependent vowels, register shifters, or signs
      .replace(
        /([\u17B6-\u17D1\u17D3\u17DD]+)(\u17D2[\u1780-\u17B3])/g,
        "$2$1"
      )
      // Move Register Shifter (៉ / ៊) before dependent vowels or post-vowel signs
      .replace(/([\u17B6-\u17C8\u17CB-\u17D1\u17D3\u17DD]+)([\u17C9\u17CA])/g, "$2$1")
      // Move Dependent Vowels before signs (\u17C6-\u17D1,\u17D3,\u17DD)
      // Note: Robat (\u17CC) can precede a vowel in rare Pali/Sanskrit forms like ៌ា, wait - actually Robat usually sits on consonant with no vowel or after vowel; ិ/ី/ឹ/ឺ/ុ/ូ/ួ/ើ/ឿ/ៀ/េ/ែ/ៃ/ោ/ៅ precede ំ/ះ/ៈ/់/៍/៎/៏/័
      .replace(/([\u17C6-\u17C8\u17CB\u17CD-\u17D1\u17D3\u17DD]+)([\u17B6-\u17C5])/g, "$2$1")
      // Collapse duplicate consecutive identical Coengs, vowels, or signs
      .replace(/(\u17D2[\u1780-\u17B3])\1+/g, "$1")
      .replace(/([\u17B6-\u17C5\u17C6-\u17D1\u17D3\u17DD\u17C9\u17CA])\1+/g, "$1");
    if (next === out) break;
    out = next;
  }

  // Strip dangling Coeng (\u17D2) not followed by a Khmer consonant/independent vowel
  out = out.replace(/\u17D2(?![\u1780-\u17B3])/g, "");

  // 4. Unambiguous Khmer Orthography (អក្ខរាវិរុទ្ធ) corrections (Chuon Nath / RAC standard)
  const SPELLING_RULES: Array<[RegExp, string]> = [
    // Common សំ-/កំ-/តំ-/លំ-/បំ-/ជំ- vs សម-/កម-/តម-/លម-/បម-/ជម- errors
    [/សំលេង/g, "សំឡេង"],
    [/សំរាប់/g, "សម្រាប់"],
    [/សំរេច/g, "សម្រេច"],
    [/សំលាប់/g, "សម្លាប់"],
    [/សំរាក/g, "សម្រាក"],
    [/សំរួល/g, "សម្រួល"],
    [/សំរក់/g, "សម្រក់"],
    [/សំអាត/g, "សម្អាត"],
    [/សំគាល់/g, "សម្គាល់"],
    [/សំដែង/g, "សម្ដែង"],
    [/សំភារៈ/g, "សម្ភារៈ"],
    [/សម្ភារះ/g, "សម្ភារៈ"],
    [/កំលាំង/g, "កម្លាំង"],
    [/កំរិត/g, "កម្រិត"],
    [/កំរាល/g, "កម្រាល"],
    [/កំរើក/g, "កម្រើក"],
    [/តំរូវ/g, "តម្រូវ"],
    [/តំលៃ/g, "តម្លៃ"],
    [/ប្រលង/g, "ប្រឡង"],
    [/លំអិត/g, "លម្អិត"],
    [/បំរើ/g, "បម្រើ"],
    [/ជំរាប/g, "ជម្រាប"],
    [/ជំរើស/g, "ជម្រើស"],
    // Common diacritic, subscript & ending errors
    [/អនុញ្ញាត្តិ|អនុញ្ញាតិ/g, "អនុញ្ញាត"],
    [/ឥលូវ/g, "ឥឡូវ"],
    [/អគុណ/g, "អរគុណ"],
    [/មិត្តភក្រ្ត|មិត្តភ័ក្ត្រ|មិត្តភក្ដិ|មិត្តភ័ក្តិ/g, "មិត្តភក្តិ"],
    [/ប្រយ័ត្ន័|ប្រយ័ត្ម/g, "ប្រយ័ត្ន"],
    [/ព្រះមហាក្សត្រីយ៍/g, "ព្រះមហាក្សត្រី"],
    [/ស្វ័យប្រវត្ត(?![\u17B6-\u17D3])/g, "ស្វ័យប្រវត្តិ"],
    [/(^|[^\u1780-\u17D3])ប្រវត្ត(?![\u17B6-\u17D3])/g, "$1ប្រវត្តិ"],
    [/សុវត្តិភាព/g, "សុវត្ថិភាព"],
    [/អារម្មណ៏/g, "អារម្មណ៍"],
    [/ប្រពៃណីយ៍/g, "ប្រពៃណី"],
    [/បច្ចុប្បន្ន័/g, "បច្ចុប្បន្ន"],
    [/អនាគត់/g, "អនាគត"],
    [/អតីត់/g, "អតីត"],
    [/ធម្មត្តា/g, "ធម្មតា"],
    [/រយះ/g, "រយៈ"],
    [/លក្ខណះ/g, "លក្ខណៈ"],
    [/សច្ចះ/g, "សច្ចៈ"],
    [/ឋានះ/g, "ឋានៈ"],
    [/កាលះទេសះ/g, "កាលៈទេសៈ"],
    // Misplaced Samyok Sannya (័) on -័យ endings
    [/ជោគជយ័/g, "ជោគជ័យ"],
    [/សមយ័/g, "សម័យ"],
    [/វិសយ័/g, "វិស័យ"],
    [/អភយ័/g, "អភ័យ"],
    [/សង្សយ័/g, "សង្ស័យ"],
    [/(?<!\u17D2)នយ័(?![\u17B6-\u17D3])/g, "ន័យ"],
    [/(?<!\u17D2)វយ័(?![\u17B6-\u17D3])/g, "វ័យ"],
    [/(?<!\u17D2)ភយ័(?![\u17B6-\u17D3])/g, "ភ័យ"],
    // Standardize ឱ្យ (from informal អោយ) even inside unspaced Khmer phrases
    [/(?<!\u17D2)អោយ(?![\u17B6-\u17D3])/g, "ឱ្យ"],
    // Particle ក៍ / ដ៍ -> ក៏ / ដ៏ even inside unspaced Khmer phrases
    [/(?<!\u17D2)ក[\u17CD\u17CE](?![\u17B6-\u17D3])/g, "ក៏"],
    [/(?<!\u17D2)ដ[\u17CD\u17CE](?![\u17B6-\u17D3])/g, "ដ៏"],
  ];

  for (const [pattern, replacement] of SPELLING_RULES) {
    out = out.replace(pattern, replacement);
  }

  // 5. Normalize CJK/Khmer punctuation and spacing cleanly
  return out
    .replace(/[，、]/g, ", ")
    .replace(/[。]/g, "។ ")
    .replace(/[！]/g, "!")
    .replace(/[？]/g, "?")
    .replace(/[：]/g, "៖ ")
    .replace(/\s+([។ៗ៖,!?.])/g, "$1")
    .replace(/([។!?])([^\s\n។!?])/g, "$1 $2")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}

const CJK_RE = /[\u4E00-\u9FFF\u3400-\u4DBF]/;
const HIRAGANA_KATAKANA_RE = /[\u3040-\u30FF]/;
const HANGUL_RE = /[\uAC00-\uD7AF]/;
const KHMER_RE = /[\u1780-\u17FF]/;
const THAI_RE = /[\u0E00-\u0E7F]/;

function classifyCharLocale(ch: string): "km" | "ja" | "ko" | "zh" | "th" | "en" | "neutral" {
  if (KHMER_RE.test(ch)) return "km";
  if (HIRAGANA_KATAKANA_RE.test(ch)) return "ja";
  if (HANGUL_RE.test(ch)) return "ko";
  if (CJK_RE.test(ch)) return "zh";
  if (THAI_RE.test(ch)) return "th";
  if (/[A-Za-z0-9\u00C0-\u024F\u1E00-\u1EFF'_’-]/u.test(ch)) return "en";
  return "neutral";
}

function splitTextIntoScriptRuns(text: string): Array<{ locale: string; text: string }> {
  const runs: Array<{ locale: string; text: string }> = [];
  let curLocale: string | null = null;
  let curText = "";

  for (const ch of text) {
    const chLocale = classifyCharLocale(ch);
    if (chLocale === "neutral") {
      curText += ch;
      continue;
    }
    if (curLocale === null) {
      curLocale = chLocale;
      curText += ch;
      continue;
    }
    if (chLocale === curLocale || (curLocale === "ja" && chLocale === "zh")) {
      curText += ch;
    } else {
      runs.push({ locale: curLocale, text: curText });
      curLocale = chLocale;
      curText = ch;
    }
  }
  if (curText) {
    runs.push({ locale: curLocale || "en", text: curText });
  }
  return runs;
}

/**
 * Splits text into word-safe units (preserving whitespace and punctuation) across
 * single-language or mixed-language utterances so turn slicing never chops mid-word
 * in Khmer, Chinese, Japanese, Korean, Thai, Vietnamese, or English.
 */
export function segmentTextTokensPreserveAll(text: string): string[] {
  const clean = String(text || "");
  if (!clean) return [];
  const runs = splitTextIntoScriptRuns(clean);
  if (typeof Intl !== "undefined" && "Segmenter" in Intl) {
    try {
      const parts: string[] = [];
      for (const run of runs) {
        const seg = new Intl.Segmenter(run.locale, { granularity: "word" });
        for (const item of seg.segment(run.text)) {
          if (!item.segment) continue;
          parts.push(item.segment);
        }
      }
      if (parts.length > 0) return parts;
    } catch {
      // Fallback below
    }
  }
  return clean.match(/\S+\s*|\s+/g) || Array.from(clean);
}

const STANDALONE_PUNCT_OR_SPACE_RE =
  /^[\s\u200B\u200C.,!?;:'"“”‘’()\[\]{}—–\-…·、，。！？：；「」『』【】（）។ៗ៖៕]+$/;

/**
 * Extracts meaningful spoken words/tokens in exact source order for word-by-word
 * translation and lexical inspection (excluding bare whitespace/punctuation, without dropping any word).
 */
export function segmentSourceWords(text: string): string[] {
  const clean = String(text || "").trim();
  if (!clean) return [];
  const runs = splitTextIntoScriptRuns(clean);
  if (typeof Intl !== "undefined" && "Segmenter" in Intl) {
    try {
      const words: string[] = [];
      for (const run of runs) {
        const seg = new Intl.Segmenter(run.locale, { granularity: "word" });
        for (const item of seg.segment(run.text)) {
          const token = item.segment.trim();
          if (!token) continue;
          if (STANDALONE_PUNCT_OR_SPACE_RE.test(token)) continue;
          if (item.isWordLike === false && !/[\p{L}\p{N}]/u.test(token)) continue;
          words.push(token);
        }
      }
      if (words.length > 0) return words;
    } catch {
      // Fallback below
    }
  }
  return clean
    .split(/\s+/)
    .map((t) => t.replace(/^[.,!?;:'"()[\]]+|[.,!?;:'"()[\]]+$/g, ""))
    .filter((t) => t.length > 0 && !STANDALONE_PUNCT_OR_SPACE_RE.test(t));
}

export interface DetectedLanguageInfo {
  code: string;
  labelKh: string;
  nativeLabel: string;
  confidence: number;
  scripts: string[];
}

const VIETNAMESE_SPECIFIC_RE =
  /[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]/;
const LATIN_ACCENT_FR_ES_RE = /[éèêëàâçùûüîïôœñáíóú¿¡]/i;

const LANGUAGE_INFO_MAP: Record<string, { labelKh: string; nativeLabel: string }> = {
  km: { labelKh: "ខ្មែរ", nativeLabel: "ភាសាខ្មែរ" },
  zh: { labelKh: "ចិន", nativeLabel: "中文" },
  en: { labelKh: "អង់គ្លេស", nativeLabel: "English" },
  th: { labelKh: "ថៃ", nativeLabel: "ภาษาไทย" },
  vi: { labelKh: "វៀតណាម", nativeLabel: "Tiếng Việt" },
  ja: { labelKh: "ជប៉ុន", nativeLabel: "日本語" },
  ko: { labelKh: "កូរ៉េ", nativeLabel: "한국어" },
  fr: { labelKh: "បារាំង", nativeLabel: "Français" },
  es: { labelKh: "អេស្ប៉ាញ", nativeLabel: "Español" },
  id: { labelKh: "ឥណ្ឌូនេស៊ី", nativeLabel: "Bahasa Indonesia" },
  ms: { labelKh: "ម៉ាឡេ", nativeLabel: "Bahasa Melayu" },
  hi: { labelKh: "ហិណ្ឌី", nativeLabel: "हिन्दी" },
};

export function getLanguageInfoMeta(code: string): { labelKh: string; nativeLabel: string } {
  const norm = String(code || "auto").toLowerCase().split("-")[0];
  return (
    LANGUAGE_INFO_MAP[norm] || {
      labelKh: norm.toUpperCase() || "ស្វ័យប្រវត្តិ",
      nativeLabel: norm || "Auto",
    }
  );
}

/**
 * Clearly identifies the dominant spoken/written language and constituent scripts
 * with confidence scoring across Khmer, Chinese, English, Thai, Vietnamese,
 * Japanese, Korean, Hindi, Indonesian, Malay, French, and Spanish.
 */
export function detectDetailedLanguage(text: string): DetectedLanguageInfo {
  const clean = String(text || "").trim();
  if (!clean) {
    return {
      code: "auto",
      labelKh: "ស្វ័យប្រវត្តិ",
      nativeLabel: "Auto",
      confidence: 0,
      scripts: [],
    };
  }

  let kmCount = 0;
  let jaCount = 0;
  let koCount = 0;
  let cjkCount = 0;
  let thCount = 0;
  let hiCount = 0;
  let latinCount = 0;

  for (const ch of clean) {
    if (/[\u1780-\u17FF]/.test(ch)) kmCount++;
    else if (/[\u3040-\u30FF]/.test(ch)) jaCount++;
    else if (/[\uAC00-\uD7AF]/.test(ch)) koCount++;
    else if (/[\u4E00-\u9FFF\u3400-\u4DBF]/.test(ch)) cjkCount++;
    else if (/[\u0E00-\u0E7F]/.test(ch)) thCount++;
    else if (/[\u0900-\u097F]/.test(ch)) hiCount++;
    else if (/[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]/.test(ch)) latinCount++;
  }

  const totalLetters = Math.max(
    1,
    kmCount + jaCount + koCount + cjkCount + thCount + hiCount + latinCount
  );

  const scripts: string[] = [];
  if (kmCount > 0) scripts.push("ខ្មែរ (Khmer)");
  if (cjkCount > 0 && jaCount === 0) scripts.push("ចិន (Hanzi)");
  if (jaCount > 0) scripts.push("ជប៉ុន (Kana/Kanji)");
  if (koCount > 0) scripts.push("កូរ៉េ (Hangul)");
  if (thCount > 0) scripts.push("ថៃ (Thai)");
  if (hiCount > 0) scripts.push("ហិណ្ឌី (Devanagari)");
  if (latinCount > 0) scripts.push("ឡាតាំង (Latin)");

  const pick = (code: string, count: number): DetectedLanguageInfo => {
    const meta = getLanguageInfoMeta(code);
    const ratio = count / totalLetters;
    const confidence = Number(Math.min(0.99, Math.max(0.55, 0.55 + ratio * 0.44)).toFixed(2));
    return {
      code,
      labelKh: meta.labelKh,
      nativeLabel: meta.nativeLabel,
      confidence,
      scripts,
    };
  };

  if (jaCount > 0 && jaCount + cjkCount >= Math.max(kmCount, koCount, thCount, latinCount)) {
    return pick("ja", jaCount + cjkCount);
  }
  if (koCount >= Math.max(kmCount, cjkCount, thCount, hiCount, latinCount) && koCount > 0) {
    return pick("ko", koCount);
  }
  if (kmCount >= Math.max(cjkCount, thCount, hiCount, latinCount) && kmCount > 0) {
    return pick("km", kmCount);
  }
  if (cjkCount >= Math.max(thCount, hiCount, latinCount) && cjkCount > 0) {
    return pick("zh", cjkCount);
  }
  if (thCount >= Math.max(hiCount, latinCount) && thCount > 0) {
    return pick("th", thCount);
  }
  if (hiCount >= latinCount && hiCount > 0) {
    return pick("hi", hiCount);
  }

  // Disambiguate Latin-script languages clearly
  if (VIETNAMESE_SPECIFIC_RE.test(clean)) {
    return pick("vi", latinCount);
  }
  if (/[ñ¿¡áéíóú]/i.test(clean) && /\b(el|la|los|las|que|por|para|con|una|uno|hola|gracias)\b/i.test(clean)) {
    return pick("es", latinCount);
  }
  if (LATIN_ACCENT_FR_ES_RE.test(clean) && /\b(je|tu|il|elle|nous|vous|les|des|est|avec|pour|bonjour|merci)\b/i.test(clean)) {
    return pick("fr", latinCount);
  }
  if (/\b(saya|kamu|tidak|yang|dengan|untuk|terima|kasih|selamat|ini|itu)\b/i.test(clean)) {
    return pick("id", latinCount);
  }
  return pick("en", latinCount);
}

