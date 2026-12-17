import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  AudioLines,
  Check,
  ClipboardPaste,
  Copy,
  Download,
  ExternalLink,
  FileAudio,
  Globe,
  Languages,
  Loader2,
  Mic,
  MicOff,
  Radio,
  RefreshCw,
  Send,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import type { ApsaraVoice } from "../data/apsaraCatalog";
import type { DramaCue, WordTranslationPair } from "../types/drama";
import { exportCuesToSrt, formatTimecode } from "../utils/audioMedia";
import { saveDownloadedFile } from "../utils/downloadFolder";
import { fetchJsonSafe } from "../utils/safeFetchJson";
import {
  GOOGLE_DOCS_NEW_URL,
  isGoogleVoiceTypingSupported,
  resolveVoiceTypingEntriesNoOverlap,
  splitIntoNonOverlappingPhrases,
  startGoogleVoiceTypingSession,
  VOICE_TYPING_LANGUAGES,
  type GoogleVoiceTypingSessionHandle,
  type VoiceTypingLangCode,
  type VoiceTypingStatus,
} from "../utils/googleVoiceTyping";
import { resolveAllCueOverlaps } from "../utils/cueTiming";
import {
  detectDetailedLanguage,
  normalizeKhmerOrthography,
  segmentSourceWords,
} from "../utils/khmerOrthography";
import {
  startLiveListenSession,
  type LiveListenSessionHandle,
} from "../utils/liveListenClient";

export interface VoiceTypingEntry {
  id: string;
  startSec: number;
  endSec: number;
  speakerName: string;
  speakerGender?: "female" | "male";
  originalText: string;
  khmerText: string;
  detectedLanguage: string;
  detectedLanguageLabel: string;
  detectedLanguageNative: string;
  languageConfidence: number;
  scripts: string[];
  segmentedWords: string[];
  wordPairs: WordTranslationPair[];
  source: "google-docs-voice" | "whisper-mic" | "whisper-file" | "manual-paste";
  isTranslating?: boolean;
}

interface VoiceTypingWorkspaceProps {
  voices: ApsaraVoice[];
  onSendCuesToStudio: (cues: DramaCue[]) => void;
}

const VOICE_TYPING_STORAGE_KEY = "apsaradub_voice_typing_prefs_v1";

export const VoiceTypingWorkspace: React.FC<VoiceTypingWorkspaceProps> = ({
  voices,
  onSendCuesToStudio,
}) => {
  const [selectedLang, setSelectedLang] = useState<VoiceTypingLangCode>(() => {
    try {
      const saved = localStorage.getItem(VOICE_TYPING_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved) as { lang?: VoiceTypingLangCode };
        if (parsed.lang && VOICE_TYPING_LANGUAGES.some((l) => l.code === parsed.lang)) {
          return parsed.lang;
        }
      }
    } catch {
      // ignore
    }
    return "auto";
  });

  const [autoPunctuation, setAutoPunctuation] = useState(true);
  const [autoDocsClipboardSync, setAutoDocsClipboardSync] = useState(false);
  const [activeEngine, setActiveEngine] = useState<"google-voice" | "whisper-mic">("google-voice");
  const [status, setStatus] = useState<VoiceTypingStatus>("idle");
  const [statusDetail, setStatusDetail] = useState<string>(
    "ត្រៀមភ្ជាប់ Google Docs Voice Typing ដោយស្វ័យប្រវត្តិ (មិនប្រើ API Key)"
  );
  const [audioLevel, setAudioLevel] = useState(0);
  const [interimText, setInterimText] = useState("");
  const [manualText, setManualText] = useState("");
  const [entries, setEntries] = useState<VoiceTypingEntry[]>([]);
  const [isTranslatingManual, setIsTranslatingManual] = useState(false);
  const [isTranscribingFile, setIsTranscribingFile] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const googleSessionRef = useRef<GoogleVoiceTypingSessionHandle | null>(null);
  const whisperSessionRef = useRef<LiveListenSessionHandle | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const entriesRef = useRef<VoiceTypingEntry[]>([]);
  const timelineCursorSecRef = useRef<number>(0);
  const lastClipboardRef = useRef<string>("");
  const webSpeechSupported = useMemo(() => isGoogleVoiceTypingSupported(), []);

  useEffect(() => {
    entriesRef.current = entries;
    timelineCursorSecRef.current =
      entries.length > 0 ? Math.max(...entries.map((e) => e.endSec)) : 0;
  }, [entries]);

  useEffect(() => {
    try {
      localStorage.setItem(VOICE_TYPING_STORAGE_KEY, JSON.stringify({ lang: selectedLang }));
    } catch {
      // ignore
    }
  }, [selectedLang]);

  const stopAllMicSessions = useCallback(() => {
    if (googleSessionRef.current) {
      googleSessionRef.current.stop();
      googleSessionRef.current = null;
    }
    if (whisperSessionRef.current) {
      whisperSessionRef.current.stop();
      whisperSessionRef.current = null;
    }
    setStatus("stopped");
    setAudioLevel(0);
    setInterimText("");
  }, []);

  useEffect(() => {
    return () => {
      googleSessionRef.current?.stop();
      whisperSessionRef.current?.stop();
    };
  }, []);

  const translateAndAppendEntry = useCallback(
    async (payload: {
      id: string;
      text: string;
      durationSec?: number;
      speakerName?: string;
      speakerGender?: "female" | "male";
      source: VoiceTypingEntry["source"];
      preTranslatedKhmer?: string;
      preWordPairs?: WordTranslationPair[];
    }) => {
      const clean = payload.text.trim();
      if (!clean) return;

      const phrases = splitIntoNonOverlappingPhrases(clean);
      const totalChars = Math.max(1, phrases.reduce((sum, p) => sum + p.length, 0));
      const allWordsCount = Math.max(1, segmentSourceWords(clean).length);
      const baseTotalDur = Math.max(
        0.7 * phrases.length,
        Math.min(25, payload.durationSec || Math.max(1.4, allWordsCount * 0.45))
      );

      let cursor =
        timelineCursorSecRef.current > 0 || entriesRef.current.length > 0
          ? Number((timelineCursorSecRef.current + 0.08).toFixed(2))
          : 0;

      const optimisticList: VoiceTypingEntry[] = phrases.map((phrase, idx) => {
        const entryId = phrases.length === 1 ? payload.id : `${payload.id}_p${idx}`;
        const localDet = detectDetailedLanguage(phrase);
        const localWords = segmentSourceWords(phrase);
        const shareDur =
          phrases.length === 1
            ? baseTotalDur
            : Math.max(0.6, Math.min(18, (phrase.length / totalChars) * baseTotalDur));
        const startSec = Number(cursor.toFixed(2));
        const endSec = Number((startSec + shareDur).toFixed(2));
        cursor = Number((endSec + 0.08).toFixed(2));

        const usePreTranslated =
          phrases.length === 1 && Boolean(payload.preTranslatedKhmer?.trim());

        return {
          id: entryId,
          startSec,
          endSec,
          speakerName: payload.speakerName || "អ្នកនិយាយ",
          speakerGender: payload.speakerGender || "female",
          originalText: phrase,
          khmerText: usePreTranslated
            ? normalizeKhmerOrthography(payload.preTranslatedKhmer!)
            : "",
          detectedLanguage: localDet.code,
          detectedLanguageLabel: localDet.labelKh,
          detectedLanguageNative: localDet.nativeLabel,
          languageConfidence: localDet.confidence,
          scripts: localDet.scripts,
          segmentedWords: localWords,
          wordPairs: phrases.length === 1 ? payload.preWordPairs || [] : [],
          source: payload.source,
          isTranslating: !(
            usePreTranslated &&
            Array.isArray(payload.preWordPairs) &&
            payload.preWordPairs.length > 0
          ),
        };
      });

      timelineCursorSecRef.current =
        optimisticList[optimisticList.length - 1]?.endSec ?? timelineCursorSecRef.current;

      setEntries((prev) => {
        const merged = resolveVoiceTypingEntriesNoOverlap(
          [...prev, ...optimisticList],
          0.08,
          0.45
        );
        entriesRef.current = merged;
        if (merged.length > 0) {
          timelineCursorSecRef.current = merged[merged.length - 1].endSec;
        }
        return merged;
      });
      setManualText((prev) => (prev.trim() ? `${prev.trim()} ${clean}` : clean));

      await Promise.all(
        optimisticList.map(async (entry) => {
          if (!entry.isTranslating) return;
          try {
            const resp = await fetchJsonSafe<{
              detectedLanguage: string;
              detectedLanguageLabel: string;
              detectedLanguageNative: string;
              languageConfidence: number;
              scripts: string[];
              segmentedWords: string[];
              wordPairs: WordTranslationPair[];
              khmerText: string;
            }>("/api/stt/voice-typing-translate", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                text: entry.originalText,
                sourceLang: selectedLang === "auto" ? "auto" : selectedLang.split("-")[0],
                targetLang: "km",
              }),
            });

            setEntries((prev) =>
              prev.map((item) =>
                item.id === entry.id
                  ? {
                      ...item,
                      detectedLanguage: resp.detectedLanguage || item.detectedLanguage,
                      detectedLanguageLabel: resp.detectedLanguageLabel || item.detectedLanguageLabel,
                      detectedLanguageNative:
                        resp.detectedLanguageNative || item.detectedLanguageNative,
                      languageConfidence: resp.languageConfidence || item.languageConfidence,
                      scripts: resp.scripts?.length ? resp.scripts : item.scripts,
                      segmentedWords:
                        resp.segmentedWords?.length > 0 ? resp.segmentedWords : item.segmentedWords,
                      wordPairs: resp.wordPairs?.length > 0 ? resp.wordPairs : item.wordPairs,
                      khmerText: resp.khmerText
                        ? normalizeKhmerOrthography(resp.khmerText)
                        : item.khmerText || entry.originalText,
                      isTranslating: false,
                    }
                  : item
              )
            );
          } catch {
            setEntries((prev) =>
              prev.map((item) =>
                item.id === entry.id ? { ...item, isTranslating: false } : item
              )
            );
          }
        })
      );
    },
    [selectedLang]
  );

  const startGoogleVoiceTyping = useCallback(async () => {
    stopAllMicSessions();
    setErrorBanner(null);
    setActiveEngine("google-voice");
    setStatus("connecting");
    setStatusDetail("កំពុងភ្ជាប់ Google Docs Voice Typing ដោយស្វ័យប្រវត្តិ (គ្មាន API Key)...");

    const handle = await startGoogleVoiceTypingSession({
      language: selectedLang,
      autoPunctuation,
      onStatus: (nextStatus, msg) => {
        setStatus(nextStatus);
        if (msg) setStatusDetail(msg);
      },
      onInterim: (txt) => {
        setInterimText(txt);
      },
      onLevelChange: (rms) => {
        setAudioLevel(rms);
      },
      onFinalSegment: (seg) => {
        setInterimText("");
        void translateAndAppendEntry({
          id: seg.id,
          text: seg.text,
          durationSec: seg.durationSec,
          source: "google-docs-voice",
        });
      },
      onError: (message, recommendWhisper) => {
        setErrorBanner(
          recommendWhisper
            ? `${message}`
            : message
        );
      },
    });
    googleSessionRef.current = handle;
  }, [autoPunctuation, selectedLang, stopAllMicSessions, translateAndAppendEntry]);

  const startWhisperMic = useCallback(async () => {
    stopAllMicSessions();
    setErrorBanner(null);
    setActiveEngine("whisper-mic");
    setStatus("connecting");
    setStatusDetail("កំពុងភ្ជាប់ OpenAI Whisper Keyless Mic (ស្តាប់ & បំបែកពាក្យគ្មាន API Key)...");

    try {
      const handle = await startLiveListenSession({
        profile: "khmer_whisper_keyless",
        dramaGenre: "modern",
        monitorAudio: false,
        allowTranslation: true,
        language: selectedLang,
        onAudioLevel: (rms) => setAudioLevel(rms),
        onClose: () => {
          setStatus((cur) => (cur === "listening" || cur === "connecting" ? "stopped" : cur));
        },
        onEvent: (event) => {
          if (event.type === "ready") {
            setStatus("listening");
            setStatusDetail(
              `កំពុងស្តាប់តាម ${event.routeLabel || "Whisper Keyless"} (គ្មាន API Key)`
            );
          } else if (event.type === "interim") {
            setInterimText(event.text);
          } else if (event.type === "transcript") {
            if (event.text) setInterimText(event.text);
          } else if (event.type === "cue_final") {
            setInterimText("");
            void translateAndAppendEntry({
              id: `whm_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
              text: event.originalText,
              durationSec: event.durationSec,
              speakerGender: event.speakerGender,
              source: "whisper-mic",
              preTranslatedKhmer: event.khmerText,
              preWordPairs: event.wordPairs,
            });
          } else if (event.type === "error") {
            setStatus("stopped");
            setErrorBanner(event.message);
          }
        },
      });
      whisperSessionRef.current = handle;
    } catch (err) {
      setStatus("stopped");
      setErrorBanner(
        err instanceof Error ? err.message : "មិនអាចភ្ជាប់ Whisper Keyless Mic បានទេ"
      );
    }
  }, [selectedLang, stopAllMicSessions, translateAndAppendEntry]);

  // Auto-connect Google Docs Voice Typing silently when microphone permission is already granted
  useEffect(() => {
    if (!webSpeechSupported) return;
    let cancelled = false;
    const permApi = navigator.permissions;
    if (permApi && typeof permApi.query === "function") {
      void permApi
        .query({ name: "microphone" as PermissionName })
        .then((res) => {
          if (!cancelled && res.state === "granted") {
            void startGoogleVoiceTyping();
          }
        })
        .catch(() => {
          // Permissions API unavailable: keep ready for one-click start
        });
    }
    return () => {
      cancelled = true;
    };
    // Run only once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Optional auto-sync from clipboard when returning from Google Docs tab
  useEffect(() => {
    if (!autoDocsClipboardSync) return;
    const handleFocusSync = async () => {
      if (!navigator.clipboard?.readText) return;
      try {
        const clip = (await navigator.clipboard.readText()).trim();
        if (!clip || clip === lastClipboardRef.current) return;
        lastClipboardRef.current = clip;
        setManualText(clip);
        await translateAndAppendEntry({
          id: `gdoc_clip_${Date.now()}`,
          text: clip,
          source: "manual-paste",
        });
      } catch {
        // Clipboard read requires explicit focus/permission; ignore silently
      }
    };
    window.addEventListener("focus", handleFocusSync);
    return () => window.removeEventListener("focus", handleFocusSync);
  }, [autoDocsClipboardSync, translateAndAppendEntry]);

  const handleLanguageChange = (nextLang: VoiceTypingLangCode) => {
    setSelectedLang(nextLang);
    if (status === "listening" || status === "connecting" || status === "reconnecting") {
      googleSessionRef.current?.setLanguage(nextLang);
    }
  };

  const handleAnalyzeAndTranslateManualText = async () => {
    const clean = manualText.trim();
    if (!clean) return;
    setIsTranslatingManual(true);
    setErrorBanner(null);
    try {
      const sentenceChunks = splitIntoNonOverlappingPhrases(clean);
      const resp = await fetchJsonSafe<{
        items?: Array<{
          id: string;
          originalText: string;
          detectedLanguage: string;
          detectedLanguageLabel: string;
          detectedLanguageNative: string;
          languageConfidence: number;
          scripts: string[];
          segmentedWords: string[];
          wordPairs: WordTranslationPair[];
          khmerText: string;
        }>;
        originalText: string;
        detectedLanguage: string;
        detectedLanguageLabel: string;
        detectedLanguageNative: string;
        languageConfidence: number;
        scripts: string[];
        segmentedWords: string[];
        wordPairs: WordTranslationPair[];
        khmerText: string;
      }>("/api/stt/voice-typing-translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: clean,
          segments:
            sentenceChunks.length > 1
              ? sentenceChunks.map((txt, idx) => ({ id: `vt_line_${Date.now()}_${idx}`, text: txt }))
              : undefined,
          sourceLang: selectedLang === "auto" ? "auto" : selectedLang.split("-")[0],
          targetLang: "km",
        }),
      });

      const rawItems =
        resp.items && resp.items.length > 0
          ? resp.items
          : [
              {
                id: `vt_full_${Date.now()}`,
                originalText: resp.originalText || clean,
                detectedLanguage: resp.detectedLanguage,
                detectedLanguageLabel: resp.detectedLanguageLabel,
                detectedLanguageNative: resp.detectedLanguageNative,
                languageConfidence: resp.languageConfidence,
                scripts: resp.scripts || [],
                segmentedWords: resp.segmentedWords || segmentSourceWords(clean),
                wordPairs: resp.wordPairs || [],
                khmerText: normalizeKhmerOrthography(resp.khmerText || clean),
              },
            ];

      let cursor = 0;
      const nextEntries: VoiceTypingEntry[] = resolveVoiceTypingEntriesNoOverlap(
        rawItems.map((it, idx) => {
          const dur = Math.max(0.8, Math.min(20, (it.segmentedWords?.length || 2) * 0.48));
          const startSec = Number(cursor.toFixed(2));
          const endSec = Number((cursor + dur).toFixed(2));
          cursor = endSec + 0.08;
          return {
            id: it.id || `vt_m_${Date.now()}_${idx}`,
            startSec,
            endSec,
            speakerName: "អ្នកនិយាយ",
            speakerGender: "female",
            originalText: it.originalText,
            khmerText: normalizeKhmerOrthography(it.khmerText),
            detectedLanguage: it.detectedLanguage,
            detectedLanguageLabel: it.detectedLanguageLabel,
            detectedLanguageNative: it.detectedLanguageNative,
            languageConfidence: it.languageConfidence,
            scripts: it.scripts || [],
            segmentedWords: it.segmentedWords || [],
            wordPairs: it.wordPairs || [],
            source: "manual-paste",
          };
        }),
        0.08,
        0.45
      );
      entriesRef.current = nextEntries;
      timelineCursorSecRef.current =
        nextEntries.length > 0 ? nextEntries[nextEntries.length - 1].endSec : 0;
      setEntries(nextEntries);
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : "មិនអាចវិភាគ & បកប្រែអត្ថបទបានទេ"
      );
    } finally {
      setIsTranslatingManual(false);
    }
  };

  const handleUploadAudioVideo = async (file: File) => {
    setIsTranscribingFile(true);
    setErrorBanner(null);
    setStatusDetail(`កំពុងស្តាប់ & បំបែកពាក្យពីឯកសារ «${file.name}» ដោយមិនប្រើ API Key...`);
    try {
      const dotIdx = file.name.lastIndexOf(".");
      const ext = dotIdx >= 0 ? file.name.slice(dotIdx) : ".wav";
      const srcParam = selectedLang === "auto" ? "auto" : selectedLang.split("-")[0];
      const data = await fetchJsonSafe<{
        detectedLanguage: string;
        detectedLanguageLabel: string;
        detectedLanguageNative: string;
        languageConfidence: number;
        scripts: string[];
        originalText: string;
        khmerText: string;
        segments: Array<{
          id: string;
          startSec: number;
          endSec: number;
          speakerName: string;
          speakerGender?: "female" | "male";
          text: string;
          translatedText?: string;
          wordPairs?: WordTranslationPair[];
        }>;
      }>(
        `/api/stt/transcribe-file?ext=${encodeURIComponent(ext)}&lang=${encodeURIComponent(
          srcParam
        )}&targetLang=km&mode=balanced`,
        {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: file,
        }
      );

      const nextEntries: VoiceTypingEntry[] = resolveVoiceTypingEntriesNoOverlap(
        (data.segments || []).map((seg, idx) => {
          const det = detectDetailedLanguage(seg.text);
          return {
            id: seg.id || `file_seg_${Date.now()}_${idx}`,
            startSec: seg.startSec,
            endSec: seg.endSec,
            speakerName: seg.speakerName || "តួអង្គ",
            speakerGender: seg.speakerGender || "female",
            originalText: seg.text,
            khmerText: normalizeKhmerOrthography(seg.translatedText || seg.text),
            detectedLanguage: data.detectedLanguage || det.code,
            detectedLanguageLabel: data.detectedLanguageLabel || det.labelKh,
            detectedLanguageNative: data.detectedLanguageNative || det.nativeLabel,
            languageConfidence: data.languageConfidence || det.confidence,
            scripts: data.scripts?.length ? data.scripts : det.scripts,
            segmentedWords: segmentSourceWords(seg.text),
            wordPairs: seg.wordPairs || [],
            source: "whisper-file" as const,
          };
        }),
        0.08,
        0.45
      );

      entriesRef.current = nextEntries;
      timelineCursorSecRef.current =
        nextEntries.length > 0 ? nextEntries[nextEntries.length - 1].endSec : 0;
      setEntries(nextEntries);
      setManualText(data.originalText || nextEntries.map((e) => e.originalText).join("\n"));
      setStatusDetail(
        `បានស្តាប់ & បកប្រែពេញលេញពី «${file.name}» (${nextEntries.length} ឃ្លា · ភាសា៖ ${data.detectedLanguageLabel})`
      );
    } catch (err) {
      setErrorBanner(
        err instanceof Error
          ? err.message
          : "មិនអាចស្តាប់ឯកសារសំឡេង/វីដេអូបានទេ"
      );
    } finally {
      setIsTranscribingFile(false);
    }
  };

  const handlePasteClipboardNow = async () => {
    if (!navigator.clipboard?.readText) return;
    try {
      const clip = (await navigator.clipboard.readText()).trim();
      if (!clip) return;
      lastClipboardRef.current = clip;
      setManualText((prev) => (prev.trim() ? `${prev.trim()}\n${clip}` : clip));
      await translateAndAppendEntry({
        id: `gdoc_paste_${Date.now()}`,
        text: clip,
        source: "manual-paste",
      });
    } catch {
      setErrorBanner("សូមចុច Ctrl+V (ឬ Paste) ក្នុងប្រអប់អត្ថបទខាងក្រោមផ្ទាល់។");
    }
  };

  const aggregated = useMemo(() => {
    const fullOriginal = entries.map((e) => e.originalText).filter(Boolean).join(" ");
    const fullKhmer = normalizeKhmerOrthography(
      entries.map((e) => e.khmerText).filter(Boolean).join(" ")
    );
    const allSegmentedWords = entries.flatMap((e) => e.segmentedWords);
    const allWordPairs = entries.flatMap((e) => e.wordPairs);
    const liveDet = detectDetailedLanguage(fullOriginal || manualText || interimText);
    const primaryEntry = entries[entries.length - 1];
    return {
      fullOriginal,
      fullKhmer,
      allSegmentedWords,
      allWordPairs,
      detectedLabel: primaryEntry?.detectedLanguageLabel || liveDet.labelKh,
      detectedNative: primaryEntry?.detectedLanguageNative || liveDet.nativeLabel,
      detectedCode: primaryEntry?.detectedLanguage || liveDet.code,
      confidence: primaryEntry?.languageConfidence || liveDet.confidence,
      scripts: primaryEntry?.scripts?.length ? primaryEntry.scripts : liveDet.scripts,
    };
  }, [entries, interimText, manualText]);

  const handleCopyText = async (id: string, text: string) => {
    if (!text.trim()) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1600);
    } catch {
      // ignore
    }
  };

  const handleExportSrt = () => {
    if (entries.length === 0) return;
    const defaultVoice = voices[0]?.id || "km-KH-PisethNeural";
    const tempCues: DramaCue[] = entries.map((e, i) => ({
      id: `vt_exp_${i}`,
      startSec: e.startSec,
      endSec: e.endSec,
      speakerId: "S1",
      speakerName: e.speakerName,
      chineseText: e.originalText,
      khmerText: e.khmerText || e.originalText,
      voiceId: defaultVoice,
      emotion: "natural",
      breathLevel: "natural",
      preset: "storyteller",
      fitToCue: true,
    }));
    const srt = exportCuesToSrt(tempCues, "bilingual");
    void saveDownloadedFile(
      new Blob([srt], { type: "text/plain;charset=utf-8" }),
      "google-docs-voice-typing-khmer.srt"
    );
  };

  const handleExportTxt = () => {
    if (entries.length === 0) return;
    const lines = [
      `=== អត្ថបទដើម (${aggregated.detectedLabel} / ${aggregated.detectedNative}) ===`,
      aggregated.fullOriginal,
      "",
      "=== បំបែកពាក្យ (Word Segmentation) ===",
      aggregated.allSegmentedWords.join(" | "),
      "",
      "=== បកប្រែពីមួយពាក្យទៅមួយពាក្យ (Word-by-Word Khmer) ===",
      aggregated.allWordPairs.map((p) => `${p.src} → ${p.km}`).join(" · "),
      "",
      "=== អត្ថន័យខ្មែរពេញលេញ (មិនកាត់ពាក្យចោល) ===",
      aggregated.fullKhmer,
    ].join("\n");
    void saveDownloadedFile(
      new Blob([lines], { type: "text/plain;charset=utf-8" }),
      "voice-typing-word-by-word-khmer.txt"
    );
  };

  const handleSendToStudio = () => {
    if (entries.length === 0) return;
    const femaleVoice = voices.find((v) => v.gender === "female") || voices[0];
    const maleVoice = voices.find((v) => v.gender === "male") || voices[0];
    const rawCues: DramaCue[] = entries.map((e, idx) => {
      const isMale = e.speakerGender === "male";
      const chosen = isMale ? maleVoice : femaleVoice;
      return {
        id: `vt_cue_${Date.now()}_${idx}`,
        startSec: e.startSec,
        endSec: e.endSec,
        speakerId: isMale ? "char_male" : "char_female",
        speakerName: e.speakerName || (isMale ? "តួប្រុស ១" : "តួស្រី ១"),
        speakerGender: isMale ? "male" : "female",
        speakerAgeGroup: "adult",
        chineseText: e.originalText,
        khmerText: e.khmerText || e.originalText,
        ...(e.wordPairs.length > 0 ? { wordPairs: e.wordPairs } : {}),
        voiceId: chosen?.id || "km-KH-SreymomNeural",
        emotion: "natural",
        breathLevel: "natural",
        preset: "storyteller",
        fitToCue: true,
      };
    });
    const maxEnd = Math.max(5, ...rawCues.map((c) => c.endSec + 0.5));
    const resolved = resolveAllCueOverlaps(rawCues, maxEnd, {
      gapSec: 0.08,
      fitToDubDuration: false,
    });
    onSendCuesToStudio(resolved.cues);
  };

  const isListeningNow =
    status === "listening" || status === "connecting" || status === "reconnecting";

  return (
    <div className="w-full min-w-0 px-2 sm:px-3 md:px-4 pt-5 pb-8 space-y-4">
      {/* Top Workspace Control Bar */}
      <div className="bg-[#121722] border border-white/10 rounded-xl p-4 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-base sm:text-lg font-bold text-white tracking-tight">
                Speech-to-Text · Google Docs Voice Typing &amp; Whisper (ដាច់ដោយឡែកពីគ្នា)
              </h1>
              <span className="px-2 py-0.5 rounded border border-emerald-500/40 bg-emerald-500/15 text-[11px] font-semibold text-emerald-300 whitespace-nowrap">
                {activeEngine === "whisper-mic"
                  ? "OpenAI Whisper សុទ្ធ · គ្មាន API Key"
                  : "Google Web Speech សុទ្ធ · គ្មាន API Key"}
              </span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              ស្តាប់សំឡេង បំបែកពាក្យ សម្គាល់ភាសាច្បាស់លាស់ និងបកប្រែជាភាសាខ្មែរពីមួយពាក្យទៅមួយពាក្យដោយរក្សាអត្ថន័យពេញលេញ មិនកាត់ពាក្យចោល។
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <a
              href={GOOGLE_DOCS_NEW_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="px-3 py-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 hover:bg-sky-500/25 text-xs font-medium text-sky-200 flex items-center gap-1.5 whitespace-nowrap shrink-0"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              <span>បើក Google Docs Voice Typing</span>
            </a>
            <button
              type="button"
              onClick={() => setAutoDocsClipboardSync((v) => !v)}
              aria-pressed={autoDocsClipboardSync}
              className={`px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors ${
                autoDocsClipboardSync
                  ? "border-emerald-400/60 bg-emerald-500/20 text-emerald-200"
                  : "border-white/10 bg-[#0B0E14] text-slate-300 hover:bg-white/5"
              }`}
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>
                {autoDocsClipboardSync
                  ? "កំពុងភ្ជាប់ Clipboard Google Docs"
                  : "ភ្ជាប់ Sync Clipboard Google Docs"}
              </span>
            </button>
          </div>
        </div>

        {/* Live Listening & Language Controls */}
        <div className="pt-3 border-t border-white/10 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            {isListeningNow && activeEngine === "google-voice" ? (
              <button
                type="button"
                onClick={stopAllMicSessions}
                className="px-4 py-2 rounded-lg bg-rose-500 hover:bg-rose-400 text-white text-xs font-semibold flex items-center gap-2 whitespace-nowrap shrink-0"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                <span>បញ្ឈប់ Google Voice Typing</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void startGoogleVoiceTyping()}
                className="px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-xs font-semibold flex items-center gap-2 whitespace-nowrap shrink-0"
              >
                <Mic className="w-4 h-4" />
                <span>ភ្ជាប់ Google Voice Typing សុទ្ធ</span>
              </button>
            )}

            {isListeningNow && activeEngine === "whisper-mic" ? (
              <button
                type="button"
                onClick={stopAllMicSessions}
                className="px-3.5 py-2 rounded-lg bg-rose-500 hover:bg-rose-400 text-white text-xs font-semibold flex items-center gap-2 whitespace-nowrap shrink-0"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                <span>បញ្ឈប់ Whisper Mic</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void startWhisperMic()}
                className="px-3.5 py-2 rounded-lg border border-amber-500/40 bg-amber-500/15 hover:bg-amber-500/25 text-amber-200 text-xs font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0"
              >
                <AudioLines className="w-3.5 h-3.5" />
                <span>OpenAI Whisper Mic សុទ្ធ (ដាច់ដោយឡែក)</span>
              </button>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept="audio/*,video/*,.mp3,.wav,.m4a,.mp4,.mov,.webm,.ogg"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = "";
                if (file) void handleUploadAudioVideo(file);
              }}
            />
            <button
              type="button"
              disabled={isTranscribingFile}
              onClick={() => fileInputRef.current?.click()}
              className="px-3.5 py-2 rounded-lg border border-white/10 bg-[#0B0E14] hover:bg-white/5 disabled:opacity-50 text-slate-200 text-xs font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0"
            >
              {isTranscribingFile ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-400" />
              ) : (
                <FileAudio className="w-3.5 h-3.5 text-sky-400" />
              )}
              <span>
                {isTranscribingFile
                  ? "កំពុងស្តាប់ឯកសារ (Whisper)..."
                  : "ផ្ទុកឯកសារសំឡេង / វីដេអូ (Whisper សុទ្ធ)"}
              </span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <Globe className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              <span className="whitespace-nowrap">ភាសានិយាយ៖</span>
              <select
                value={selectedLang}
                onChange={(e) => handleLanguageChange(e.target.value as VoiceTypingLangCode)}
                className="px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-white focus:outline-none focus:border-amber-500/60"
              >
                {VOICE_TYPING_LANGUAGES.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.labelKh} ({l.nativeLabel})
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              onClick={() => setAutoPunctuation((v) => !v)}
              aria-pressed={autoPunctuation}
              className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium whitespace-nowrap shrink-0 ${
                autoPunctuation
                  ? "border-amber-400/50 bg-amber-500/15 text-amber-200"
                  : "border-white/10 bg-[#0B0E14] text-slate-400"
              }`}
            >
              វណ្ណយុត្តិស្វ័យប្រវត្តិ៖ {autoPunctuation ? "បើក" : "បិទ"}
            </button>
          </div>
        </div>

        {/* Audio Meter + Clear Language Identification Readout */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2 border-t border-white/10">
          <div className="bg-[#0B0E14] border border-white/10 rounded-lg px-3 py-2 flex items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="text-[11px] text-slate-400">ស្ថានភាពស្តាប់សំឡេង</div>
              <div className="text-xs font-medium text-slate-100 truncate mt-0.5">
                {isListeningNow ? (
                  <span className="text-emerald-300 flex items-center gap-1.5">
                    <Radio className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{statusDetail}</span>
                  </span>
                ) : (
                  <span className="flex items-center gap-1.5 text-slate-300">
                    <MicOff className="w-3.5 h-3.5 shrink-0 text-slate-500" />
                    <span className="truncate">{statusDetail}</span>
                  </span>
                )}
              </div>
            </div>
            <div className="w-24 shrink-0 space-y-1">
              <div className="flex items-center justify-between text-[10px] font-mono-tabular text-slate-400">
                <span>កម្រិតសំឡេង</span>
                <span>{Math.round(audioLevel * 100)}%</span>
              </div>
              <div className="h-1.5 rounded bg-white/10 overflow-hidden">
                <div
                  className="h-full bg-emerald-400 transition-all duration-75"
                  style={{ width: `${Math.min(100, Math.round(audioLevel * 100))}%` }}
                />
              </div>
            </div>
          </div>

          <div className="bg-[#0B0E14] border border-white/10 rounded-lg px-3 py-2 flex items-center justify-between gap-2">
            <div>
              <div className="text-[11px] text-slate-400">សម្គាល់ភាសាស្វ័យប្រវត្តិ</div>
              <div className="text-xs font-semibold text-amber-300 mt-0.5 flex items-center gap-1.5">
                <span>
                  {aggregated.detectedLabel} ({aggregated.detectedNative})
                </span>
              </div>
            </div>
            <div className="text-right font-mono-tabular">
              <div className="text-[11px] text-slate-400">ទំនុកចិត្ត</div>
              <div className="text-xs font-semibold text-emerald-300">
                {aggregated.confidence > 0 ? `${Math.round(aggregated.confidence * 100)}%` : "—"}
              </div>
            </div>
          </div>

          <div className="bg-[#0B0E14] border border-white/10 rounded-lg px-3 py-2 flex items-center justify-between gap-2">
            <div>
              <div className="text-[11px] text-slate-400">ចំនួនពាក្យដែលបានបំបែក</div>
              <div className="text-xs font-semibold text-sky-300 font-mono-tabular mt-0.5">
                {aggregated.allSegmentedWords.length} ពាក្យ · {entries.length} ឃ្លា
              </div>
            </div>
            <div className="text-right text-[11px] text-slate-400 truncate max-w-[140px]">
              {aggregated.scripts.length > 0 ? aggregated.scripts.join(", ") : "មិនទាន់មានអក្សរ"}
            </div>
          </div>
        </div>

        {errorBanner && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200 flex flex-wrap items-center justify-between gap-2">
            <span>{errorBanner}</span>
            {activeEngine === "google-voice" && (
              <button
                type="button"
                onClick={() => void startWhisperMic()}
                className="px-2.5 py-1 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-[11px] font-semibold whitespace-nowrap shrink-0"
              >
                ប្តូរទៅ Whisper Keyless Mic ភ្លាម
              </button>
            )}
          </div>
        )}
      </div>

      {/* Main Analytical Workspace Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Column 1: Dictation / Audio Input & Live Transcript */}
        <section className="xl:col-span-5 bg-[#121722] border border-white/10 rounded-xl p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
              <Mic className="w-4 h-4 text-emerald-400" />
              <span>១. ស្តាប់សំឡេង & បិទភ្ជាប់ពី Google Docs</span>
            </h2>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => void handlePasteClipboardNow()}
                className="px-2.5 py-1 rounded border border-white/10 bg-[#0B0E14] hover:bg-white/5 text-[11px] text-slate-200 flex items-center gap-1 whitespace-nowrap"
              >
                <ClipboardPaste className="w-3 h-3 text-sky-400" />
                <span>ទាញពី Clipboard</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setManualText("");
                  entriesRef.current = [];
                  timelineCursorSecRef.current = 0;
                  setEntries([]);
                  setInterimText("");
                }}
                className="px-2 py-1 rounded border border-white/10 bg-[#0B0E14] hover:bg-rose-500/15 text-[11px] text-slate-300 hover:text-rose-200 flex items-center gap-1 whitespace-nowrap"
              >
                <Trash2 className="w-3 h-3" />
                <span>សម្អាត</span>
              </button>
            </div>
          </div>

          {interimText && (
            <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-100">
              <span className="text-[10px] font-semibold uppercase tracking-wide text-emerald-300 mr-2">
                កំពុងស្តាប់៖
              </span>
              <span>{interimText}</span>
            </div>
          )}

          <textarea
            rows={7}
            value={manualText}
            onChange={(e) => setManualText(e.target.value)}
            placeholder="និយាយចូលមីក្រូហ្វូនដោយផ្ទាល់ ឬបិទភ្ជាប់អត្ថបទពី Google Docs Voice Typing (ភាសាខ្មែរ ចិន អង់គ្លេស ថៃ វៀតណាម ជប៉ុន កូរ៉េ...) នៅទីនេះ — បន្ទាប់មកចុច «បំបែកពាក្យ & បកប្រែពេញលេញ»..."
            className="w-full px-3 py-2.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-slate-100 leading-relaxed focus:outline-none focus:border-amber-500/60"
          />

          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] text-slate-400">
              ប្រើម៉ាស៊ីនបំបែកពាក្យ & បកប្រែពេញលេញ (មិនកាត់ពាក្យចោល)
            </span>
            <button
              type="button"
              disabled={isTranslatingManual || !manualText.trim()}
              onClick={() => void handleAnalyzeAndTranslateManualText()}
              className="px-3.5 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap shrink-0"
            >
              {isTranslatingManual ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              <span>បំបែកពាក្យ & បកប្រែពេញលេញ</span>
            </button>
          </div>
        </section>

        {/* Column 2: Full-Meaning Khmer Output + Export / Studio Bridge */}
        <section className="xl:col-span-7 bg-[#121722] border border-white/10 rounded-xl p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
              <Languages className="w-4 h-4 text-amber-400" />
              <span>២. អត្ថន័យភាសាខ្មែរពេញលេញ (អក្ខរាវិរុទ្ធស្តង់ដារ · មិនកាត់ពាក្យចោល)</span>
            </h2>
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={!aggregated.fullKhmer}
                onClick={() => void handleCopyText("khmer", aggregated.fullKhmer)}
                className="px-2.5 py-1 rounded border border-white/10 bg-[#0B0E14] hover:bg-white/5 disabled:opacity-45 text-[11px] text-slate-200 flex items-center gap-1 whitespace-nowrap"
              >
                {copiedId === "khmer" ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3" />
                )}
                <span>ចម្លងខ្មែរ</span>
              </button>
              <button
                type="button"
                disabled={entries.length === 0}
                onClick={handleExportTxt}
                className="px-2.5 py-1 rounded border border-white/10 bg-[#0B0E14] hover:bg-white/5 disabled:opacity-45 text-[11px] text-slate-200 flex items-center gap-1 whitespace-nowrap"
              >
                <Download className="w-3 h-3" />
                <span>.TXT</span>
              </button>
              <button
                type="button"
                disabled={entries.length === 0}
                onClick={handleExportSrt}
                className="px-2.5 py-1 rounded border border-white/10 bg-[#0B0E14] hover:bg-white/5 disabled:opacity-45 text-[11px] text-slate-200 flex items-center gap-1 whitespace-nowrap"
              >
                <Download className="w-3 h-3" />
                <span>.SRT</span>
              </button>
              <button
                type="button"
                disabled={entries.length === 0}
                onClick={handleSendToStudio}
                className="px-3 py-1 rounded bg-sky-500 hover:bg-sky-400 disabled:opacity-45 text-slate-950 text-[11px] font-semibold flex items-center gap-1 whitespace-nowrap"
              >
                <Send className="w-3 h-3" />
                <span>បញ្ជូនចូល Studio ({entries.length})</span>
              </button>
            </div>
          </div>

          <div className="min-h-[112px] rounded-lg bg-[#0B0E14] border border-white/10 p-3 text-sm text-white leading-relaxed whitespace-pre-wrap">
            {aggregated.fullKhmer ? (
              aggregated.fullKhmer
            ) : (
              <span className="text-xs text-slate-500">
                អត្ថបទបកប្រែភាសាខ្មែរពេញលេញ (ដោយរក្សាគ្រប់ពាក្យទាំងអស់) នឹងបង្ហាញនៅទីនេះដោយស្វ័យប្រវត្តិពេលលោកអ្នកនិយាយ ផ្ទុកឯកសារ ឬចុចបកប្រែ...
              </span>
            )}
          </div>

          {/* Segmented Source Words Strip */}
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span>បំបែកពាក្យដើមគ្រប់ពាក្យ ({aggregated.allSegmentedWords.length} ពាក្យ)</span>
              {aggregated.detectedCode !== "auto" && (
                <span className="font-mono-tabular text-amber-300">
                  {aggregated.detectedLabel} · {aggregated.detectedCode.toUpperCase()}
                </span>
              )}
            </div>
            <div className="min-h-[42px] max-h-28 overflow-y-auto rounded-lg bg-[#0B0E14] border border-white/10 p-2 flex flex-wrap gap-1.5">
              {aggregated.allSegmentedWords.length === 0 ? (
                <span className="text-[11px] text-slate-500 px-1">
                  ពាក្យនីមួយៗដែលត្រូវបានបំបែកចេញពីសំឡេង ឬអត្ថបទនឹងបង្ហាញដាច់ពីគ្នានៅទីនេះ។
                </span>
              ) : (
                aggregated.allSegmentedWords.map((word, idx) => (
                  <span
                    key={`${word}_${idx}`}
                    className="px-2 py-0.5 rounded bg-white/5 border border-white/10 text-xs text-slate-200 font-medium"
                  >
                    {word}
                  </span>
                ))
              )}
            </div>
          </div>

          {/* Complete 1:1 Word-by-Word Khmer Translation Alignment Grid */}
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span>
                បកប្រែពីមួយពាក្យទៅមួយពាក្យ (១:១ · {aggregated.allWordPairs.length} គូពាក្យ មិនកាត់ពាក្យចោល)
              </span>
              <button
                type="button"
                disabled={aggregated.allWordPairs.length === 0}
                onClick={() =>
                  void handleCopyText(
                    "pairs",
                    aggregated.allWordPairs.map((p) => `${p.src} → ${p.km}`).join("\n")
                  )
                }
                className="text-sky-300 hover:text-sky-200 disabled:opacity-40 flex items-center gap-1"
              >
                {copiedId === "pairs" ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                <span>ចម្លងគូពាក្យ</span>
              </button>
            </div>
            <div className="min-h-[68px] max-h-48 overflow-y-auto rounded-lg bg-[#0B0E14] border border-white/10 p-2.5 flex flex-wrap gap-2">
              {aggregated.allWordPairs.length === 0 ? (
                <span className="text-[11px] text-slate-500">
                  គូពាក្យបកប្រែ ១:១ (ពាក្យដើម → ពាក្យខ្មែរ) នឹងបង្ហាញនៅទីនេះដោយមិនលុបឬកាត់ពាក្យណាមួយចោលឡើយ។
                </span>
              ) : (
                aggregated.allWordPairs.map((pair, idx) => (
                  <div
                    key={`${pair.src}_${idx}`}
                    className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md bg-[#121722] border border-white/10 text-xs"
                  >
                    <span className="text-slate-300 font-medium">{pair.src}</span>
                    <ArrowRight className="w-3 h-3 text-slate-500 shrink-0" />
                    <span className="text-amber-300 font-semibold">{pair.km}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>
      </div>

      {/* Detailed Phrase-by-Phrase Breakdown Table */}
      <section className="bg-[#121722] border border-white/10 rounded-xl overflow-hidden">
        <div className="px-4 py-3 border-b border-white/10 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-slate-200">
            តារាងលម្អិតតាមឃ្លានីមួយៗ ({entries.length} ឃ្លា)
          </h3>
          <span className="text-[11px] text-slate-400">
            បង្ហាញពេលវេលា ភាសាដើម ពាក្យបំបែក និងអត្ថន័យខ្មែរពេញលេញ ១:១
          </span>
        </div>

        {entries.length === 0 ? (
          <div className="py-10 px-4 text-center space-y-2">
            <p className="text-xs text-slate-400">
              មិនទាន់មានទិន្នន័យសំឡេង ឬអត្ថបទនៅឡើយទេ។ ចុច «ភ្ជាប់ Google Voice Typing ផ្ទាល់» ឬ «ផ្ទុកឯកសារសំឡេង / វីដេអូ» ដើម្បីចាប់ផ្តើម។
            </p>
            <div>
              <button
                type="button"
                onClick={() => void startGoogleVoiceTyping()}
                className="px-4 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-xs font-semibold inline-flex items-center gap-1.5"
              >
                <Mic className="w-3.5 h-3.5" />
                <span>ចាប់ផ្តើមស្តាប់សំឡេងឥឡូវនេះ</span>
              </button>
            </div>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-white/10 bg-[#0F141E] text-[11px] font-medium text-slate-400">
                  <th className="py-2.5 px-3 w-10">#</th>
                  <th className="py-2.5 px-3 w-36">ពេលវេលា & ភាសា</th>
                  <th className="py-2.5 px-3 min-w-[220px]">អត្ថបទដើម & បំបែកពាក្យ</th>
                  <th className="py-2.5 px-3 min-w-[280px]">បកប្រែជាខ្មែរពេញលេញ (មិនកាត់ពាក្យ)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 text-xs">
                {entries.map((entry, idx) => (
                  <tr key={entry.id} className="hover:bg-white/[0.02] align-top">
                    <td className="py-3 px-3 font-mono-tabular text-slate-500">{idx + 1}</td>
                    <td className="py-3 px-3 space-y-1">
                      <div className="font-mono-tabular text-amber-300">
                        {formatTimecode(entry.startSec)}–{formatTimecode(entry.endSec)}
                      </div>
                      <div className="text-[11px] text-sky-300 font-medium">
                        {entry.detectedLanguageLabel} ({Math.round(entry.languageConfidence * 100)}%)
                      </div>
                      <div className="text-[10px] text-slate-500">
                        {entry.source === "google-docs-voice"
                          ? "Google Voice Typing"
                          : entry.source === "whisper-mic"
                          ? "Whisper Mic"
                          : entry.source === "whisper-file"
                          ? "Audio/Video File"
                          : "Google Docs Paste"}
                      </div>
                    </td>
                    <td className="py-3 px-3 space-y-2">
                      <div className="text-slate-100 leading-relaxed">{entry.originalText}</div>
                      {entry.segmentedWords.length > 0 && (
                        <div className="flex flex-wrap gap-1">
                          {entry.segmentedWords.map((w, wIdx) => (
                            <span
                              key={`${entry.id}_w_${wIdx}`}
                              className="px-1.5 py-0.5 rounded bg-white/5 border border-white/10 text-[10.5px] text-slate-300"
                            >
                              {w}
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td className="py-3 px-3 space-y-2">
                      {entry.isTranslating ? (
                        <div className="flex items-center gap-1.5 text-amber-300">
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          <span>កំពុងបកប្រែពីមួយពាក្យទៅមួយពាក្យ...</span>
                        </div>
                      ) : (
                        <>
                          <div className="text-white leading-relaxed font-medium">
                            {entry.khmerText}
                          </div>
                          {entry.wordPairs.length > 0 && (
                            <div className="flex flex-wrap gap-1.5">
                              {entry.wordPairs.map((wp, pIdx) => (
                                <span
                                  key={`${entry.id}_wp_${pIdx}`}
                                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#0B0E14] border border-white/10 text-[10.5px]"
                                >
                                  <span className="text-slate-400">{wp.src}</span>
                                  <span className="text-slate-600">→</span>
                                  <span className="text-amber-300">{wp.km}</span>
                                </span>
                              ))}
                            </div>
                          )}
                        </>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
