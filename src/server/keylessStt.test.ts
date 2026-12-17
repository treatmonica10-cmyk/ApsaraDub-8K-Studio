import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  OPENAI_WHISPER_SPECS,
  WHISPER_INTRA_THREADS,
  analyzeWavWindowAcoustics,
  clusterSpeakersFromWindows,
  decodeMediaBufferTo16kPcm,
  detectVadWindows,
  enforceNonOverlappingSttSegments,
  getCachedWhisperDtypes,
  getKeylessWhisperStatus,
  groupTurnsIntoInferenceSpans,
  inferAcousticSpeakerTraits,
  isMissingOnnxFileError,
  mergeConsecutiveSttSegments,
  normalizeFaithfulKhmerTranslation,
  refinePhraseSpeakersWithWavAcoustics,
  resolveExactFaithfulKhmer,
  resolveWhisperCandidateOrder,
  resolveWhisperDtypeFallbacks,
  splitTextByWordsLimit,
  type RawVadWindow,
} from "./keylessStt";

function synthesizeHarmonicTone(
  f0Hz: number,
  durationSec: number,
  sampleRate = 16000,
  amp = 0.25
): Float32Array {
  const n = Math.floor(durationSec * sampleRate);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    // Fundamental + 2nd + 3rd harmonic so autocorrelation & lowBandRatio behave naturally
    const env = Math.min(1, Math.min(i / 400, (n - i) / 400));
    out[i] =
      amp *
      env *
      (0.65 * Math.sin(2 * Math.PI * f0Hz * t) +
        0.25 * Math.sin(2 * Math.PI * f0Hz * 2 * t) +
        0.1 * Math.sin(2 * Math.PI * f0Hz * 3 * t));
  }
  return out;
}

function concatAudioParts(parts: Float32Array[]): Float32Array {
  const total = parts.reduce((s, p) => s + p.length, 0);
  const merged = new Float32Array(total);
  let off = 0;
  for (const p of parts) {
    merged.set(p, off);
    off += p.length;
  }
  return merged;
}

test("detectVadWindows separates rapid male -> female turns across 0.36s pause and continuous pitch jump", () => {
  const rate = 16000;
  // Rapid turn test: Male 115Hz (1.4s) -> 0.36s silence -> Female 220Hz (1.4s)
  const audio = concatAudioParts([
    synthesizeHarmonicTone(115, 1.4, rate),
    new Float32Array(Math.floor(0.36 * rate)),
    synthesizeHarmonicTone(220, 1.4, rate),
  ]);
  const windows = detectVadWindows(audio, rate);
  assert.equal(windows.length, 2, `Expected 2 distinct speaker windows, got ${windows.length}`);
  assert.ok(windows[0].medianPitchHz > 95 && windows[0].medianPitchHz < 135);
  assert.ok(windows[1].medianPitchHz > 195 && windows[1].medianPitchHz < 245);

  const clustered = clusterSpeakersFromWindows(windows, true, false);
  assert.equal(clustered.speakers.length, 2);
  assert.equal(clustered.assignments[0].gender, "male");
  assert.equal(clustered.assignments[1].gender, "female");
});

test("clusterSpeakersFromWindows keeps expressive same-speaker lines together and separates male/female", () => {
  const windows: RawVadWindow[] = [
    { startSec: 0, endSec: 2, rms: 0.2, medianPitchHz: 112, zcr: 0.03, lowBandRatio: 0.8 },
    { startSec: 2.5, endSec: 4.5, rms: 0.2, medianPitchHz: 222, zcr: 0.09, lowBandRatio: 0.45 },
    { startSec: 5.0, endSec: 7.0, rms: 0.2, medianPitchHz: 124, zcr: 0.034, lowBandRatio: 0.78 },
  ];
  const { assignments, speakers } = clusterSpeakersFromWindows(windows, true, false);
  assert.equal(speakers.length, 2);
  assert.equal(assignments[0].id, assignments[2].id);
  assert.notEqual(assignments[0].id, assignments[1].id);
  assert.equal(assignments[0].gender, "male");
  assert.equal(assignments[1].gender, "female");
});

test("splitTextByWordsLimit splits Khmer, Chinese, and English without breaking words or clusters", () => {
  const mixed =
    "សួស្តីព្រះអង្គ។ ថ្ងៃនេះមានព័ត៌មានសំខាន់ណាស់ស្តីពីកិច្ចការរាជការប្រចាំខែដែលត្រូវរាយការណ៍ភ្លាម។";
  const parts = splitTextByWordsLimit(mixed, 0, 8, 8);
  assert.ok(parts.length >= 2);
  assert.equal(parts[0].text, "សួស្តីព្រះអង្គ។");
  for (const p of parts) {
    assert.ok(!/^[\u17B6-\u17D3\u17DD]/.test(p.text), `Broken Khmer cluster: ${p.text}`);
    assert.ok(p.endSec > p.startSec);
  }

  const en = "Remember every single important decision we discussed yesterday morning.";
  const enParts = splitTextByWordsLimit(en, 0, 6, 4);
  assert.ok(enParts.length >= 2);
  const rejoined = enParts.map((p) => p.text).join(" ");
  assert.ok(rejoined.includes("Remember"));
  assert.ok(rejoined.includes("yesterday"));
  assert.ok(rejoined.includes("morning."));
});

test("inferAcousticSpeakerTraits and clusterSpeakersFromWindows classify male/female/senior/child accurately", () => {
  const windows: RawVadWindow[] = [
    // Elderly man: low pitch + jitter/slow cadence
    {
      startSec: 0,
      endSec: 2,
      rms: 0.18,
      medianPitchHz: 94,
      zcr: 0.028,
      lowBandRatio: 0.84,
      spectralCentroidHz: 290,
      pitchJitterRatio: 0.062,
      speechCadence: 4.8,
    },
    // Elderly woman: lower pitch ~156 Hz with tremor/slow cadence and lighter lowBand (must NOT misclassify as adult man)
    {
      startSec: 2.3,
      endSec: 4.3,
      rms: 0.16,
      medianPitchHz: 156,
      zcr: 0.082,
      lowBandRatio: 0.56,
      spectralCentroidHz: 460,
      pitchJitterRatio: 0.064,
      speechCadence: 5.1,
    },
    // Young boy: high pitch ~260 Hz with slightly warmer lowBand and lower centroid than child girl
    {
      startSec: 4.6,
      endSec: 6.2,
      rms: 0.2,
      medianPitchHz: 260,
      zcr: 0.088,
      lowBandRatio: 0.58,
      spectralCentroidHz: 495,
      pitchJitterRatio: 0.015,
      speechCadence: 7.4,
    },
    // Young girl: high pitch ~305 Hz + bright spectral centroid
    {
      startSec: 6.5,
      endSec: 8.1,
      rms: 0.21,
      medianPitchHz: 305,
      zcr: 0.125,
      lowBandRatio: 0.36,
      spectralCentroidHz: 670,
      pitchJitterRatio: 0.014,
      speechCadence: 7.9,
    },
  ];

  const t0 = inferAcousticSpeakerTraits(windows[0]);
  const t1 = inferAcousticSpeakerTraits(windows[1]);
  const t2 = inferAcousticSpeakerTraits(windows[2]);
  const t3 = inferAcousticSpeakerTraits(windows[3]);

  assert.equal(t0.gender, "male");
  assert.equal(t0.ageGroup, "senior");
  assert.equal(t1.gender, "female");
  assert.equal(t1.ageGroup, "senior");
  assert.equal(t2.gender, "male");
  assert.equal(t2.ageGroup, "child");
  assert.equal(t3.gender, "female");
  assert.equal(t3.ageGroup, "child");

  const clustered = clusterSpeakersFromWindows(windows, true, false);
  assert.equal(clustered.speakers.length, 4);
  assert.equal(clustered.speakers[0].name, "លោកតា ១");
  assert.equal(clustered.speakers[1].name, "លោកយាយ ១");
  assert.equal(clustered.speakers[2].name, "ក្មេងប្រុស ១");
  assert.equal(clustered.speakers[3].name, "ក្មេងស្រី ១");
});

test("analyzeWavWindowAcoustics decodes PCM WAV buffers and classifies pitch/age traits", () => {
  const rate = 16000;
  const pcm = synthesizeHarmonicTone(295, 1.2, rate, 0.3);
  const dataBytes = pcm.length * 2;
  const wav = Buffer.alloc(44 + dataBytes);
  wav.write("RIFF", 0, "ascii");
  wav.writeUInt32LE(36 + dataBytes, 4);
  wav.write("WAVE", 8, "ascii");
  wav.write("fmt ", 12, "ascii");
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20); // PCM
  wav.writeUInt16LE(1, 22); // Mono
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36, "ascii");
  wav.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < pcm.length; i++) {
    wav.writeInt16LE(Math.max(-32767, Math.min(32767, Math.round(pcm[i] * 32767))), 44 + i * 2);
  }

  const res = analyzeWavWindowAcoustics(wav, 0, 1.2);
  assert.ok(res);
  assert.equal(res!.ageGroup, "child");
  assert.ok(res!.medianPitchHz > 275 && res!.medianPitchHz < 315);
});

test("refinePhraseSpeakersWithWavAcoustics splits mislabeled sub-phrases across male and female voices", () => {
  const rate = 16000;
  const pcm = concatAudioParts([
    synthesizeHarmonicTone(112, 1.3, rate, 0.28),
    new Float32Array(Math.floor(0.2 * rate)),
    synthesizeHarmonicTone(235, 1.3, rate, 0.28),
  ]);
  const dataBytes = pcm.length * 2;
  const wav = Buffer.alloc(44 + dataBytes);
  wav.write("RIFF", 0, "ascii");
  wav.writeUInt32LE(36 + dataBytes, 4);
  wav.write("WAVE", 8, "ascii");
  wav.write("fmt ", 12, "ascii");
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36, "ascii");
  wav.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < pcm.length; i++) {
    wav.writeInt16LE(Math.max(-32767, Math.min(32767, Math.round(pcm[i] * 32767))), 44 + i * 2);
  }

  // Simulate an STT pass that mistakenly assigned both phrases to the same S1 speaker
  const refined = refinePhraseSpeakersWithWavAcoustics(wav, [
    {
      startSec: 0,
      endSec: 1.25,
      speakerId: "S1",
      speakerLabel: "តួប្រុស ១",
      gender: "male",
      ageGroup: "adult",
    },
    {
      startSec: 1.5,
      endSec: 2.75,
      speakerId: "S1",
      speakerLabel: "តួប្រុស ១",
      gender: "male",
      ageGroup: "adult",
    },
  ]);

  assert.equal(refined.length, 2);
  assert.notEqual(refined[0].speakerId, refined[1].speakerId);
  assert.equal(refined[0].gender, "male");
  assert.equal(refined[1].gender, "female");
});

test("refinePhraseSpeakersWithWavAcoustics reuses matching existingSpeakers ID and label on diverged voice", () => {
  const rate = 16000;
  const pcm = concatAudioParts([
    synthesizeHarmonicTone(112, 1.3, rate, 0.28),
    new Float32Array(Math.floor(0.2 * rate)),
    synthesizeHarmonicTone(235, 1.3, rate, 0.28),
  ]);
  const dataBytes = pcm.length * 2;
  const wav = Buffer.alloc(44 + dataBytes);
  wav.write("RIFF", 0, "ascii");
  wav.writeUInt32LE(36 + dataBytes, 4);
  wav.write("WAVE", 8, "ascii");
  wav.write("fmt ", 12, "ascii");
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36, "ascii");
  wav.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < pcm.length; i++) {
    wav.writeInt16LE(Math.max(-32767, Math.min(32767, Math.round(pcm[i] * 32767))), 44 + i * 2);
  }

  const refined = refinePhraseSpeakersWithWavAcoustics(
    wav,
    [
      {
        startSec: 0,
        endSec: 1.25,
        speakerId: "S1",
        speakerLabel: "មេទ័ព",
        gender: "male",
        ageGroup: "adult",
      },
      {
        startSec: 1.5,
        endSec: 2.75,
        speakerId: "S1",
        speakerLabel: "មេទ័ព",
        gender: "male",
        ageGroup: "adult",
      },
    ],
    0,
    [
      { speakerId: "S1", speakerLabel: "មេទ័ព", gender: "male", ageGroup: "adult" },
      { speakerId: "S_PRINCESS", speakerLabel: "ព្រះនាង", gender: "female", ageGroup: "adult" },
    ]
  );

  assert.equal(refined.length, 2);
  assert.equal(refined[0].speakerId, "S1");
  assert.equal(refined[1].speakerId, "S_PRINCESS");
  assert.equal(refined[1].speakerLabel, "ព្រះនាង");
  assert.equal(refined[1].gender, "female");
});

test("OPENAI_WHISPER_SPECS maps all 3 public keyless Hugging Face ONNX repos", () => {
  assert.equal(
    OPENAI_WHISPER_SPECS["whisper-large-v3"].repoId,
    "onnx-community/whisper-large-v3-ONNX"
  );
  assert.equal(
    OPENAI_WHISPER_SPECS["whisper-turbo"].repoId,
    "onnx-community/whisper-large-v3-turbo"
  );
  assert.equal(OPENAI_WHISPER_SPECS["whisper-base"].repoId, "Xenova/whisper-base");
});

test("resolveWhisperDtypeFallbacks and isMissingOnnxFileError handle missing decoder_model_merged_q4.onnx cleanly", () => {
  assert.deepEqual(resolveWhisperDtypeFallbacks("q4"), [
    "q4",
    { model: "q4", decoder_model_merged: "q8" },
    "q8",
  ]);
  assert.deepEqual(resolveWhisperDtypeFallbacks("q8"), ["q8"]);
  assert.equal(
    isMissingOnnxFileError(
      new Error(
        'Could not locate file: "https://huggingface.co/Xenova/whisper-large-v3/resolve/main/onnx/decoder_model_merged_q4.onnx".'
      )
    ),
    true
  );
  assert.equal(isMissingOnnxFileError(new Error("Out of memory")), false);
});

test("getCachedWhisperDtypes recognizes both _q4.onnx and _quantized.onnx (q8) pairs", () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), "whisper-cache-test-"));
  try {
    const repo = "onnx-community/whisper-large-v3-ONNX";
    const onnxDir = path.join(tmpCache, ...repo.split("/"), "onnx");
    fs.mkdirSync(onnxDir, { recursive: true });
    // Partial q4 (encoder only, missing decoder_model_merged_q4) must not mark q4 complete
    fs.writeFileSync(path.join(onnxDir, "encoder_model_q4.onnx"), "");
    assert.equal(getCachedWhisperDtypes(repo, tmpCache).has("q4"), false);

    // Complete q8 (_quantized.onnx) and q4 pairs
    fs.writeFileSync(path.join(onnxDir, "decoder_model_merged_q4.onnx"), "");
    fs.writeFileSync(path.join(onnxDir, "encoder_model_quantized.onnx"), "");
    fs.writeFileSync(path.join(onnxDir, "decoder_model_merged_quantized.onnx"), "");
    const dtypes = getCachedWhisperDtypes(repo, tmpCache);
    assert.equal(dtypes.has("q4"), true);
    assert.equal(dtypes.has("q8"), true);
  } finally {
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test("resolveWhisperCandidateOrder cascades explicit tiers and adapts auto to RAM/disk", () => {
  const highCap = { freeRamMb: 4200, totalRamMb: 8192, freeDiskMb: 5000 };
  const mediumCap = { freeRamMb: 1900, totalRamMb: 3800, freeDiskMb: 3200 };
  const tightCap = { freeRamMb: 450, totalRamMb: 2048, freeDiskMb: 500 };

  const explicitLarge = resolveWhisperCandidateOrder({
    whisperModel: "whisper-large-v3",
    capacity: highCap,
    cachedRepos: new Set(),
  });
  assert.deepEqual(
    explicitLarge.map((c) => c.tier),
    ["whisper-large-v3", "whisper-turbo", "whisper-base"]
  );
  assert.equal(explicitLarge[0].dtype, "q8");

  const explicitTurbo = resolveWhisperCandidateOrder({
    whisperModel: "whisper-turbo",
    capacity: mediumCap,
    cachedRepos: new Set(),
  });
  assert.deepEqual(
    explicitTurbo.map((c) => c.tier),
    ["whisper-turbo", "whisper-base"]
  );
  assert.equal(explicitTurbo[0].dtype, "q4");

  const autoBalancedMedium = resolveWhisperCandidateOrder({
    whisperModel: "auto",
    modelMode: "balanced",
    capacity: mediumCap,
    cachedRepos: new Set(),
  });
  assert.deepEqual(
    autoBalancedMedium.map((c) => c.tier),
    ["whisper-turbo", "whisper-base"]
  );

  const autoAccurateHigh = resolveWhisperCandidateOrder({
    whisperModel: "auto",
    modelMode: "accurate",
    capacity: highCap,
    cachedRepos: new Set(),
  });
  assert.deepEqual(
    autoAccurateHigh.map((c) => c.tier),
    ["whisper-large-v3", "whisper-turbo", "whisper-base"]
  );

  const autoTight = resolveWhisperCandidateOrder({
    whisperModel: "auto",
    modelMode: "accurate",
    capacity: tightCap,
    cachedRepos: new Set(),
  });
  assert.deepEqual(
    autoTight.map((c) => c.tier),
    ["whisper-base"]
  );
});

test("getKeylessWhisperStatus reports requiresApiKey=false, multi-core threads, and all 3 Whisper models", () => {
  const status = getKeylessWhisperStatus();
  assert.equal(status.requiresApiKey, false);
  assert.equal(status.turboOptimized, true);
  assert.ok(status.threads >= 2 && status.threads === WHISPER_INTRA_THREADS);
  assert.deepEqual(
    status.models.map((m) => m.tier),
    ["whisper-large-v3", "whisper-turbo", "whisper-base"]
  );
});

test("resolveWhisperCandidateOrder selects fastest q4 quantization in fast mode across large-v3 and turbo", () => {
  const highCap = { freeRamMb: 4200, totalRamMb: 8192, freeDiskMb: 5000 };
  const fastLarge = resolveWhisperCandidateOrder({
    whisperModel: "whisper-large-v3",
    modelMode: "fast",
    capacity: highCap,
    cachedRepos: new Set(),
  });
  const fastTurbo = resolveWhisperCandidateOrder({
    whisperModel: "whisper-turbo",
    modelMode: "fast",
    capacity: highCap,
    cachedRepos: new Set(),
  });
  const fastBase = resolveWhisperCandidateOrder({
    whisperModel: "whisper-base",
    modelMode: "fast",
    capacity: highCap,
    cachedRepos: new Set(),
  });
  assert.equal(fastLarge[0].dtype, "q4");
  assert.equal(fastTurbo[0].dtype, "q4");
  assert.equal(fastBase[0].dtype, "q8");
});

test("groupTurnsIntoInferenceSpans batches multiple speaker turns into <=28.5s single-pass spans", () => {
  const spkA = {
    id: "S1",
    name: "តួប្រុស ១",
    color: "#38bdf8",
    gender: "male" as const,
    ageGroup: "adult" as const,
  };
  const spkB = {
    id: "S2",
    name: "តួស្រី ១",
    color: "#f59e0b",
    gender: "female" as const,
    ageGroup: "adult" as const,
  };
  const turns = [
    { startSec: 0.2, endSec: 3.1, spk: spkA },
    { startSec: 3.5, endSec: 7.4, spk: spkB },
    { startSec: 8.0, endSec: 12.6, spk: spkA },
    { startSec: 13.2, endSec: 25.0, spk: spkB },
    { startSec: 26.0, endSec: 33.5, spk: spkA },
  ];
  const spans = groupTurnsIntoInferenceSpans(turns, 28.5);
  assert.equal(spans.length, 2);
  assert.equal(spans[0].turns.length, 4);
  assert.equal(spans[0].startSec, 0.2);
  assert.equal(spans[0].endSec, 25.0);
  assert.equal(spans[1].turns.length, 1);
  assert.equal(spans[1].startSec, 26.0);
});

test("decodeMediaBufferTo16kPcm decodes 16kHz PCM WAV in-memory cleanly without spawning ffmpeg", async () => {
  const rate = 16000;
  const pcm = synthesizeHarmonicTone(180, 1.5, rate, 0.4);
  const dataBytes = pcm.length * 2;
  const wav = Buffer.alloc(44 + dataBytes);
  wav.write("RIFF", 0, "ascii");
  wav.writeUInt32LE(36 + dataBytes, 4);
  wav.write("WAVE", 8, "ascii");
  wav.write("fmt ", 12, "ascii");
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36, "ascii");
  wav.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < pcm.length; i++) {
    wav.writeInt16LE(Math.max(-32767, Math.min(32767, Math.round(pcm[i] * 32767))), 44 + i * 2);
  }

  const decoded = await decodeMediaBufferTo16kPcm(wav, ".wav");
  assert.equal(decoded.durationSec, 1.5);
  assert.equal(decoded.pcm.length, rate * 1.5);
  assert.ok(decoded.waveformPeaks.length >= 40);
});

test("mergeConsecutiveSttSegments consolidates consecutive same-speaker phrases without merging different characters", () => {
  const merged = mergeConsecutiveSttSegments(
    [
      {
        id: "seg_1",
        startSec: 0.4,
        endSec: 4.2,
        speakerId: "S1",
        speakerName: "តួស្រី ១",
        speakerColor: "#f59e0b",
        speakerGender: "female",
        speakerAgeGroup: "adult",
        text: "你今天去哪里了？",
        translatedText: "ថ្ងៃនេះអ្នកទៅណា?",
        wordPairs: [{ src: "今天", km: "ថ្ងៃនេះ" }],
      },
      {
        id: "seg_2",
        startSec: 5.0,
        endSec: 9.8,
        speakerId: "S1",
        speakerName: "តួស្រី ១",
        speakerColor: "#f59e0b",
        speakerGender: "female",
        speakerAgeGroup: "adult",
        text: "我等了你好久。",
        translatedText: "ខ្ញុំចាំអ្នកយូរណាស់ហើយ។",
        wordPairs: [{ src: "等", km: "ចាំ" }],
      },
      {
        id: "seg_3",
        startSec: 10.4,
        endSec: 14.0,
        speakerId: "S2",
        speakerName: "តួប្រុស ១",
        speakerColor: "#38bdf8",
        speakerGender: "male",
        speakerAgeGroup: "adult",
        text: "抱歉，路上有事耽搁了。",
        translatedText: "សុំទោស មានរឿងរវល់តាមផ្លូវ។",
      },
    ],
    { maxGapSec: 3.5 }
  );

  assert.equal(merged.length, 2);
  assert.equal(merged[0].startSec, 0.4);
  assert.equal(merged[0].endSec, 9.8);
  assert.equal(merged[0].text, "你今天去哪里了？我等了你好久。");
  assert.equal(merged[0].translatedText, "ថ្ងៃនេះអ្នកទៅណា? ខ្ញុំចាំអ្នកយូរណាស់ហើយ។");
  assert.equal(merged[0].wordPairs?.length, 2);
  assert.equal(merged[1].speakerId, "S2");
});

test("detectVadWindows with longPhraseMode keeps same-speaker continuous speech together across 0.8s pause", () => {
  const rate = 16000;
  const pcm = concatAudioParts([
    synthesizeHarmonicTone(120, 1.5, rate, 0.25),
    new Float32Array(Math.floor(0.8 * rate)),
    synthesizeHarmonicTone(122, 1.5, rate, 0.25),
  ]);
  const windows = detectVadWindows(pcm, rate, { longPhraseMode: true });
  assert.equal(windows.length, 1);
  assert.ok(windows[0].endSec - windows[0].startSec >= 3.3);
});

test("resolveExactFaithfulKhmer and normalizeFaithfulKhmerTranslation preserve exact meaning without padding words", () => {
  assert.equal(resolveExactFaithfulKhmer("是的"), "បាទ");
  assert.equal(resolveExactFaithfulKhmer("是的。"), "បាទ");
  assert.equal(resolveExactFaithfulKhmer("我"), "ខ្ញុំ");
  assert.equal(resolveExactFaithfulKhmer("你"), "អ្នក");
  assert.equal(resolveExactFaithfulKhmer("不是"), "មិនមែនទេ");
  assert.equal(resolveExactFaithfulKhmer("好的"), "បាទ");
  assert.equal(normalizeFaithfulKhmerTranslation("是的", "បាទ/ចាស ត្រូវហើយ។", "km"), "បាទ");
  assert.equal(normalizeFaithfulKhmerTranslation("我", "ខ្ញុំបាទ។", "km"), "ខ្ញុំ");
  assert.equal(
    normalizeFaithfulKhmerTranslation("我不知道", "ខ្ញុំបាទមិនដឹងទេ។", "km"),
    "ខ្ញុំមិនដឹងទេ"
  );
  assert.equal(
    normalizeFaithfulKhmerTranslation("好的", "បាទ / ចាស។", "km"),
    "បាទ"
  );
});

test("splitTextByWordsLimit and enforceNonOverlappingSttSegments produce strictly non-overlapping chunks", () => {
  const shortSplit = splitTextByWordsLimit("是的。我来了！你去哪里？真的吗？", 0, 1.0, 2);
  assert.equal(shortSplit.length, 4);
  for (let i = 1; i < shortSplit.length; i++) {
    assert.ok(
      shortSplit[i].startSec >= shortSplit[i - 1].endSec + 0.039,
      `Chunk ${i} overlapped: ${shortSplit[i].startSec} < ${shortSplit[i - 1].endSec}`
    );
  }

  const fixed = enforceNonOverlappingSttSegments(
    [
      { startSec: 1.0, endSec: 2.5, text: "A" },
      { startSec: 1.4, endSec: 2.2, text: "B" },
      { startSec: 2.0, endSec: 2.3, text: "C" },
    ],
    0.06,
    0.35
  );
  assert.equal(fixed.length, 3);
  assert.equal(fixed[0].startSec, 1.0);
  assert.equal(fixed[0].endSec, 2.5);
  assert.ok(fixed[1].startSec >= 2.56);
  assert.ok(fixed[2].startSec >= fixed[1].endSec + 0.06);
});

