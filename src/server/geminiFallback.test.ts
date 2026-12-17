import assert from "node:assert/strict";
import test from "node:test";
import {
  executeWithModelAndKeylessFallback,
  extractQuotaModelName,
  GEMINI_FLASH_LITE_MODEL,
  GEMINI_FLASH_LITE_TTS_MODEL,
  GEMINI_FLASH_TTS_MODEL,
  GEMINI_HYDROGEN_MODEL,
  isAuthKeyError,
  isDailyQuotaError,
  isMissingGeminiKeyError,
  isProjectTierUnavailableError,
  isQuotaOrUnavailableError,
  ModelQuotaTracker,
  resolveGeminiTtsModelOrder,
  resolveStudioFileModelRoute,
  shouldFallbackFromGeminiTtsError,
} from "./geminiFallback.ts";
import {
  getListenEngineFamily,
  isGoogleVoiceTypingProfile,
  isPureGeminiProfile,
  isPureWhisperProfile,
  isSmartAutoProfile,
  PURE_GEMINI_PROFILE_KEYS,
  PURE_WHISPER_PROFILE_KEYS,
  resolveServerAudioEngineRoute,
  shouldAllowKeylessFallbackForProfile,
} from "../utils/listenEngineSeparation.ts";

const SAMPLE_HYDROGEN_429_ERR = new Error(
  JSON.stringify({
    error: {
      code: 429,
      message:
        'You exceeded your current quota, limit: 20, model: gemini-4-hydrogen, GenerateRequestsPerDayPerProjectPerModel-FreeTier',
      status: "RESOURCE_EXHAUSTED",
      details: [
        {
          "@type": "type.googleapis.com/google.rpc.QuotaFailure",
          violations: [
            {
              quotaMetric: "generativelanguage.googleapis.com/generate_content_free_tier_requests",
              quotaId: "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
              quotaDimensions: { model: "gemini-4-hydrogen" },
              quotaValue: "20",
            },
          ],
        },
      ],
    },
  })
);

const SAMPLE_PROJECT_FREE_TIER_403_ERR = new Error(
  JSON.stringify({
    error: {
      code: 403,
      message:
        "The Gemini API free tier is not available for this project. To use the Gemini API, please set up billing to upgrade to the paid tier at https://aistudio.google.com/billing. For more information, see https://ai.google.dev/gemini-api/docs/troubleshooting#project-unavailable.",
      status: "PERMISSION_DENIED",
    },
  })
);

test("detects per-model FreeTier 429 daily quota error and extracts model name", () => {
  assert.equal(isDailyQuotaError(SAMPLE_HYDROGEN_429_ERR), true);
  assert.equal(isQuotaOrUnavailableError(SAMPLE_HYDROGEN_429_ERR), true);
  assert.equal(isAuthKeyError(SAMPLE_HYDROGEN_429_ERR), false);
  assert.equal(extractQuotaModelName(SAMPLE_HYDROGEN_429_ERR), "gemini-4-hydrogen");
});

test("detects 403 project free-tier unavailable as quota/unavailable (not invalid auth) and falls back immediately to Keyless", async () => {
  assert.equal(isProjectTierUnavailableError(SAMPLE_PROJECT_FREE_TIER_403_ERR), true);
  assert.equal(isAuthKeyError(SAMPLE_PROJECT_FREE_TIER_403_ERR), false);
  assert.equal(isQuotaOrUnavailableError(SAMPLE_PROJECT_FREE_TIER_403_ERR), true);

  const tracker = new ModelQuotaTracker(60_000);
  const attempted: string[] = [];

  const outcome = await executeWithModelAndKeylessFallback({
    primaryModel: GEMINI_FLASH_LITE_MODEL,
    backupModel: GEMINI_HYDROGEN_MODEL,
    tracker,
    invokeModel: async (model) => {
      attempted.push(model);
      throw SAMPLE_PROJECT_FREE_TIER_403_ERR;
    },
    runKeylessFallback: async () => ({ ok: true, model: "keyless-translate" }),
  });

  // Should NOT waste a second doomed call to backupModel when free tier isn't enabled for project
  assert.deepEqual(attempted, [GEMINI_FLASH_LITE_MODEL]);
  assert.equal(outcome.usedKeylessFallback, true);
  assert.equal(outcome.result.model, "keyless-translate");
  assert.equal(tracker.isCoolingDown(GEMINI_FLASH_LITE_MODEL), true);
  assert.equal(tracker.isCoolingDown(GEMINI_HYDROGEN_MODEL), true);

  // Subsequent call should bypass Gemini immediately
  attempted.length = 0;
  const second = await executeWithModelAndKeylessFallback({
    primaryModel: GEMINI_HYDROGEN_MODEL,
    backupModel: GEMINI_FLASH_LITE_MODEL,
    tracker,
    invokeModel: async (model) => {
      attempted.push(model);
      throw SAMPLE_PROJECT_FREE_TIER_403_ERR;
    },
    runKeylessFallback: async () => ({ ok: true, model: "keyless-instant" }),
  });
  assert.deepEqual(attempted, []);
  assert.equal(second.usedKeylessFallback, true);
  assert.equal(second.result.model, "keyless-instant");
});

test("resolveStudioFileModelRoute uses gemini-3.5-flash-lite by default and swaps when primary is cooling down", () => {
  const tracker = new ModelQuotaTracker(60_000);
  const now = 1_000_000;

  const defaultRoute = resolveStudioFileModelRoute({
    modelProfileRaw: "smart_auto",
    speedModeRaw: "lightning",
    tracker,
    nowMs: now,
  });
  assert.equal(defaultRoute.primaryModel, GEMINI_FLASH_LITE_MODEL);
  assert.equal(defaultRoute.backupModel, GEMINI_HYDROGEN_MODEL);
  assert.equal(defaultRoute.allGeminiModelsCoolingDown, false);

  const hydrogenRoute = resolveStudioFileModelRoute({
    modelProfileRaw: "gemini_4_live",
    speedModeRaw: "lightning",
    tracker,
    nowMs: now,
  });
  assert.equal(hydrogenRoute.primaryModel, GEMINI_HYDROGEN_MODEL);
  assert.equal(hydrogenRoute.backupModel, GEMINI_FLASH_LITE_MODEL);

  tracker.markDailyQuotaExhausted(GEMINI_HYDROGEN_MODEL, SAMPLE_HYDROGEN_429_ERR, now);
  const cooledHydrogenRoute = resolveStudioFileModelRoute({
    modelProfileRaw: "gemini_4_live",
    speedModeRaw: "lightning",
    tracker,
    nowMs: now + 5_000,
  });
  assert.equal(cooledHydrogenRoute.primaryModel, GEMINI_FLASH_LITE_MODEL);
  assert.equal(cooledHydrogenRoute.backupModel, GEMINI_HYDROGEN_MODEL);
  assert.equal(cooledHydrogenRoute.allGeminiModelsCoolingDown, false);

  tracker.markDailyQuotaExhausted(GEMINI_FLASH_LITE_MODEL, new Error("429 PerDay"), now + 5_000);
  const allCooled = resolveStudioFileModelRoute({
    modelProfileRaw: "smart_auto",
    speedModeRaw: "lightning",
    tracker,
    nowMs: now + 10_000,
  });
  assert.equal(allCooled.allGeminiModelsCoolingDown, true);
});

test("executeWithModelAndKeylessFallback switches from gemini-4-hydrogen 429 daily quota to gemini-3.5-flash-lite", async () => {
  const tracker = new ModelQuotaTracker(60_000);
  const attempted: string[] = [];

  const outcome = await executeWithModelAndKeylessFallback({
    primaryModel: GEMINI_HYDROGEN_MODEL,
    backupModel: GEMINI_FLASH_LITE_MODEL,
    tracker,
    invokeModel: async (model) => {
      attempted.push(model);
      if (model === GEMINI_HYDROGEN_MODEL) {
        throw SAMPLE_HYDROGEN_429_ERR;
      }
      return { ok: true, model };
    },
    runKeylessFallback: async () => ({ ok: false, model: "keyless" }),
  });

  assert.deepEqual(attempted, [GEMINI_HYDROGEN_MODEL, GEMINI_FLASH_LITE_MODEL]);
  assert.equal(outcome.modelUsed, GEMINI_FLASH_LITE_MODEL);
  assert.equal(outcome.usedKeylessFallback, false);
  assert.equal(tracker.isCoolingDown(GEMINI_HYDROGEN_MODEL), true);
  assert.equal(tracker.isCoolingDown(GEMINI_FLASH_LITE_MODEL), false);
});

test("executeWithModelAndKeylessFallback falls back seamlessly to Keyless when all Gemini models exhaust 429 quota", async () => {
  const tracker = new ModelQuotaTracker(60_000);
  const attempted: string[] = [];

  const outcome = await executeWithModelAndKeylessFallback({
    primaryModel: GEMINI_HYDROGEN_MODEL,
    backupModel: GEMINI_FLASH_LITE_MODEL,
    tracker,
    invokeModel: async (model) => {
      attempted.push(model);
      throw SAMPLE_HYDROGEN_429_ERR;
    },
    runKeylessFallback: async () => ({ ok: true, model: "keyless-whisper" }),
  });

  assert.deepEqual(attempted, [GEMINI_HYDROGEN_MODEL, GEMINI_FLASH_LITE_MODEL]);
  assert.equal(outcome.usedKeylessFallback, true);
  assert.equal(outcome.result.model, "keyless-whisper");
  assert.equal(tracker.isCoolingDown(GEMINI_FLASH_LITE_MODEL), true);

  // Subsequent request immediately skips cooled Gemini models and uses Keyless directly
  attempted.length = 0;
  const secondOutcome = await executeWithModelAndKeylessFallback({
    primaryModel: GEMINI_HYDROGEN_MODEL,
    backupModel: GEMINI_FLASH_LITE_MODEL,
    tracker,
    invokeModel: async (model) => {
      attempted.push(model);
      throw SAMPLE_HYDROGEN_429_ERR;
    },
    runKeylessFallback: async () => ({ ok: true, model: "keyless-whisper-fast" }),
  });

  assert.deepEqual(attempted, []);
  assert.equal(secondOutcome.usedKeylessFallback, true);
  assert.equal(secondOutcome.result.model, "keyless-whisper-fast");
});

test("executeWithModelAndKeylessFallback propagates auth errors without hiding invalid API keys", async () => {
  const tracker = new ModelQuotaTracker(60_000);
  await assert.rejects(
    () =>
      executeWithModelAndKeylessFallback({
        primaryModel: GEMINI_HYDROGEN_MODEL,
        backupModel: GEMINI_FLASH_LITE_MODEL,
        tracker,
        invokeModel: async () => {
          throw new Error("403 API_KEY_INVALID");
        },
        runKeylessFallback: async () => ({ ok: true }),
      }),
    /API_KEY_INVALID/
  );
});

test("resolveStudioFileModelRoute supports Gemini 2.5 Flash Native Audio Dialog and Gemini Robotics ER 2 Preview", () => {
  const nativeAudioRoute = resolveStudioFileModelRoute({
    modelProfileRaw: "gemini_2_5_flash_native_audio",
    speedModeRaw: "lightning",
  });
  assert.equal(nativeAudioRoute.primaryModel, GEMINI_HYDROGEN_MODEL);
  assert.equal(nativeAudioRoute.backupModel, GEMINI_FLASH_LITE_MODEL);

  const roboticsRoute = resolveStudioFileModelRoute({
    modelProfileRaw: "gemini_robotics_er_2_preview",
    speedModeRaw: "lightning",
  });
  assert.equal(roboticsRoute.primaryModel, GEMINI_HYDROGEN_MODEL);
  assert.equal(roboticsRoute.backupModel, GEMINI_FLASH_LITE_MODEL);
});

test("resolveGeminiTtsModelOrder pairs all 9 Gemini Live generations with Gemini TTS models and honors explicit model choice", () => {
  const liveFlashProfiles = [
    "gemini_4_live",
    "gemini_4_live_translate",
    "gemini_3_8_live",
    "gemini_3_8_live_thinking",
    "gemini_2_5_flash_native_audio",
    "gemini_robotics_er_2_preview",
  ];
  for (const prof of liveFlashProfiles) {
    const resolved = resolveGeminiTtsModelOrder({
      geminiTtsModelRaw: "auto",
      listenModelProfileRaw: prof,
    });
    assert.equal(resolved.primaryTtsModel, GEMINI_FLASH_TTS_MODEL);
    assert.equal(resolved.backupTtsModel, GEMINI_FLASH_LITE_TTS_MODEL);
    assert.equal(resolved.linkedLiveProfile, prof);
    assert.ok(resolved.liveStyleHint.length > 0);
  }

  const liveLiteProfiles = [
    "gemini_3_5_transcribe_live",
    "gemini_3_5_live_translate",
    "gemini_3_flash_live",
  ];
  for (const prof of liveLiteProfiles) {
    const resolved = resolveGeminiTtsModelOrder({
      geminiTtsModelRaw: "auto",
      listenModelProfileRaw: prof,
    });
    assert.equal(resolved.primaryTtsModel, GEMINI_FLASH_LITE_TTS_MODEL);
    assert.equal(resolved.backupTtsModel, GEMINI_FLASH_TTS_MODEL);
    assert.equal(resolved.linkedLiveProfile, prof);
  }

  const explicitLite = resolveGeminiTtsModelOrder({
    geminiTtsModelRaw: GEMINI_FLASH_LITE_TTS_MODEL,
    listenModelProfileRaw: "gemini_4_live",
  });
  assert.equal(explicitLite.primaryTtsModel, GEMINI_FLASH_LITE_TTS_MODEL);
  assert.equal(explicitLite.backupTtsModel, GEMINI_FLASH_TTS_MODEL);

  const explicitFlash = resolveGeminiTtsModelOrder({
    geminiTtsModelRaw: GEMINI_FLASH_TTS_MODEL,
    listenModelProfileRaw: "gemini_3_flash_live",
  });
  assert.equal(explicitFlash.primaryTtsModel, GEMINI_FLASH_TTS_MODEL);
  assert.equal(explicitFlash.backupTtsModel, GEMINI_FLASH_LITE_TTS_MODEL);
});

test("shouldFallbackFromGeminiTtsError gracefully catches missing GEMINI_API_KEY, auth/tier errors, and quota errors", () => {
  const missingKeyErr = new Error(
    "មិនទាន់បានកំណត់ GEMINI_API_KEY នៅក្នុង AI Studio ទេ។ (GEMINI_API_KEY is not configured.)"
  );
  assert.equal(isMissingGeminiKeyError(missingKeyErr), true);
  assert.equal(shouldFallbackFromGeminiTtsError(missingKeyErr), true);
  assert.equal(shouldFallbackFromGeminiTtsError(SAMPLE_PROJECT_FREE_TIER_403_ERR), true);
  assert.equal(shouldFallbackFromGeminiTtsError(SAMPLE_HYDROGEN_429_ERR), true);
  assert.equal(shouldFallbackFromGeminiTtsError(new Error("403 API_KEY_INVALID")), true);
  assert.equal(
    shouldFallbackFromGeminiTtsError(new Error("Gemini TTS returned empty audio.")),
    true
  );
});

test("executeWithModelAndKeylessFallback refuses Whisper/Keyless fallback when allowKeylessFallback is false (Pure Gemini mode)", async () => {
  const tracker = new ModelQuotaTracker(60_000);
  let keylessCalled = false;

  await assert.rejects(
    () =>
      executeWithModelAndKeylessFallback({
        primaryModel: GEMINI_HYDROGEN_MODEL,
        backupModel: GEMINI_FLASH_LITE_MODEL,
        tracker,
        allowKeylessFallback: false,
        invokeModel: async () => {
          throw SAMPLE_HYDROGEN_429_ERR;
        },
        runKeylessFallback: async () => {
          keylessCalled = true;
          return { ok: true };
        },
      }),
    /429|RESOURCE_EXHAUSTED/
  );
  assert.equal(keylessCalled, false);

  tracker.markAllModelsCoolingDown([GEMINI_HYDROGEN_MODEL, GEMINI_FLASH_LITE_MODEL]);
  assert.equal(tracker.getBlockReason(), "quota");
  assert.equal(tracker.isProjectUnavailable(), false);
  await assert.rejects(
    () =>
      executeWithModelAndKeylessFallback({
        primaryModel: GEMINI_HYDROGEN_MODEL,
        backupModel: GEMINI_FLASH_LITE_MODEL,
        tracker,
        allowKeylessFallback: false,
        invokeModel: async () => ({ ok: true }),
        runKeylessFallback: async () => {
          keylessCalled = true;
          return { ok: true };
        },
      }),
    /Quota Cooldown.*Gemini សុទ្ធ/
  );
  assert.equal(keylessCalled, false);

  const billingTracker = new ModelQuotaTracker(60_000);
  await assert.rejects(
    () =>
      executeWithModelAndKeylessFallback({
        primaryModel: GEMINI_HYDROGEN_MODEL,
        backupModel: GEMINI_FLASH_LITE_MODEL,
        tracker: billingTracker,
        allowKeylessFallback: false,
        invokeModel: async () => {
          throw SAMPLE_PROJECT_FREE_TIER_403_ERR;
        },
        runKeylessFallback: async () => {
          keylessCalled = true;
          return { ok: true };
        },
      }),
    /free tier is not available|project-unavailable/
  );
  assert.equal(billingTracker.getBlockReason(), "project_unavailable");
  assert.equal(billingTracker.isProjectUnavailable(), true);
  assert.equal(keylessCalled, false);

  await assert.rejects(
    () =>
      executeWithModelAndKeylessFallback({
        primaryModel: GEMINI_HYDROGEN_MODEL,
        backupModel: GEMINI_FLASH_LITE_MODEL,
        tracker: billingTracker,
        allowKeylessFallback: false,
        invokeModel: async () => ({ ok: true }),
        runKeylessFallback: async () => {
          keylessCalled = true;
          return { ok: true };
        },
      }),
    /403:.*Billing/
  );
  assert.equal(keylessCalled, false);
});

test("listenEngineSeparation keeps Pure Gemini, Pure Whisper, Google Voice Typing, and Smart Auto strictly separated", () => {
  for (const key of PURE_GEMINI_PROFILE_KEYS) {
    assert.equal(getListenEngineFamily(key), "gemini");
    assert.equal(isPureGeminiProfile(key), true);
    assert.equal(isPureWhisperProfile(key), false);
    assert.equal(isGoogleVoiceTypingProfile(key), false);
    assert.equal(shouldAllowKeylessFallbackForProfile(key), false);
    assert.equal(
      resolveServerAudioEngineRoute({ profile: key, useKeyless: true, hasGeminiKey: true }),
      "gemini_pure"
    );
    assert.equal(
      resolveServerAudioEngineRoute({
        profile: key,
        hasGeminiKey: false,
        allGeminiModelsCoolingDown: true,
      }),
      "gemini_missing_key_error"
    );
  }

  for (const key of PURE_WHISPER_PROFILE_KEYS) {
    assert.equal(getListenEngineFamily(key), "whisper");
    assert.equal(isPureWhisperProfile(key), true);
    assert.equal(isPureGeminiProfile(key), false);
    assert.equal(shouldAllowKeylessFallbackForProfile(key), false);
    assert.equal(
      resolveServerAudioEngineRoute({ profile: key, hasGeminiKey: true }),
      "whisper_pure"
    );
  }

  assert.equal(getListenEngineFamily("google_docs_voice_typing"), "voice_typing");
  assert.equal(isGoogleVoiceTypingProfile("google_docs_voice_typing"), true);
  assert.equal(isPureWhisperProfile("google_docs_voice_typing"), false);
  assert.equal(
    resolveServerAudioEngineRoute({
      profile: "google_docs_voice_typing",
      hasGeminiKey: true,
    }),
    "voice_typing_unsupported_file"
  );

  assert.equal(getListenEngineFamily("smart_auto"), "auto");
  assert.equal(isSmartAutoProfile("smart_auto"), true);
  assert.equal(shouldAllowKeylessFallbackForProfile("smart_auto"), true);
  assert.equal(
    resolveServerAudioEngineRoute({ profile: "smart_auto", hasGeminiKey: true }),
    "smart_auto_gemini"
  );
  assert.equal(
    resolveServerAudioEngineRoute({ profile: "smart_auto", hasGeminiKey: false }),
    "smart_auto_whisper"
  );
});
