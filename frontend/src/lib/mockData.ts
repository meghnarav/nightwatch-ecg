import { MinuteResult, ScreeningResult } from "./types";

export function buildPreviewResult(): ScreeningResult {
  const lockedThreshold = 0.5;
  const total = 120;
  const minutes: MinuteResult[] = [];
  let scorable = 0;
  let flaggedCount = 0;

  for (let i = 0; i < total; i += 1) {
    const wave = Math.sin(i / 11) * 0.5 + 0.5;
    const qualityOk = i % 29 !== 14;
    const prob = Math.round((0.12 + 0.76 * wave) * 1000) / 1000;
    const flagged = qualityOk && prob >= lockedThreshold;
    if (qualityOk) scorable += 1;
    if (flagged) flaggedCount += 1;
    minutes.push({
      minute_index: i,
      apnea_prob: prob,
      quality_ok: qualityOk,
      quality_reason: qualityOk ? "ok" : "flatline",
      flagged,
    });
  }

  const scorableHours = scorable / 60;
  return {
    job_id: "offline-preview",
    model_version: "cnn-1d-preview",
    sample_rate: 100,
    locked_threshold: lockedThreshold,
    apnea_minutes_per_hour:
      scorableHours > 0 ? Math.round((flaggedCount / scorableHours) * 100) / 100 : 0,
    flagged_minutes: flaggedCount,
    scorable_minutes: scorable,
    unscorable_minutes: total - scorable,
    total_minutes: total,
    coverage_pct: Math.round((scorable / total) * 10000) / 100,
    minutes,
    disclaimer: "Not for clinical use. Offline preview data.",
  };
}
