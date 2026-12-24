import { AnalyzeResponse, MinutePoint, PatientItem, PatientSummary } from "./types";
import { computeThresholdMetrics } from "./metrics";

function mulberry32(seed: number) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function buildMockMinutes(seed: number, total: number, apneaRate: number): MinutePoint[] {
  const rand = mulberry32(seed);
  const minutes: MinutePoint[] = [];
  for (let i = 0; i < total; i += 1) {
    const cycle = Math.sin(i / 19 + seed * 0.3) * 0.5 + 0.5;
    const label = rand() < apneaRate * (0.35 + 1.3 * cycle) ? 1 : 0;
    const quality_ok = rand() >= 0.035;
    let apnea_prob: number;
    if (!quality_ok) {
      apnea_prob = 0.2 + rand() * 0.6;
    } else if (label === 1) {
      apnea_prob = Math.min(0.99, Math.max(0.28, 0.72 + (rand() - 0.38) * 0.45));
    } else {
      apnea_prob = Math.min(0.86, Math.max(0.01, 0.14 + (rand() - 0.32) * 0.36));
    }
    minutes.push({
      minute_index: i,
      apnea_prob: Math.round(apnea_prob * 1000) / 1000,
      quality_ok,
      label,
    });
  }
  return minutes;
}

const MOCK_SPECS = [
  {
    hashed_id: "9f3c7e2a81d4b6052c4e91a8d7f3b204e6c1a9f0d8b27e4c5a3f19d0e2b4c6a8",
    seed: 101,
    total: 480,
    rate: 0.6,
  },
  {
    hashed_id: "3b8a1d6f4e920c7a5d3b18f6e2c4a9d7b0f5e3c1a8d26b4f7e9c0a1d3b5f8e2c",
    seed: 202,
    total: 460,
    rate: 0.32,
  },
  {
    hashed_id: "7d2e9c4a1b6f8053c2e7d9a4f1b8c605e3a7d2f9b4c1e8a5d0f3b7c2e9a4f6d1",
    seed: 303,
    total: 440,
    rate: 0.14,
  },
  {
    hashed_id: "e5a1c8d3f0b72946a3e8c1d5f9b2074e6c3a8d1f5b9e2047c6a3d8f1b5e9c2a4",
    seed: 404,
    total: 420,
    rate: 0.03,
  },
];

const MOCK_CACHE = new Map<string, PatientSummary>();

export function getMockPatients(): PatientItem[] {
  return MOCK_SPECS.map((spec) => {
    const summary = getMockSummary(spec.hashed_id);
    return {
      hashed_id: spec.hashed_id,
      short_id: spec.hashed_id.slice(0, 12),
      total_minutes: summary.total_minutes,
      scorable_minutes: summary.scorable_minutes,
      unscorable_minutes: summary.unscorable_minutes,
    };
  });
}

export function getMockSummary(hashedId: string, threshold = 0.5): PatientSummary {
  let base = MOCK_CACHE.get(hashedId);
  if (!base) {
    const spec = MOCK_SPECS.find((s) => s.hashed_id === hashedId) ?? MOCK_SPECS[0];
    const minutes = buildMockMinutes(spec.seed, spec.total, spec.rate);
    const m = computeThresholdMetrics(minutes, 0.5);
    base = {
      hashed_id: spec.hashed_id,
      data_source: "mock_preview",
      default_threshold: 0.5,
      ahi_score: m.ahiScore,
      severity: m.severity,
      flagged_minutes: m.flaggedMinutes,
      scorable_minutes: m.scorableMinutes,
      unscorable_minutes: m.unscorableMinutes,
      total_minutes: m.totalMinutes,
      minutes,
    };
    MOCK_CACHE.set(hashedId, base);
  }
  const recalculated = computeThresholdMetrics(base.minutes, threshold);
  return {
    ...base,
    default_threshold: threshold,
    ahi_score: recalculated.ahiScore,
    severity: recalculated.severity,
    flagged_minutes: recalculated.flaggedMinutes,
  };
}

export function getMockAnalysis(hashedId: string, minuteIndex: number): AnalyzeResponse {
  const summary = getMockSummary(hashedId);
  const minute = summary.minutes[minuteIndex] ?? summary.minutes[0];
  const samples = 6000;
  const rand = mulberry32(minuteIndex * 31 + hashedId.charCodeAt(0) * 17);
  const ecg: number[] = [];
  const weights: number[] = [];

  let phase = 0;
  for (let i = 0; i < samples; i += 1) {
    const t = i / 100; // seconds (0..60)
    const hrHz = minute.apnea_prob >= 0.5
      ? 1.05 + 0.19 * Math.sin((2 * Math.PI * t) / 24)
      : 1.0 + 0.04 * Math.sin((2 * Math.PI * t) / 10);
    phase += hrHz / 100;
    const f = phase % 1;
    const qrs = 2.6 * Math.exp(-Math.pow((f - 0.25) / 0.012, 2)) - 0.55 * Math.exp(-Math.pow((f - 0.225) / 0.008, 2));
    const tWave = 0.42 * Math.exp(-Math.pow((f - 0.52) / 0.045, 2));
    const pWave = 0.18 * Math.exp(-Math.pow((f - 0.12) / 0.025, 2));
    const drift = (minute.apnea_prob >= 0.5 ? 0.34 : 0.1) * Math.sin((2 * Math.PI * t) / 15);
    let val = qrs + tWave + pWave + drift + (rand() - 0.5) * 0.1;

    if (!minute.quality_ok && i > 1400 && i < 4500) {
      val = 0.02 * (rand() - 0.5);
    }
    if (!minute.quality_ok && i === 650) {
      val = 14.5;
    }
    ecg.push(Math.round(val * 1000) / 1000);

    if (!minute.quality_ok) {
      weights.push(0);
    } else {
      const burst1 = Math.exp(-Math.pow((t - 16) / 6.5, 2));
      const burst2 = Math.exp(-Math.pow((t - 42) / 8.0, 2));
      const raw = (0.15 + 0.85 * Math.max(burst1, burst2 * 0.92)) * (0.35 + 0.65 * minute.apnea_prob);
      const qrsBoost = Math.min(0.25, Math.abs(qrs) * 0.1);
      weights.push(Math.round(Math.min(1, raw + qrsBoost) * 1000) / 1000);
    }
  }

  return {
    hashed_id: hashedId,
    minute_index: minute.minute_index,
    apnea_prob: minute.apnea_prob,
    quality_ok: minute.quality_ok,
    quality_reason: minute.quality_ok ? "ok" : "flatline_or_spike",
    gradcam_weights: weights,
    ecg_window: ecg,
  };
}
