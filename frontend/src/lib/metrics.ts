import { MinutePoint, SeverityTier, ThresholdMetrics } from "./types";

export function classifyAhi(ahiScore: number): SeverityTier {
  if (ahiScore < 5) return "Normal";
  if (ahiScore < 15) return "Mild";
  if (ahiScore < 30) return "Moderate";
  return "Severe";
}

export function computeThresholdMetrics(
  minutes: MinutePoint[],
  threshold: number
): ThresholdMetrics {
  const totalMinutes = minutes.length;
  let scorableMinutes = 0;
  let flaggedMinutes = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;

  for (const m of minutes) {
    if (!m.quality_ok) continue;
    scorableMinutes += 1;
    const pred = m.apnea_prob >= threshold;
    if (pred) flaggedMinutes += 1;
    if (pred && m.label === 1) tp += 1;
    else if (pred && m.label === 0) fp += 1;
    else if (!pred && m.label === 1) fn += 1;
    else tn += 1;
  }

  const ahiRaw = scorableMinutes > 0 ? flaggedMinutes / (scorableMinutes / 60) : 0;
  const ahiScore = Math.round(ahiRaw * 10) / 10;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const falseAlarmRate = fp + tn > 0 ? fp / (fp + tn) : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;

  return {
    ahiScore,
    severity: classifyAhi(ahiScore),
    flaggedMinutes,
    scorableMinutes,
    unscorableMinutes: totalMinutes - scorableMinutes,
    totalMinutes,
    recall,
    falseAlarmRate,
    precision,
  };
}

export function formatMinuteOffset(minuteIndex: number): string {
  const hrs = Math.floor(minuteIndex / 60);
  const mins = minuteIndex % 60;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}`;
}

export function severityBadgeClass(severity: SeverityTier): string {
  switch (severity) {
    case "Normal":
      return "bg-emerald-50 text-emerald-700 border-emerald-200";
    case "Mild":
      return "bg-amber-50 text-amber-700 border-amber-200";
    case "Moderate":
      return "bg-orange-50 text-orange-700 border-orange-200";
    case "Severe":
      return "bg-red-50 text-red-700 border-red-200";
  }
}
