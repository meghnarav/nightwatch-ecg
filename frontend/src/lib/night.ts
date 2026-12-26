import { MinuteResult } from "./types";

/** Time since the recording started, as h:mm. */
export function clock(minute: number): string {
  return `${Math.floor(minute / 60)}:${String(minute % 60).padStart(2, "0")}`;
}

export interface Stretch {
  start: number;
  length: number;
}

/** Unbroken runs of flagged minutes, longest first. */
export function flaggedStretches(minutes: MinuteResult[]): Stretch[] {
  const runs: Stretch[] = [];
  minutes.forEach((m, i) => {
    if (!m.flagged) return;
    const last = runs[runs.length - 1];
    if (last && last.start + last.length === i) last.length += 1;
    else runs.push({ start: i, length: 1 });
  });
  return runs.sort((a, b) => b.length - a.length || a.start - b.start);
}

const GAP_REASONS: Record<string, string> = {
  no_usable_heartbeats: "heartbeats could not be followed",
  low_variance: "the signal is nearly flat",
  flatline: "the signal is flat",
  extreme_spike: "a large spike hides the signal",
  excessive_spikes: "too many spikes",
  non_finite: "values are missing",
};

export function describeMinute(m: MinuteResult, threshold: number): string {
  const at = `${clock(m.minute_index)} into the recording.`;
  if (!m.quality_ok) return `${at} Not scored: ${GAP_REASONS[m.quality_reason] ?? "poor signal"}.`;
  const p = Math.round(m.apnea_prob * 100);
  const cutoff = Math.round(threshold * 100);
  return m.flagged ? `${at} Flagged: ${p}% likely apnea (cutoff ${cutoff}%).` : `${at} Not flagged: ${p}% likely apnea (cutoff ${cutoff}%).`;
}
