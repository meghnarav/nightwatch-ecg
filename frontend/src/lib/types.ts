export interface HealthStatus {
  status: string;
  model_version: string;
  locked_threshold: number;
  sample_rate: number;
  disclaimer?: string;
}

export interface MinuteResult {
  minute_index: number;
  apnea_prob: number;
  quality_ok: boolean;
  quality_reason: string;
  flagged: boolean;
}

export interface SignalQuality {
  reliable: boolean;
  warnings: string[];
  detector_agreement: number;
  minutes_with_beats_pct: number;
}

export interface ScreeningResult {
  job_id: string;
  model_version: string;
  sample_rate: number;
  locked_threshold: number;
  apnea_minutes_per_hour: number | null;
  flagged_minutes: number;
  scorable_minutes: number;
  unscorable_minutes: number;
  total_minutes: number;
  coverage_pct: number;
  signal_quality?: SignalQuality | null;
  minutes: MinuteResult[];
  disclaimer: string;
}

export interface JobResponse {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  filename: string;
  sample_rate: number;
  locked_threshold: number;
  attempts: number;
  model_version: string;
  error: string | null;
  result: ScreeningResult | null;
}
