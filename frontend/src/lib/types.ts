export type SeverityTier = "Normal" | "Mild" | "Moderate" | "Severe";

export interface HealthStatus {
  status: string;
  model_version: string;
  model_loaded: boolean;
  data_source: string;
  patient_count: number;
}

export interface PatientItem {
  hashed_id: string;
  short_id: string;
  total_minutes: number;
  scorable_minutes: number;
  unscorable_minutes: number;
}

export interface MinutePoint {
  minute_index: number;
  apnea_prob: number;
  quality_ok: boolean;
  label: number;
}

export interface PatientSummary {
  hashed_id: string;
  data_source: string;
  default_threshold: number;
  ahi_score: number;
  severity: SeverityTier;
  flagged_minutes: number;
  scorable_minutes: number;
  unscorable_minutes: number;
  total_minutes: number;
  minutes: MinutePoint[];
}

export interface AnalyzeResponse {
  hashed_id: string;
  minute_index: number | null;
  apnea_prob: number;
  quality_ok: boolean;
  quality_reason: string;
  gradcam_weights: number[];
  ecg_window: number[];
}

export interface ThresholdMetrics {
  ahiScore: number;
  severity: SeverityTier;
  flaggedMinutes: number;
  scorableMinutes: number;
  unscorableMinutes: number;
  totalMinutes: number;
  recall: number;
  falseAlarmRate: number;
  precision: number;
}
