"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { computeThresholdMetrics, severityBadgeClass } from "@/lib/metrics";
import { getMockAnalysis, getMockPatients, getMockSummary } from "@/lib/mockData";
import { AnalyzeResponse, HealthStatus, PatientItem, PatientSummary } from "@/lib/types";
import { GradCamInspector } from "./GradCamInspector";
import { OvernightTimeline } from "./OvernightTimeline";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

export function Dashboard() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [usingMock, setUsingMock] = useState(false);
  const [patients, setPatients] = useState<PatientItem[]>([]);
  const [selectedPatient, setSelectedPatient] = useState<string>("");
  const [summary, setSummary] = useState<PatientSummary | null>(null);
  const [threshold, setThreshold] = useState<number>(0.5);
  const [selectedMinute, setSelectedMinute] = useState<number | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<string | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);

  const handleUploadFile = useCallback(
    async (file: File) => {
      setJobError(null);
      setJobStatus("uploading");
      if (usingMock) {
        setJobStatus("completed (preview)");
        return;
      }
      try {
        const form = new FormData();
        form.append("file", file);
        form.append("sample_rate", "100");
        form.append("threshold", String(threshold));
        const res = await fetch(`${API_BASE}/api/v1/jobs`, {
          method: "POST",
          body: form,
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: "Upload failed" }));
          throw new Error(err.detail || `Upload failed (${res.status})`);
        }
        const created = (await res.json()) as { job_id: string; status: string };
        setJobStatus(created.status);

        for (let attempt = 0; attempt < 30; attempt += 1) {
          await new Promise((r) => setTimeout(r, 800));
          const poll = await fetch(`${API_BASE}/api/v1/jobs/${created.job_id}`);
          if (!poll.ok) throw new Error("Failed to poll job status");
          const data = (await poll.json()) as {
            status: string;
            error: string | null;
            result: {
              ahi_score: number;
              severity: PatientSummary["severity"];
              flagged_minutes: number;
              scorable_minutes: number;
              unscorable_minutes: number;
              total_minutes: number;
              model_version: string;
              minutes: { minute_index: number; apnea_prob: number; quality_ok: boolean }[];
            } | null;
          };
          setJobStatus(data.status);
          if (data.status === "failed") {
            throw new Error(data.error || "Analysis job failed");
          }
          if (data.status === "completed" && data.result) {
            setSummary({
              hashed_id: created.job_id,
              data_source: `upload:${data.result.model_version}`,
              default_threshold: threshold,
              ahi_score: data.result.ahi_score,
              severity: data.result.severity,
              flagged_minutes: data.result.flagged_minutes,
              scorable_minutes: data.result.scorable_minutes,
              unscorable_minutes: data.result.unscorable_minutes,
              total_minutes: data.result.total_minutes,
              minutes: data.result.minutes.map((m) => ({ ...m, label: 0 })),
            });
            setSelectedMinute(null);
            setAnalysis(null);
            return;
          }
        }
      } catch (err) {
        setJobStatus("failed");
        setJobError(err instanceof Error ? err.message : "Upload failed");
      }
    },
    [usingMock, threshold]
  );

  useEffect(() => {
    let active = true;

    async function bootstrap() {
      try {
        const [healthRes, patientsRes] = await Promise.all([
          fetch(`${API_BASE}/api/v1/health`),
          fetch(`${API_BASE}/api/v1/patients`),
        ]);
        if (!healthRes.ok || !patientsRes.ok) throw new Error("API unavailable");
        const healthData = (await healthRes.json()) as HealthStatus;
        const patientsData = (await patientsRes.json()) as { patients: PatientItem[] };
        if (!active) return;
        setHealth(healthData);
        setPatients(patientsData.patients);
        setUsingMock(false);
        if (patientsData.patients.length > 0) {
          setSelectedPatient(patientsData.patients[0].hashed_id);
        }
      } catch {
        if (!active) return;
        const mockList = getMockPatients();
        setHealth({
          status: "preview",
          model_version: "mock-preview",
          model_loaded: false,
          data_source: "mock_preview",
          patient_count: mockList.length,
        });
        setPatients(mockList);
        setUsingMock(true);
        setSelectedPatient(mockList[0]?.hashed_id ?? "");
      }
    }

    bootstrap();
    return () => {
      active = false;
    };
  }, []);

  const inspectMinute = useCallback(
    async (hashedId: string, minuteIndex: number, mockMode: boolean) => {
      setSelectedMinute(minuteIndex);
      setAnalysisLoading(true);
      setAnalysisError(null);
      if (mockMode) {
        setAnalysis(getMockAnalysis(hashedId, minuteIndex));
        setAnalysisLoading(false);
        return;
      }
      try {
        const res = await fetch(`${API_BASE}/api/v1/analyze`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ hashed_id: hashedId, minute_index: minuteIndex }),
        });
        if (!res.ok) throw new Error(`Analyze returned ${res.status}`);
        const data = (await res.json()) as AnalyzeResponse;
        setAnalysis(data);
      } catch {
        setAnalysisError("Backend analyze endpoint unreachable; showing preview waveform.");
        setAnalysis(getMockAnalysis(hashedId, minuteIndex));
      } finally {
        setAnalysisLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (!selectedPatient) return;
    let active = true;

    async function loadSummary() {
      let data: PatientSummary;
      let mockMode = usingMock;
      if (!usingMock) {
        try {
          const res = await fetch(`${API_BASE}/api/v1/patients/${selectedPatient}/summary`);
          if (!res.ok) throw new Error("Summary failed");
          data = (await res.json()) as PatientSummary;
        } catch {
          data = getMockSummary(selectedPatient, threshold);
          mockMode = true;
          if (active) setUsingMock(true);
        }
      } else {
        data = getMockSummary(selectedPatient, threshold);
      }

      if (!active) return;
      setSummary(data);

      // Auto-select peak scorable minute for immediate Grad-CAM preview.
      const peak = data.minutes.reduce(
        (best, cur) =>
          cur.quality_ok && cur.apnea_prob > best.apnea_prob ? cur : best,
        data.minutes[0]
      );
      if (peak) {
        inspectMinute(selectedPatient, peak.minute_index, mockMode);
      }
    }

    loadSummary();
    return () => {
      active = false;
    };
    // Intentionally omit threshold so slider updates stay strictly client-side.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPatient, usingMock, inspectMinute]);

  const liveMetrics = useMemo(() => {
    if (!summary) return null;
    return computeThresholdMetrics(summary.minutes, threshold);
  }, [summary, threshold]);

  const handleJumpToPeak = useCallback(() => {
    if (!summary || !selectedPatient) return;
    const peak = summary.minutes.reduce(
      (best, cur) => (cur.quality_ok && cur.apnea_prob > best.apnea_prob ? cur : best),
      summary.minutes[0]
    );
    if (peak) inspectMinute(selectedPatient, peak.minute_index, usingMock);
  }, [summary, selectedPatient, usingMock, inspectMinute]);

  return (
    <div className="min-h-screen bg-white text-slate-900">
      <div className="mx-auto max-w-6xl px-5 py-7 sm:px-8">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-5">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-emeraldBrand" />
              <h1 className="text-xl font-semibold tracking-tight text-slate-900">
                apnea-ecg-fl
              </h1>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Minute-by-minute sleep apnea screening on single-lead ECG (PhysioNet, 100 Hz)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-2 text-xs text-slate-600">
              <span className="font-medium">Patient</span>
              <select
                value={selectedPatient}
                onChange={(e) => setSelectedPatient(e.target.value)}
                aria-label="Select anonymized patient"
                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-mono text-xs text-slate-800 outline-none transition focus:border-emeraldBrand"
              >
                {patients.map((p) => (
                  <option key={p.hashed_id} value={p.hashed_id}>
                    sha256:{p.short_id} ({p.total_minutes}m)
                  </option>
                ))}
              </select>
            </label>

            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
                usingMock
                  ? "border-amber-200 bg-amber-50 text-amber-800"
                  : "border-emerald-200 bg-emerald-50 text-emerald-700"
              }`}
              title={
                usingMock
                  ? `API unreachable at ${API_BASE}; showing realistic fallback data`
                  : `Connected to ${API_BASE} (${health?.model_version ?? "ok"})`
              }
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  usingMock ? "bg-amber-500" : "bg-emeraldBrand"
                }`}
              />
              {usingMock ? "Health: Preview" : `Health: ${health?.status ?? "ok"}`}
            </span>
          </div>
        </header>

        {/* Summary Strip */}
        <section className="mt-6 rounded-xl border border-slate-200 bg-slate-50/60 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
            <label className="cursor-pointer rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700 transition hover:border-emeraldBrand hover:text-emeraldBrand-dark">
              Upload ECG (.npy / .csv)
              <input
                type="file"
                accept=".npy,.csv,.txt"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleUploadFile(file);
                  e.target.value = "";
                }}
              />
            </label>
            {jobStatus && (
              <span className="font-mono text-[11px] text-slate-600">
                Job: <strong className="text-slate-900">{jobStatus}</strong>
              </span>
            )}
            {jobError && <span className="text-red-600">{jobError}</span>}
          </div>
          <span className="rounded-full border border-slate-200 bg-white px-2.5 py-0.5 text-[11px] font-medium text-slate-500">
            Not for clinical use
          </span>
        </section>

        <section className="mt-4 grid grid-cols-2 gap-4 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-xs font-medium text-slate-500">Estimated AHI</div>
            <div className="mt-1.5 flex items-baseline gap-1.5">
              <span className="text-2xl font-semibold tracking-tight text-slate-900 tabular-nums">
                {liveMetrics ? liveMetrics.ahiScore.toFixed(1) : "—"}
              </span>
              <span className="text-xs text-slate-500">events / hr</span>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-xs font-medium text-slate-500">Severity Tier</div>
            <div className="mt-2">
              {liveMetrics ? (
                <span
                  className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-sm font-semibold ${severityBadgeClass(
                    liveMetrics.severity
                  )}`}
                >
                  {liveMetrics.severity}
                </span>
              ) : (
                <span className="text-sm text-slate-400">—</span>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-xs font-medium text-slate-500">Scorable Minutes</div>
            <div className="mt-1.5 flex items-baseline gap-1.5">
              <span className="text-2xl font-semibold tracking-tight text-slate-900 tabular-nums">
                {liveMetrics ? liveMetrics.scorableMinutes : "—"}
              </span>
              <span className="text-xs text-slate-500">
                / {liveMetrics ? liveMetrics.totalMinutes : "—"} total
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-xs font-medium text-slate-500">Unscorable / Noisy</div>
            <div className="mt-1.5 flex items-baseline gap-1.5">
              <span className="text-2xl font-semibold tracking-tight text-slate-900 tabular-nums">
                {liveMetrics ? liveMetrics.unscorableMinutes : "—"}
              </span>
              <span className="text-xs text-slate-500">windows gated</span>
            </div>
          </div>
        </section>

        {/* Overnight Timeline + Threshold Slider */}
        <section className="mt-6 rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Overnight Timeline</h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Minute-by-minute apnea probability with shaded red bands above the cutoff. Click any minute to inspect.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 tabular-nums">
              <span>
                Flagged:{" "}
                <strong className="font-semibold text-slate-900">
                  {liveMetrics?.flaggedMinutes ?? 0}
                </strong>{" "}
                min
              </span>
              <span>
                Recall:{" "}
                <strong className="font-semibold text-emerald-700">
                  {liveMetrics ? `${(liveMetrics.recall * 100).toFixed(1)}%` : "—"}
                </strong>
              </span>
              <span>
                False-alarm:{" "}
                <strong className="font-semibold text-red-600">
                  {liveMetrics ? `${(liveMetrics.falseAlarmRate * 100).toFixed(1)}%` : "—"}
                </strong>
              </span>
            </div>
          </div>

          {/* Decision Threshold Slider */}
          <div className="mt-4 flex flex-wrap items-center gap-4 rounded-lg border border-slate-100 bg-slate-50/80 px-4 py-3">
            <label
              htmlFor="threshold-slider"
              className="text-xs font-medium text-slate-700 whitespace-nowrap"
            >
              Decision Threshold
            </label>
            <input
              id="threshold-slider"
              type="range"
              min={0.1}
              max={0.9}
              step={0.01}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="threshold-slider flex-1 min-w-[160px]"
            />
            <span className="w-12 text-right font-mono text-xs font-semibold text-slate-900 tabular-nums">
              {threshold.toFixed(2)}
            </span>
          </div>

          <div className="mt-4">
            {summary ? (
              <OvernightTimeline
                minutes={summary.minutes}
                threshold={threshold}
                selectedMinute={selectedMinute}
                onSelectMinute={(minuteIdx) =>
                  inspectMinute(selectedPatient, minuteIdx, usingMock)
                }
              />
            ) : (
              <div className="flex h-[300px] items-center justify-center text-xs text-slate-400">
                Loading overnight screening data...
              </div>
            )}
          </div>

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-4 rounded bg-emeraldBrand" />
                Apnea probability
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-red-500/20 ring-1 ring-red-400/40" />
                Flagged above cutoff
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-slate-400" />
                Unscorable window
              </span>
            </div>
            <span className="font-mono">
              Source: {usingMock ? "mock_preview" : summary?.data_source ?? health?.data_source}
            </span>
          </div>
        </section>

        {/* 1D Grad-CAM Inspector */}
        <div className="mt-6">
          <GradCamInspector
            analysis={analysis}
            loading={analysisLoading}
            error={analysisError}
            threshold={threshold}
            selectedMinute={selectedMinute}
            onJumpToPeak={handleJumpToPeak}
          />
        </div>

        {/* Footer */}
        <footer className="mt-8 border-t border-slate-100 pt-4 text-center text-xs text-slate-400">
          Research/course project on PhysioNet Apnea-ECG (70 records). Not a diagnostic tool.
        </footer>
      </div>
    </div>
  );
}
