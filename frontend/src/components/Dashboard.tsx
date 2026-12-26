"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { formatMinuteOffset } from "@/lib/metrics";
import { HealthStatus, JobResponse, ScreeningResult } from "@/lib/types";
import { OvernightTimeline } from "./OvernightTimeline";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(
  /\/$/,
  ""
);

export function Dashboard() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [apiOnline, setApiOnline] = useState(false);
  const [sampleRate, setSampleRate] = useState("100");
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<string>("idle");
  const [jobError, setJobError] = useState<string | null>(null);
  const [result, setResult] = useState<ScreeningResult | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/api/v1/health`)
      .then((res) => {
        if (!res.ok) throw new Error("offline");
        return res.json() as Promise<HealthStatus>;
      })
      .then((data) => {
        if (!active) return;
        setHealth(data);
        setApiOnline(true);
      })
      .catch(() => {
        if (!active) return;
        setApiOnline(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const pollJob = useCallback(async (id: string) => {
    setJobId(id);
    // Full nights can take minutes on a CPU worker; give up after about 5.
    for (let attempt = 0; attempt < 375; attempt += 1) {
      const res = await fetch(`${API_BASE}/api/v1/jobs/${id}`);
      if (!res.ok) throw new Error("Failed to poll job status");
      const data = (await res.json()) as JobResponse;
      setJobStatus(data.status);
      if (data.status === "failed") {
        throw new Error(data.error || "Job failed");
      }
      if (data.status === "completed" && data.result) {
        setResult(data.result);
        return;
      }
      await new Promise((r) => setTimeout(r, 800));
    }
    throw new Error("Timed out waiting for worker");
  }, []);

  const submitFile = useCallback(
    async (file: File, rate: string = sampleRate) => {
      const parsedFs = Number(rate);
      if (!Number.isFinite(parsedFs) || parsedFs <= 0) {
        setJobError("Enter a valid explicit sample rate in Hz (e.g., 100).");
        return;
      }
      setSubmitting(true);
      setJobError(null);
      setResult(null);
      setJobStatus("uploading");

      try {
        const form = new FormData();
        form.append("file", file);
        form.append("sample_rate", String(parsedFs));
        const res = await fetch(`${API_BASE}/api/v1/jobs`, {
          method: "POST",
          body: form,
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: "Upload rejected" }));
          throw new Error(err.detail || `Upload failed (${res.status})`);
        }
        const created = (await res.json()) as { job_id: string; status: string };
        setJobStatus(created.status);
        await pollJob(created.job_id);
      } catch (err) {
        setJobStatus("failed");
        setJobError(err instanceof Error ? err.message : "Upload failed");
      } finally {
        setSubmitting(false);
      }
    },
    [sampleRate, pollJob]
  );

  const handleLoadSample = useCallback(async () => {
    setJobError(null);
    if (!apiOnline) {
      setJobStatus("offline");
      setJobError("API is offline. Start the backend service to analyze recordings.");
      return;
    }
    setSubmitting(true);
    setJobStatus("loading sample");
    try {
      const res = await fetch(`${API_BASE}/api/v1/sample`);
      if (!res.ok) throw new Error("Could not load sample ECG");
      const sample = (await res.json()) as {
        filename: string;
        sample_rate: number;
        samples: number[];
      };
      setSampleRate(String(sample.sample_rate));
      const csvBlob = new Blob([sample.samples.join(",")], { type: "text/csv" });
      const file = new File([csvBlob], sample.filename, { type: "text/csv" });
      await submitFile(file, String(sample.sample_rate));
    } catch (err) {
      setJobStatus("failed");
      setJobError(err instanceof Error ? err.message : "Failed to load sample");
      setSubmitting(false);
    }
  }, [apiOnline, submitFile]);

  const handleExportJson = useCallback(() => {
    if (!result) return;
    if (apiOnline && jobId) {
      window.location.href = `${API_BASE}/api/v1/jobs/${jobId}/export`;
      return;
    }
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `apnea_job_${result.job_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [apiOnline, jobId, result]);

  const flaggedMinutes = useMemo(
    () => (result ? result.minutes.filter((m) => m.flagged) : []),
    [result]
  );

  return (
    <div className="min-h-screen bg-white text-slate-900">
      <div className="mx-auto max-w-5xl px-5 py-7 sm:px-8">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-5">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-emeraldBrand" />
              <h1 className="text-xl font-semibold tracking-tight text-slate-900">
                nightwatch-ecg
              </h1>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Single-lead ECG minute-level sleep apnea screening demo (benchmarks in README)
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
                apiOnline
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                  : "border-amber-200 bg-amber-50 text-amber-800"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  apiOnline ? "bg-emeraldBrand" : "bg-amber-500"
                }`}
              />
              {apiOnline ? `API ok (${health?.model_version})` : "API offline"}
            </span>
            <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-600">
              Not for clinical use
            </span>
          </div>
        </header>

        {/* Upload + Explicit Sample Rate + Job Status */}
        <section className="mt-6 rounded-xl border border-slate-200 bg-slate-50/60 p-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="flex flex-wrap items-end gap-3">
              <label className="block text-xs text-slate-600">
                <span className="mb-1 block font-medium">Sample Rate (Hz)</span>
                <input
                  type="number"
                  min={1}
                  value={sampleRate}
                  onChange={(e) => setSampleRate(e.target.value)}
                  className="w-28 rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-mono text-xs text-slate-900 outline-none focus:border-emeraldBrand"
                />
              </label>

              <label className="cursor-pointer rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-800 transition hover:border-emeraldBrand hover:text-emeraldBrand-dark">
                {submitting ? "Submitting..." : "Upload .csv / .npy"}
                <input
                  type="file"
                  accept=".csv,.npy"
                  disabled={submitting}
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) submitFile(file);
                    e.target.value = "";
                  }}
                />
              </label>

              <button
                type="button"
                disabled={submitting}
                onClick={handleLoadSample}
                className="rounded-lg bg-emeraldBrand px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-emeraldBrand-dark disabled:opacity-60"
              >
                Load Sample
              </button>
            </div>

            <div className="flex items-center gap-3">
              <span className="font-mono text-xs text-slate-600">
                Job status: <strong className="text-slate-900">{jobStatus}</strong>
              </span>
              {result && (
                <button
                  type="button"
                  onClick={handleExportJson}
                  className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-emeraldBrand hover:text-emeraldBrand-dark"
                >
                  Export JSON
                </button>
              )}
            </div>
          </div>
          {jobError && (
            <p className="mt-2.5 text-xs font-medium text-red-600">{jobError}</p>
          )}
        </section>

        {/* Summary Strip */}
        {result ? (
          <>
            {result.signal_quality && !result.signal_quality.reliable && (
              <section
                role="alert"
                className="mt-6 rounded-xl border border-amber-300 bg-amber-50 p-4 text-amber-900"
              >
                <h2 className="text-sm font-semibold">
                  Signal looks unreliable. Do not trust this result.
                </h2>
                <ul className="mt-1.5 list-disc space-y-1 pl-5 text-xs">
                  {result.signal_quality.warnings.map((w) => (
                    <li key={w}>{w}</li>
                  ))}
                </ul>
              </section>
            )}

            <section className="mt-6 grid grid-cols-2 gap-4 lg:grid-cols-4">
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-xs font-medium text-slate-500">
                  Apnea Minutes / Hour
                </div>
                <div className="mt-1.5 flex items-baseline gap-1.5">
                  <span className="text-2xl font-semibold tabular-nums text-slate-900">
                    {result.apnea_minutes_per_hour?.toFixed(2) ?? "–"}
                  </span>
                  <span className="text-xs text-slate-500">min / scorable hr</span>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-xs font-medium text-slate-500">Flagged Minutes</div>
                <div className="mt-1.5 flex items-baseline gap-1.5">
                  <span className="text-2xl font-semibold tabular-nums text-slate-900">
                    {result.flagged_minutes}
                  </span>
                  <span className="text-xs text-slate-500">
                    / {result.scorable_minutes} scorable
                  </span>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-xs font-medium text-slate-500">
                  Quality Gate Coverage
                </div>
                <div className="mt-1.5 flex items-baseline gap-1.5">
                  <span className="text-2xl font-semibold tabular-nums text-slate-900">
                    {result.coverage_pct.toFixed(1)}%
                  </span>
                  <span className="text-xs text-slate-500">
                    ({result.unscorable_minutes} rejected)
                  </span>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-xs font-medium text-slate-500">
                  Locked Val Threshold
                </div>
                <div className="mt-1.5 flex items-baseline gap-1.5">
                  <span className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
                    {result.locked_threshold.toFixed(2)}
                  </span>
                  <span className="text-xs text-slate-500">not user-tuned</span>
                </div>
              </div>
            </section>

            {/* Overnight Probability Timeline */}
            <section className="mt-6 rounded-xl border border-slate-200 bg-white p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Overnight Apnea Probability Timeline
                  </h2>
                  <p className="mt-0.5 text-xs text-slate-500">
                    Shaded red regions indicate scorable minutes crossing the locked validation threshold.
                  </p>
                </div>
                <span className="font-mono text-[11px] text-slate-500">
                  Model: {result.model_version}
                </span>
              </div>
              <div className="mt-4">
                <OvernightTimeline
                  minutes={result.minutes}
                  lockedThreshold={result.locked_threshold}
                />
              </div>
            </section>

            {/* Flagged Minutes List */}
            <section className="mt-6 rounded-xl border border-slate-200 bg-white p-5">
              <h2 className="text-sm font-semibold text-slate-900">
                Flagged Minutes ({flaggedMinutes.length})
              </h2>
              {flaggedMinutes.length === 0 ? (
                <p className="mt-2 text-xs text-slate-500">
                  No scorable minutes crossed the locked validation threshold.
                </p>
              ) : (
                <div className="mt-3 max-h-[240px] overflow-y-auto rounded-lg border border-slate-100">
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 bg-slate-50 text-slate-500">
                      <tr>
                        <th className="px-3 py-2 font-medium">Minute</th>
                        <th className="px-3 py-2 font-medium">Offset</th>
                        <th className="px-3 py-2 font-medium">Probability</th>
                        <th className="px-3 py-2 font-medium">Quality</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {flaggedMinutes.map((m) => (
                        <tr key={m.minute_index}>
                          <td className="px-3 py-1.5 font-mono text-slate-900">
                            {m.minute_index}
                          </td>
                          <td className="px-3 py-1.5 font-mono text-slate-600">
                            {formatMinuteOffset(m.minute_index)}
                          </td>
                          <td className="px-3 py-1.5 font-mono font-medium text-red-600">
                            {(m.apnea_prob * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-1.5 text-emerald-700">
                            {m.quality_reason}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        ) : (
          <section className="mt-6 rounded-xl border border-dashed border-slate-200 p-10 text-center text-xs text-slate-500">
            Upload a 100 Hz single-lead ECG (<code>.csv</code> or <code>.npy</code>) with an explicit sample rate, or click <strong>Load Sample</strong> to enqueue a screening job.
          </section>
        )}

        <footer className="mt-8 border-t border-slate-100 pt-4 text-center text-xs text-slate-400">
          Research project on PhysioNet Apnea-ECG (35 labeled recordings). Reports apnea minutes per scorable hour — not AHI. Not for clinical use.
        </footer>
      </div>
    </div>
  );
}
