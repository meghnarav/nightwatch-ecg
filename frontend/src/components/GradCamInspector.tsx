"use client";

import { useMemo } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatMinuteOffset } from "@/lib/metrics";
import { AnalyzeResponse } from "@/lib/types";

interface GradCamInspectorProps {
  analysis: AnalyzeResponse | null;
  loading: boolean;
  error: string | null;
  threshold: number;
  selectedMinute: number | null;
  onJumpToPeak: () => void;
}

interface AttentionBand {
  start: number;
  end: number;
  intensity: number;
}

export function GradCamInspector({
  analysis,
  loading,
  error,
  threshold,
  selectedMinute,
  onJumpToPeak,
}: GradCamInspectorProps) {
  const { points, bands, peakSecond } = useMemo(() => {
    if (!analysis || analysis.ecg_window.length === 0) {
      return { points: [], bands: [], peakSecond: 0 };
    }
    const ecg = analysis.ecg_window;
    const weights = analysis.gradcam_weights;
    const step = Math.max(1, Math.floor(ecg.length / 600));
    const sampled: { sec: number; ecg: number; weight: number }[] = [];

    let maxW = 0;
    let peakSec = 0;
    for (let i = 0; i < ecg.length; i += step) {
      let bestEcg = ecg[i];
      let sumW = 0;
      let count = 0;
      for (let j = i; j < Math.min(i + step, ecg.length); j += 1) {
        if (Math.abs(ecg[j]) > Math.abs(bestEcg)) bestEcg = ecg[j];
        sumW += weights[j] ?? 0;
        count += 1;
      }
      const w = count > 0 ? sumW / count : 0;
      const sec = Math.round((i / 100) * 10) / 10;
      if (w > maxW) {
        maxW = w;
        peakSec = sec;
      }
      sampled.push({ sec, ecg: Math.round(bestEcg * 1000) / 1000, weight: Math.round(w * 100) / 100 });
    }

    const regions: AttentionBand[] = [];
    let current: AttentionBand | null = null;
    for (const pt of sampled) {
      const tier = pt.weight >= 0.72 ? 2 : pt.weight >= 0.45 ? 1 : 0;
      if (tier > 0) {
        if (!current || current.intensity !== tier) {
          if (current) regions.push(current);
          current = { start: pt.sec, end: pt.sec + 0.2, intensity: tier };
        } else {
          current.end = pt.sec + 0.2;
        }
      } else if (current) {
        regions.push(current);
        current = null;
      }
    }
    if (current) regions.push(current);

    return { points: sampled, bands: regions, peakSecond: peakSec };
  }, [analysis]);

  const isFlagged = Boolean(analysis && analysis.quality_ok && analysis.apnea_prob >= threshold);

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">1D Grad-CAM Inspector</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            1-minute single-lead ECG (100 Hz) with normalized attention regions from the last Conv1d layer.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {analysis && (
            <>
              <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 tabular-nums">
                Min {selectedMinute ?? analysis.minute_index ?? 0} (
                {formatMinuteOffset(selectedMinute ?? analysis.minute_index ?? 0)})
              </span>
              <span
                className={`rounded-full border px-2.5 py-1 text-xs font-medium tabular-nums ${
                  !analysis.quality_ok
                    ? "border-slate-200 bg-slate-100 text-slate-600"
                    : isFlagged
                    ? "border-red-200 bg-red-50 text-red-700"
                    : "border-emerald-200 bg-emerald-50 text-emerald-700"
                }`}
              >
                {!analysis.quality_ok
                  ? `Unscorable (${analysis.quality_reason})`
                  : `${(analysis.apnea_prob * 100).toFixed(1)}% apnea prob`}
              </span>
            </>
          )}
          <button
            type="button"
            onClick={onJumpToPeak}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:border-emeraldBrand hover:text-emeraldBrand-dark"
          >
            Jump to peak minute
          </button>
        </div>
      </div>

      {error && (
        <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
          {error}
        </div>
      )}

      {loading ? (
        <div className="mt-4 flex h-[220px] items-center justify-center rounded-lg border border-dashed border-slate-200 text-xs text-slate-500">
          Running signal quality gate and 1D Grad-CAM...
        </div>
      ) : points.length === 0 ? (
        <div className="mt-4 flex h-[220px] items-center justify-center rounded-lg border border-dashed border-slate-200 text-xs text-slate-500">
          Click any minute on the overnight timeline above to inspect its ECG waveform.
        </div>
      ) : (
        <>
          <div className="mt-4 h-[230px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={points} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="sec"
                  type="number"
                  domain={[0, 60]}
                  ticks={[0, 10, 20, 30, 40, 50, 60]}
                  tickFormatter={(v) => `${v}s`}
                  tick={{ fontSize: 12, fill: "#64748b" }}
                  tickLine={false}
                  axisLine={{ stroke: "#e2e8f0" }}
                />
                <YAxis
                  tick={{ fontSize: 12, fill: "#64748b" }}
                  tickLine={false}
                  axisLine={false}
                  domain={["auto", "auto"]}
                  width={42}
                />
                {bands.map((b, idx) => (
                  <ReferenceArea
                    key={`${b.start}-${idx}`}
                    x1={b.start}
                    x2={Math.min(b.end, 60)}
                    fill={b.intensity === 2 ? "#ef4444" : "#2eb398"}
                    fillOpacity={b.intensity === 2 ? 0.22 : 0.14}
                  />
                ))}
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload || !payload.length) return null;
                    const p = payload[0]?.payload as { sec: number; ecg: number; weight: number };
                    return (
                      <div className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs shadow-sm">
                        <div className="font-medium text-slate-900">{p.sec.toFixed(1)}s</div>
                        <div className="mt-0.5 text-slate-600">
                          ECG: <span className="font-mono text-slate-900">{p.ecg.toFixed(2)} z</span>
                        </div>
                        <div className="text-slate-600">
                          Attention:{" "}
                          <span className="font-mono text-slate-900">
                            {Math.round(p.weight * 100)}%
                          </span>
                        </div>
                      </div>
                    );
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="ecg"
                  stroke="#0f172a"
                  strokeWidth={1.25}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-emeraldBrand/25 ring-1 ring-emeraldBrand/40" />
                Moderate attention (0.45–0.72)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-red-500/25 ring-1 ring-red-400/50" />
                High attention (&ge;0.72)
              </span>
            </div>
            {analysis?.quality_ok ? (
              <span>
                Peak saliency at <span className="font-mono text-slate-700">{peakSecond.toFixed(1)}s</span>
              </span>
            ) : (
              <span>Signal failed quality gate; attention suppressed.</span>
            )}
          </div>
        </>
      )}
    </section>
  );
}
