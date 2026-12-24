"use client";

import { useMemo } from "react";
import {
  Area,
  ComposedChart,
  CartesianGrid,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatMinuteOffset } from "@/lib/metrics";
import { MinutePoint } from "@/lib/types";

interface OvernightTimelineProps {
  minutes: MinutePoint[];
  threshold: number;
  selectedMinute: number | null;
  onSelectMinute: (minuteIndex: number) => void;
}

interface Band {
  start: number;
  end: number;
}

export function OvernightTimeline({
  minutes,
  threshold,
  selectedMinute,
  onSelectMinute,
}: OvernightTimelineProps) {
  const { flaggedBands, unscorablePoints } = useMemo(() => {
    const bands: Band[] = [];
    const noisy: { minute_index: number; marker: number; apnea_prob: number }[] = [];
    let current: Band | null = null;

    for (const m of minutes) {
      if (!m.quality_ok) {
        noisy.push({ minute_index: m.minute_index, marker: 0.03, apnea_prob: m.apnea_prob });
        if (current) {
          bands.push(current);
          current = null;
        }
        continue;
      }
      if (m.apnea_prob >= threshold) {
        if (!current) {
          current = { start: m.minute_index, end: m.minute_index + 0.9 };
        } else {
          current.end = m.minute_index + 0.9;
        }
      } else if (current) {
        bands.push(current);
        current = null;
      }
    }
    if (current) bands.push(current);

    return { flaggedBands: bands, unscorablePoints: noisy };
  }, [minutes, threshold]);

  const maxMinute = Math.max(minutes.length - 1, 1);

  return (
    <div className="h-[300px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart
          data={minutes}
          margin={{ top: 12, right: 16, left: -12, bottom: 4 }}
          onClick={(state) => {
            if (!state || state.activeLabel === undefined) return;
            const idx = Number(state.activeLabel);
            if (!Number.isNaN(idx) && idx >= 0 && idx < minutes.length) {
              onSelectMinute(idx);
            }
          }}
        >
          <defs>
            <linearGradient id="probFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#2eb398" stopOpacity={0.22} />
              <stop offset="95%" stopColor="#2eb398" stopOpacity={0.02} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
          <XAxis
            dataKey="minute_index"
            type="number"
            domain={[0, maxMinute]}
            tickFormatter={(v) => formatMinuteOffset(Math.round(Number(v)))}
            tick={{ fontSize: 12, fill: "#64748b" }}
            tickLine={false}
            axisLine={{ stroke: "#e2e8f0" }}
            minTickGap={42}
          />
          <YAxis
            domain={[0, 1]}
            ticks={[0, 0.25, 0.5, 0.75, 1]}
            tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`}
            tick={{ fontSize: 12, fill: "#64748b" }}
            tickLine={false}
            axisLine={false}
          />

          {flaggedBands.map((band, idx) => (
            <ReferenceArea
              key={`${band.start}-${idx}`}
              x1={band.start}
              x2={Math.min(band.end, maxMinute)}
              y1={0}
              y2={1}
              fill="#ef4444"
              fillOpacity={0.11}
              ifOverflow="extendDomain"
            />
          ))}

          <ReferenceLine
            y={threshold}
            stroke="#ef4444"
            strokeWidth={1.5}
            strokeDasharray="5 4"
            label={{
              value: `Cutoff ${Math.round(threshold * 100)}%`,
              position: "insideTopRight",
              fill: "#dc2626",
              fontSize: 11,
              fontWeight: 500,
            }}
          />

          {selectedMinute !== null && (
            <ReferenceLine
              x={selectedMinute}
              stroke="#0f172a"
              strokeWidth={1.5}
              strokeDasharray="3 3"
            />
          )}

          <Tooltip
            cursor={{ stroke: "#94a3b8", strokeWidth: 1, strokeDasharray: "3 3" }}
            content={({ active, payload }) => {
              if (!active || !payload || !payload.length) return null;
              const point = payload[0]?.payload as MinutePoint | undefined;
              if (!point) return null;
              const flagged = point.quality_ok && point.apnea_prob >= threshold;
              return (
                <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs shadow-sm">
                  <div className="font-semibold text-slate-900">
                    Minute {point.minute_index} ({formatMinuteOffset(point.minute_index)})
                  </div>
                  <div className="mt-1 flex items-center justify-between gap-4 text-slate-600">
                    <span>Apnea probability</span>
                    <span className="font-mono font-medium text-slate-900">
                      {(point.apnea_prob * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="mt-0.5 flex items-center justify-between gap-4 text-slate-600">
                    <span>Signal quality</span>
                    <span
                      className={
                        point.quality_ok
                          ? "font-medium text-emerald-700"
                          : "font-medium text-slate-500"
                      }
                    >
                      {point.quality_ok ? "Scorable" : "Unscorable"}
                    </span>
                  </div>
                  <div className="mt-1 border-t border-slate-100 pt-1 text-[11px] font-medium">
                    {flagged ? (
                      <span className="text-red-600">Flagged apnea · click to inspect</span>
                    ) : point.quality_ok ? (
                      <span className="text-slate-500">Below cutoff · click to inspect</span>
                    ) : (
                      <span className="text-slate-500">Excluded from AHI · click to inspect</span>
                    )}
                  </div>
                </div>
              );
            }}
          />

          <Area
            type="monotone"
            dataKey="apnea_prob"
            stroke="#2eb398"
            strokeWidth={1.6}
            fill="url(#probFill)"
            isAnimationActive={false}
            activeDot={{ r: 4, fill: "#2eb398", stroke: "#ffffff", strokeWidth: 2 }}
          />

          <Scatter
            data={unscorablePoints}
            dataKey="marker"
            fill="#94a3b8"
            shape="circle"
            isAnimationActive={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
