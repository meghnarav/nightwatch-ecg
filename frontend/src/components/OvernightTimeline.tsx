"use client";

import { useMemo } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatMinuteOffset } from "@/lib/metrics";
import { MinuteResult } from "@/lib/types";

interface OvernightTimelineProps {
  minutes: MinuteResult[];
  lockedThreshold: number;
}

interface Band {
  start: number;
  end: number;
}

export function OvernightTimeline({
  minutes,
  lockedThreshold,
}: OvernightTimelineProps) {
  const { flaggedBands, unscorablePoints } = useMemo(() => {
    const bands: Band[] = [];
    const noisy: { minute_index: number; marker: number }[] = [];
    let current: Band | null = null;

    for (const m of minutes) {
      if (!m.quality_ok) {
        noisy.push({ minute_index: m.minute_index, marker: 0.03 });
        if (current) {
          bands.push(current);
          current = null;
        }
        continue;
      }
      if (m.flagged) {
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
  }, [minutes]);

  const maxMinute = Math.max(minutes.length - 1, 1);

  return (
    <div className="h-[290px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart
          data={minutes}
          margin={{ top: 12, right: 16, left: -12, bottom: 4 }}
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
            y={lockedThreshold}
            stroke="#ef4444"
            strokeWidth={1.5}
            strokeDasharray="5 4"
            label={{
              value: `Locked val threshold (${(lockedThreshold * 100).toFixed(0)}%)`,
              position: "insideTopRight",
              fill: "#dc2626",
              fontSize: 11,
              fontWeight: 500,
            }}
          />

          <Tooltip
            content={({ active, payload }) => {
              if (!active || !payload || !payload.length) return null;
              const point = payload[0]?.payload as MinuteResult | undefined;
              if (!point) return null;
              return (
                <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs shadow-sm">
                  <div className="font-semibold text-slate-900">
                    Minute {point.minute_index} ({formatMinuteOffset(point.minute_index)})
                  </div>
                  <div className="mt-1 flex items-center justify-between gap-4 text-slate-600">
                    <span>Apnea prob</span>
                    <span className="font-mono font-medium text-slate-900">
                      {(point.apnea_prob * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="mt-0.5 flex items-center justify-between gap-4 text-slate-600">
                    <span>Quality</span>
                    <span
                      className={
                        point.quality_ok
                          ? "font-medium text-emerald-700"
                          : "font-medium text-slate-500"
                      }
                    >
                      {point.quality_ok ? "Scorable" : `Rejected (${point.quality_reason})`}
                    </span>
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
