"use client";

import { KeyboardEvent, PointerEvent, useMemo } from "react";
import { clock, describeMinute } from "@/lib/night";
import { MinuteResult } from "@/lib/types";

interface Props {
  minutes: MinuteResult[];
  threshold: number;
  experts?: string;
  selected: number | null;
  onSelect: (minute: number) => void;
}

function columns(row: MinuteResult[], height: (m: MinuteResult) => number | null): string {
  return row
    .map((m, i) => {
      const h = height(m);
      return h === null ? "" : `M${i} 100V${100 - h}H${i + 1}V100Z`;
    })
    .join("");
}

function trace(row: MinuteResult[]): string {
  let d = "";
  row.forEach((m, i) => {
    if (!m.quality_ok) return;
    const y = 100 - m.apnea_prob * 100;
    d += i > 0 && row[i - 1].quality_ok ? `V${y}H${i + 1}` : `M${i} ${y}H${i + 1}`;
  });
  return d;
}

/** The night as strips of ECG paper, one hour per row. */
export function NightStrips({ minutes, threshold, experts, selected, onSelect }: Props) {
  const perRow = Math.min(60, Math.max(1, minutes.length));
  const rows = useMemo(() => {
    const out: MinuteResult[][] = [];
    for (let i = 0; i < minutes.length; i += perRow) out.push(minutes.slice(i, i + perRow));
    return out;
  }, [minutes, perRow]);

  const pick = (e: PointerEvent<HTMLDivElement>, row: number) => {
    const box = e.currentTarget.getBoundingClientRect();
    const i = Math.floor(((e.clientX - box.left) / box.width) * rows[row].length);
    onSelect(row * perRow + Math.min(rows[row].length - 1, Math.max(0, i)));
  };

  const onKeyDown = (e: KeyboardEvent) => {
    const now = selected ?? 0;
    const next = {
      ArrowRight: selected === null ? 0 : now + 1,
      ArrowLeft: now - 1,
      ArrowDown: now + perRow,
      ArrowUp: now - perRow,
      Home: 0,
      End: minutes.length - 1,
    }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    if (next >= 0 && next < minutes.length) onSelect(next);
  };

  return (
    <div className="strips">
      <div className="strip-row strip-head" aria-hidden="true">
        <span />
        <span className="strip-ticks">
          {perRow === 60 ? [0, 15, 30, 45].map((t) => <span key={t}>{t} min</span>) : <span>{perRow} min in all</span>}
        </span>
        <span>Flagged</span>
      </div>
      <div
        role="slider"
        tabIndex={0}
        aria-label="Minute of the recording"
        aria-valuemin={0}
        aria-valuemax={minutes.length - 1}
        aria-valuenow={selected ?? 0}
        aria-valuetext={describeMinute(minutes[selected ?? 0], threshold)}
        className="strip-stack"
        onKeyDown={onKeyDown}
      >
        {rows.map((row, r) => {
          const n = row.length;
          const here = selected !== null && Math.floor(selected / perRow) === r ? selected % perRow : null;
          return (
            <div className="strip-row" key={r}>
              <span className="strip-hour">{clock(r * perRow)}</span>
              <div className="strip-track">
                <div
                  className="strip-paper"
                  style={{
                    width: `${(n / perRow) * 100}%`,
                    backgroundSize: `${(500 / n).toFixed(4)}% 100%, 100% 25%`,
                    animationDelay: `${r * 55}ms`,
                  }}
                  onPointerMove={(e) => pick(e, r)}
                  onPointerDown={(e) => pick(e, r)}
                >
                  <svg viewBox={`0 0 ${n} 100`} preserveAspectRatio="none" aria-hidden="true">
                    <path className="s-gap" d={columns(row, (m) => (m.quality_ok ? null : 100))} />
                    <path
                      className="s-below"
                      d={columns(row, (m) => (m.quality_ok && !m.flagged ? m.apnea_prob * 100 : null))}
                    />
                    <path className="s-flag" d={columns(row, (m) => (m.flagged ? m.apnea_prob * 100 : null))} />
                    <path className="s-cutoff" d={`M0 ${100 - threshold * 100}H${n}`} />
                    <path className="s-trace" d={trace(row)} />
                    {here !== null && <path className="s-here" d={`M${here + 0.5} 0V100`} />}
                  </svg>
                </div>
                {experts && (
                  <svg className="strip-experts" viewBox="0 0 60 1" preserveAspectRatio="none" aria-hidden="true">
                    <path
                      d={row.map((_, i) => (experts[r * perRow + i] === "A" ? `M${i} 0H${i + 1}V1H${i}Z` : "")).join("")}
                    />
                  </svg>
                )}
              </div>
              <span className="strip-count">{row.filter((m) => m.flagged).length} min</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
