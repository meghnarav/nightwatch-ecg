"use client";

import { useState } from "react";
import example from "@/data/example.json";
import study from "@/data/study.json";
import night from "@/data/night.json";

const of100 = (auc: number) => Math.round(auc * 100);

/** Runs of true values as rectangles on a 0 to 100 tall strip. */
function runs(on: boolean[]): string {
  let d = "";
  for (let i = 0; i < on.length; i += 1) {
    if (!on[i]) continue;
    let end = i;
    while (on[end + 1]) end += 1;
    d += `M${i} 0H${end + 1}V100H${i}Z`;
    i = end;
  }
  return d;
}

/** One night, as marked by the experts and by the model. */
export function NightFigure() {
  const total = example.experts.length;
  const rows = [
    ["Experts", [...example.experts].map((c) => c === "A")],
    ["Our model", night.minutes.slice(0, total).map((m) => m.flagged)],
  ] as const;
  const hours = Array.from({ length: Math.floor(total / 60) + 1 }, (_, h) => h);
  return (
    <figure className="night-figure">
      {rows.map(([label, on]) => (
        <div className="night-row" key={label}>
          <span>{label}</span>
          <svg viewBox={`0 0 ${total} 100`} preserveAspectRatio="none" aria-hidden="true">
            <path d={runs([...on])} />
          </svg>
        </div>
      ))}
      <div className="night-row night-axis" aria-hidden="true">
        <span />
        <div>
          {hours.map((h) => (
            <span key={h} style={{ left: `${((h * 60) / total) * 100}%` }}>
              {h === 0 ? "Start" : `${h} h`}
            </span>
          ))}
        </div>
      </div>
      <figcaption>
        One person’s night, minute by minute, with apnea in red. The experts used breathing sensors. Our model had only the
        heartbeat, and had not learned from this person. They agree on 427 of 469 minutes, which is better than on most
        nights.
      </figcaption>
    </figure>
  );
}

const LOW = 60;
const HIGH = 140;

function HeartRate({ title, beats, children }: { title: string; beats: number[][]; children?: React.ReactNode }) {
  const d = beats.map(([t, bpm], i) => `${i ? "L" : "M"}${t} ${HIGH - bpm}`).join("");
  return (
    <div className="hr">
      <h4>{title}</h4>
      <div className="hr-plot">
        <div className="hr-scale" aria-hidden="true">
          {[140, 120, 100, 80, 60].map((v) => (
            <span key={v} style={{ top: `${((HIGH - v) / (HIGH - LOW)) * 100}%` }}>
              {v}
            </span>
          ))}
        </div>
        <div className="hr-paper">
          <svg viewBox={`0 0 240 ${HIGH - LOW}`} preserveAspectRatio="none" aria-hidden="true">
            <path d={d} />
          </svg>
          {children}
        </div>
      </div>
    </div>
  );
}

/** Heart rate in a calm stretch and in an apnea stretch of the same night. */
export function BeatsFigure() {
  return (
    <figure>
      <HeartRate title="Four minutes without apnea" beats={example.calm.beats} />
      <HeartRate title="Four minutes with apnea" beats={example.apnea.beats}>
        <span className="hr-note" style={{ left: "31%", top: "27%" }}>
          speeds up
        </span>
        <span className="hr-note" style={{ left: "41%", top: "68%" }}>
          slows down
        </span>
      </HeartRate>
      <figcaption>
        Heart rate in beats per minute, from the same person and night as above. Each stretch comes from the middle of the
        experts’ longest unbroken run of that kind.
      </figcaption>
    </figure>
  );
}

const METHODS = [
  ["Small network on heartbeats", "Our model", study.auc.m1],
  ["The same, plus hand-made measurements", "", study.auc.m2],
  ["Heartbeat variation in that minute", "One measurement, no learning", study.auc.rr_variability],
  ["Hand-made measurements", "Our starting point", study.auc.m0],
  ["Network on one minute of full ECG", "", study.auc.resnet1d],
  ["Network on five minutes of full ECG", "", study.auc.cnn_bilstm],
] as const;

export function MethodsFigure() {
  return (
    <figure className="methods">
      <ol>
        {METHODS.map(([label, note, auc], i) => (
          <li key={label} className={i === 0 ? "ours" : undefined}>
            <span className="methods-name">
              {label}
              {note && <small>{note}</small>}
            </span>
            <span className="methods-track" aria-hidden="true">
              <span style={{ width: `${(auc - 0.5) * 200}%` }} />
            </span>
            <span className="methods-value">{of100(auc)}</span>
          </li>
        ))}
      </ol>
      <div className="methods-axis" aria-hidden="true">
        <span />
        <span>
          <span>50, guessing</span>
          <span>100, always right</span>
        </span>
      </div>
      <figcaption>
        Correct choices out of 100, on people each method had not learned from. The two full-ECG networks were scored in an
        earlier round and averaged slightly differently, so compare them only roughly with the rest.
      </figcaption>
    </figure>
  );
}

export function PeopleFigure() {
  const x = (auc: number) => (auc - 0.5) * 200;
  return (
    <figure className="people">
      <ul className="key">
        <li className="dot-old">Hand-made measurements</li>
        <li className="dot-new">Heartbeat network</li>
      </ul>
      <ol>
        {study.groups.map((g, i) => (
          <li key={i} title={`${of100(g.m0)} to ${of100(g.m1)}`}>
            <span className="people-name">Person {i + 1}</span>
            <span className="people-track">
              <span className="people-line" style={{ left: `${x(g.m0)}%`, width: `${x(g.m1) - x(g.m0)}%` }} />
              <span className="people-dot dot-old" style={{ left: `${x(g.m0)}%` }} />
              <span className="people-dot dot-new" style={{ left: `${x(g.m1)}%` }} />
            </span>
            <span className="methods-value">{of100(g.m1)}</span>
          </li>
        ))}
      </ol>
      <div className="people-axis" aria-hidden="true">
        <span />
        <span>
          <span>50, guessing</span>
          <span>100</span>
        </span>
      </div>
      <figcaption>
        Correct choices out of 100 for each person, best first. The number on the right is the heartbeat network’s. People
        are our best guess from age, sex, height and weight, as the collection doesn’t name them.
      </figcaption>
    </figure>
  );
}

export function RatesFigure() {
  const [at, setAt] = useState<number | null>(null);
  const point = at === null ? null : study.rates[at];
  const place = (v: number) => (v / 60) * 100;
  return (
    <figure className="rates">
      <p className="rates-y">Model’s estimate, minutes per hour</p>
      <div className="rates-plot" onPointerLeave={() => setAt(null)}>
        {[0, 20, 40, 60].map((v) => (
          <span key={`y${v}`} className="rates-tick-y" style={{ bottom: `${place(v)}%` }}>
            {v}
          </span>
        ))}
        {[0, 20, 40, 60].map((v) => (
          <span key={`x${v}`} className="rates-tick-x" style={{ left: `${place(v)}%` }}>
            {v}
          </span>
        ))}
        <svg viewBox="0 0 60 60" preserveAspectRatio="none" aria-hidden="true">
          <path className="rates-grid" d="M0 20H60M0 40H60M20 0V60M40 0V60" />
          <path className="rates-perfect" d="M0 60L60 0" />
        </svg>
        <span className="rates-label">Perfect estimates fall on this line</span>
        {study.rates.map((r, i) => (
          <span
            key={r.record}
            className={at === i ? "rates-dot on" : "rates-dot"}
            style={{ left: `${place(r.true)}%`, bottom: `${place(r.pred)}%` }}
            onPointerEnter={() => setAt(i)}
            onPointerDown={() => setAt(i)}
          />
        ))}
      </div>
      <p className="rates-x">Experts’ answer, minutes per hour</p>
      <p className="readout">
        {point
          ? `Recording ${point.record}: experts ${Math.round(point.true)}, model ${Math.round(point.pred)} minutes per hour.`
          : "Point at a dot to read that night."}
      </p>
      <figcaption>
        Minutes of each hour with apnea, for all 35 nights. Dots below the line are nights the model underestimated.
      </figcaption>
      <details>
        <summary>Show these numbers as a table</summary>
        <div className="scroll-table">
          <table>
            <thead>
              <tr>
                <th>Recording</th>
                <th>Experts</th>
                <th>Model</th>
              </tr>
            </thead>
            <tbody>
              {study.rates.map((r) => (
                <tr key={r.record}>
                  <td>{r.record}</td>
                  <td>{r.true.toFixed(1)}</td>
                  <td>{r.pred.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

const a = study.ablations;
const RELIED_ON = [
  ["Everything in place", study.full_m1_seed_42],
  ["Without the height of each beat", a.drop_edr],
  ["Without the time between beats", a.drop_rr],
  ["Seeing one minute at a time instead of five", a.context_1min],
  ["Seeing nine minutes at a time", a.context_9min],
  ["Learning from a quarter of the people", a.train_groups_25pct],
  ["Learning from half of the people", a.train_groups_50pct],
  ["Learning from three quarters of the people", a.train_groups_75pct],
] as const;

export function ReliedOnTable() {
  return (
    <table className="relied">
      <thead>
        <tr>
          <th>What we changed</th>
          <th>Correct out of 100</th>
        </tr>
      </thead>
      <tbody>
        {RELIED_ON.map(([label, auc]) => (
          <tr key={label}>
            <td>{label}</td>
            <td>{of100(auc)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const TEST_NIGHTS = [
  ["New people", study.test_nights.new_people],
  ["People it had probably met", study.test_nights.seen_people],
  ["All 35 nights", study.test_nights.all],
] as const;

export function TestNightsTable() {
  return (
    <figure>
      <div className="wide-table">
        <table>
          <thead>
            <tr>
              <th>Out of 100</th>
              {TEST_NIGHTS.map(([label, g]) => (
                <th key={label}>
                  {label}
                  <small>
                    {g.nights} nights, {g.people} people
                  </small>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(
              [
                ["Right choice between two minutes", (g) => g.auc],
                ["The same, simple measurement", (g) => g.rr_variability],
                ["Apnea minutes caught", (g) => g.sensitivity],
                ["Normal minutes wrongly flagged", (g) => 1 - g.specificity],
              ] as [string, (g: (typeof TEST_NIGHTS)[number][1]) => number][]
            ).map(([label, value]) => (
              <tr key={label}>
                <td>{label}</td>
                {TEST_NIGHTS.map(([group, g]) => (
                  <td key={group}>{of100(value(g))}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption>
        The first two rows use only nights with at least 30 apnea minutes: 5 new people and 10 others. “Probably met” means
        another night in training has the same sex and nearly the same age, height and weight.
      </figcaption>
    </figure>
  );
}
