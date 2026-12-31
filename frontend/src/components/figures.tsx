"use client";

import { useState } from "react";
import example from "@/data/example.json";
import study from "@/data/study.json";
import night from "@/data/night.json";

const twoPlaces = (auc: number) => auc.toFixed(2);
const percent = (share: number) => `${Math.round(share * 100)}%`;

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
    ["Model", night.minutes.slice(0, total).map((m) => m.flagged)],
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
        One night, minute by minute, with apnea shown in red. The experts used breathing sensors, while the model used
        only the ECG. This participant does not appear to be in the training data. The two agree on 427 of 469 minutes,
        which is better than on most nights.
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
        Heart rate in beats per minute, from the night shown above. Each segment is taken from the middle of the longest
        continuous period that the experts labeled as that type.
      </figcaption>
    </figure>
  );
}

const METHODS = [
  ["Small heartbeat network", "Proposed model", study.auc.m1],
  ["Heartbeat network with predefined measurements", "", study.auc.m2],
  ["RR variability within the minute", "Single measurement, no machine learning", study.auc.rr_variability],
  ["Predefined measurements", "Baseline", study.auc.m0],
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
            <span className="methods-value">{twoPlaces(auc)}</span>
          </li>
        ))}
      </ol>
      <div className="methods-axis" aria-hidden="true">
        <span />
        <span>
          <span>0.5, chance</span>
          <span>1.0, perfect</span>
        </span>
      </div>
      <figcaption>
        Mean within-night AUC, for participants excluded from each method’s training. The two full-ECG networks were
        evaluated in an earlier stage and averaged slightly differently, so their comparison with the other methods is
        approximate.
      </figcaption>
    </figure>
  );
}

export function PeopleFigure() {
  const x = (auc: number) => (auc - 0.5) * 200;
  return (
    <figure className="people">
      <ul className="key">
        <li className="dot-old">Predefined measurements</li>
        <li className="dot-new">Heartbeat network</li>
      </ul>
      <ol>
        {study.groups.map((g, i) => (
          <li key={i} title={`${twoPlaces(g.m0)} to ${twoPlaces(g.m1)}`}>
            <span className="people-name">P{i + 1}</span>
            <span className="people-track">
              <span className="people-line" style={{ left: `${x(g.m0)}%`, width: `${x(g.m1) - x(g.m0)}%` }} />
              <span className="people-dot dot-old" style={{ left: `${x(g.m0)}%` }} />
              <span className="people-dot dot-new" style={{ left: `${x(g.m1)}%` }} />
            </span>
            <span className="methods-value">{twoPlaces(g.m1)}</span>
          </li>
        ))}
      </ol>
      <div className="people-axis" aria-hidden="true">
        <span />
        <span>
          <span>0.5, chance</span>
          <span>1.0</span>
        </span>
      </div>
      <figcaption>
        Within-night AUC for each participant (P1 to P15), from highest to lowest. The number on the right is for the heartbeat
        network. Participants were inferred from age, sex, height and weight, because the collection does not identify
        them.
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
        <span className="rates-label">Line of exact agreement</span>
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
      <p className="rates-x">Expert labels, minutes per hour</p>
      <p className="readout">
        {point
          ? `Recording ${point.record}: experts ${Math.round(point.true)}, model ${Math.round(point.pred)} minutes per hour.`
          : "Select a point to view that night."}
      </p>
      <figcaption>
        Minutes of each hour with apnea, for all 35 nights. Points below the line are nights that the model
        underestimated.
      </figcaption>
      <details>
        <summary>Show data as a table</summary>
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
  ["Complete model", study.full_m1_seed_42],
  ["Without R-peak amplitude", a.drop_edr],
  ["Without RR intervals", a.drop_rr],
  ["One minute of context instead of five", a.context_1min],
  ["Nine minutes of context instead of five", a.context_9min],
  ["Trained on 25% of participants", a.train_groups_25pct],
  ["Trained on 50% of participants", a.train_groups_50pct],
  ["Trained on 75% of participants", a.train_groups_75pct],
] as const;

export function ReliedOnTable() {
  return (
    <table className="relied">
      <thead>
        <tr>
          <th>Model version</th>
          <th>AUC</th>
        </tr>
      </thead>
      <tbody>
        {RELIED_ON.map(([label, auc]) => (
          <tr key={label}>
            <td>{label}</td>
            <td>{twoPlaces(auc)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const TEST_NIGHTS = [
  ["New participants", study.test_nights.new_people],
  ["Participants probably in training", study.test_nights.seen_people],
  ["All 35 nights", study.test_nights.all],
] as const;

export function TestNightsTable() {
  return (
    <figure>
      <div className="wide-table">
        <table>
          <thead>
            <tr>
              <th>Measure</th>
              {TEST_NIGHTS.map(([label, g]) => (
                <th key={label}>
                  {label}
                  <small>
                    {g.nights} nights, {g.people} participants
                  </small>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(
              [
                ["AUC, model", (g) => twoPlaces(g.auc)],
                ["AUC, RR variability alone", (g) => twoPlaces(g.rr_variability)],
                ["Sensitivity", (g) => percent(g.sensitivity)],
                ["Specificity", (g) => percent(g.specificity)],
              ] as [string, (g: (typeof TEST_NIGHTS)[number][1]) => string][]
            ).map(([label, value]) => (
              <tr key={label}>
                <td>{label}</td>
                {TEST_NIGHTS.map(([group, g]) => (
                  <td key={group}>{value(g)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption>
        AUC is calculated only for nights with at least 30 apnea minutes, from 5 new participants and 10 others.
        “Probably in training” means that a training night has the same sex and nearly the same age, height and weight.
      </figcaption>
    </figure>
  );
}
