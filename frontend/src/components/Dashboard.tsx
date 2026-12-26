"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { BASE_PATH, BROWSER_DEMO, fetchExample, screenInBrowser } from "@/lib/browserDemo";
import { clock, describeMinute, flaggedStretches } from "@/lib/night";
import { JobResponse, ScreeningResult } from "@/lib/types";
import { NightStrips } from "./NightStrips";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");
const REPO = "https://github.com/meghnarav/nightwatch-ecg";

interface Shown {
  source: string;
  result: ScreeningResult;
}

async function scoreWithApi(file: File, sampleRate: number, onStatus: (s: string) => void): Promise<ScreeningResult> {
  onStatus("Uploading the recording…");
  const form = new FormData();
  form.append("file", file);
  form.append("sample_rate", String(sampleRate));
  const res = await fetch(`${API_BASE}/api/v1/jobs`, { method: "POST", body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(typeof err.detail === "string" ? err.detail : `The upload failed (${res.status}).`);
  }
  const { job_id } = (await res.json()) as { job_id: string };
  onStatus("Scoring each minute…");
  // Full nights can take minutes on a slow machine; give up after about 5.
  for (let attempt = 0; attempt < 375; attempt += 1) {
    const poll = await fetch(`${API_BASE}/api/v1/jobs/${job_id}`);
    if (!poll.ok) throw new Error("Lost contact with the scoring service. Try again.");
    const job = (await poll.json()) as JobResponse;
    if (job.status === "failed") throw new Error(job.error || "Scoring failed.");
    if (job.status === "completed" && job.result) return job.result;
    await new Promise((r) => setTimeout(r, 800));
  }
  throw new Error("Scoring took longer than 5 minutes. Check that the worker is running.");
}

function saveResult({ result }: Shown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `nightwatch_${result.job_id}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function duration(minutes: number): string {
  const h = Math.floor(minutes / 60);
  return h > 0 ? `${h} h ${minutes % 60} min` : `${minutes} min`;
}

function Report({ source, result }: Shown) {
  const { flagged_minutes: flagged, scorable_minutes: scored, unscorable_minutes: skipped } = result;
  const quality = result.signal_quality;
  const longest = flaggedStretches(result.minutes)[0];
  return (
    <section aria-label="Report">
      <div className="report-head">
        <h2>Overnight apnea screening</h2>
        <p>{source}</p>
      </div>
      {quality?.reliable === false && (
        <div className="caution" role="alert">
          <h3>Unreliable signal. Do not rely on this result.</h3>
          <ul>
            {quality.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}
      <p className="finding">
        {scored === 0
          ? "No minute of this recording could be scored."
          : `${flagged} of ${scored} scored minutes (${Math.round((flagged / scored) * 100)}%) look like apnea.`}
      </p>
      <div className="facts">
        <dl>
          <div>
            <dt>Flagged minutes per scored hour</dt>
            <dd>{result.apnea_minutes_per_hour === null ? "Not available" : Math.round(result.apnea_minutes_per_hour)}</dd>
          </div>
          <div>
            <dt>Longest flagged stretch</dt>
            <dd>{longest ? `${longest.length} min, from ${clock(longest.start)}` : "None"}</dd>
          </div>
          <div>
            <dt>Minutes not scored</dt>
            <dd>{skipped}</dd>
          </div>
        </dl>
        <dl>
          <div>
            <dt>Recording length</dt>
            <dd>{duration(result.total_minutes)}</dd>
          </div>
          <div>
            <dt>Signal quality</dt>
            <dd>{!quality ? "Not checked" : quality.reliable ? "No problems found" : "Unreliable"}</dd>
          </div>
          <div>
            <dt>Model and cutoff</dt>
            <dd>
              {result.model_version}, {Math.round(result.locked_threshold * 100)}%
            </dd>
          </div>
        </dl>
      </div>
    </section>
  );
}

export function Dashboard() {
  const [shown, setShown] = useState<Shown | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [sampleRate, setSampleRate] = useState("100");

  // Open on a finished example instead of an empty page.
  useEffect(() => {
    let active = true;
    fetch(`${BASE_PATH}/examples/x01.json`)
      .then((res) => (res.ok ? (res.json() as Promise<ScreeningResult>) : Promise.reject()))
      .then((result) => {
        if (active) setShown((now) => now ?? { source: "Example recording x01, scored in advance", result: { ...result, job_id: "x01" } });
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (BROWSER_DEMO) return;
    fetch(`${API_BASE}/api/v1/health`)
      .then((res) => {
        if (!res.ok) throw new Error();
      })
      .catch(() => setError("The scoring service isn’t running. Start it with “docker compose up”, then reload."));
  }, []);

  const score = useCallback(async (source: string, rate: number, load: () => Promise<File>) => {
    setBusy(true);
    setError("");
    setStatus("Getting the recording…");
    try {
      if (!Number.isFinite(rate) || rate <= 0) throw new Error("Enter the sample rate your ECG was recorded at.");
      const file = await load();
      const result = await (BROWSER_DEMO ? screenInBrowser : scoreWithApi)(file, rate, setStatus);
      setShown({ source, result });
      setSelected(null);
      setStatus("Done.");
    } catch (err) {
      setStatus("");
      setError(err instanceof TypeError ? "Couldn’t connect. Check your connection and try again." : (err as Error).message);
    } finally {
      setBusy(false);
    }
  }, []);

  const loadSyntheticSample = async () => {
    const res = await fetch(`${API_BASE}/api/v1/sample`);
    if (!res.ok) throw new Error("Couldn’t load the sample.");
    const sample = (await res.json()) as { filename: string; samples: number[] };
    return new File([sample.samples.join(",")], sample.filename, { type: "text/csv" });
  };

  const result = shown?.result;
  const stretches = useMemo(() => (result ? flaggedStretches(result.minutes).slice(0, 5) : []), [result]);

  return (
    <>
      <header className="masthead">
        <div className="wrap">
          <h1>Nightwatch ECG</h1>
          <p>Research prototype. Not for clinical use.</p>
          <a href={REPO}>Code and study results</a>
        </div>
      </header>

      <main className="wrap">
        <section className="toolbar" aria-label="Choose a recording">
          <div className="controls">
            {BROWSER_DEMO ? (
              <>
                <button
                  type="button"
                  className="main"
                  disabled={busy}
                  onClick={() => score("Example recording x01, scored on this device", 100, () => fetchExample("x01"))}
                >
                  Score example night
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => score("Example recording b03, scored on this device", 100, () => fetchExample("b03"))}
                >
                  Score poor-signal example
                </button>
              </>
            ) : (
              <button type="button" className="main" disabled={busy} onClick={() => score("Synthetic 5-minute sample", 100, loadSyntheticSample)}>
                Score 5-minute sample
              </button>
            )}
            <div className="own">
              <label className={busy ? "file off" : "file"}>
                Open ECG file
                <input
                  type="file"
                  accept=".csv,.npy"
                  disabled={busy}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = "";
                    if (file) score(file.name, Number(sampleRate), async () => file);
                  }}
                />
              </label>
              <label>
                Sample rate
                <input type="number" min={1} value={sampleRate} onChange={(e) => setSampleRate(e.target.value)} />
                Hz
              </label>
            </div>
          </div>
          <p className={error ? "status bad" : "status"} role="status">
            {error || status || (
              <>
                Files: one lead, 100 Hz, .csv or .npy.
                {BROWSER_DEMO && " Scored on this device and never uploaded."}
              </>
            )}
          </p>
        </section>

        {shown ? <Report {...shown} /> : <p className="loading">Loading the example recording…</p>}

        {result && result.minutes.length > 0 && (
          <section className={busy ? "night waiting" : "night"} aria-label="Minute by minute">
            <h2>Minute by minute</h2>
            <div className="readout-row">
              <p className="readout">
                {selected === null
                  ? "Select a minute to read its score."
                  : describeMinute(result.minutes[selected], result.locked_threshold)}
              </p>
              <ul className="key">
                <li style={{ "--swatch": "var(--flag)" } as React.CSSProperties}>Flagged</li>
                <li style={{ "--swatch": "var(--below)" } as React.CSSProperties}>Below the cutoff</li>
                <li style={{ "--swatch": "var(--gap)" } as React.CSSProperties}>Not scored</li>
                <li className="cutoff">Cutoff, {Math.round(result.locked_threshold * 100)}%</li>
              </ul>
            </div>
            <NightStrips
              key={`${shown?.source}-${result.job_id}`}
              minutes={result.minutes}
              threshold={result.locked_threshold}
              selected={selected}
              onSelect={setSelected}
            />
          </section>
        )}

        <div className="below">
          <section>
            <h2>Longest flagged stretches</h2>
            {stretches.length === 0 ? (
              <p>No minutes were flagged.</p>
            ) : (
              <ol className="stretches">
                {stretches.map(({ start, length }) => (
                  <li key={start}>
                    <button type="button" className="plain" onClick={() => setSelected(start)}>
                      <span>
                        {clock(start)} to {clock(start + length)}
                      </span>
                      <span>{length} min</span>
                    </button>
                  </li>
                ))}
              </ol>
            )}
            {shown && (
              <p className="save">
                <button type="button" className="plain" onClick={() => saveResult(shown)}>
                  Save the full result (JSON)
                </button>
              </p>
            )}
          </section>
          <section>
            <h2>Interpretation and limits</h2>
            <p>
              The model works from the time between heartbeats and from how beat height changes with breathing. In our study
              of 35 recordings, given one apnea minute and one normal minute from the same night, it ranked them correctly
              about 88% of the time.
            </p>
            <p>
              Single minutes are often wrong, so read the overall pattern. Flagged minutes per hour are not the AHI that a
              sleep clinic reports.
            </p>
          </section>
        </div>
      </main>

      <footer className="wrap">
        The example recordings, x01 and b03, come from the{" "}
        <a href="https://physionet.org/content/apnea-ecg/1.0.0/">PhysioNet Apnea-ECG Database</a> and are shared under the{" "}
        <a href="https://opendatacommons.org/licenses/by/1-0/">Open Data Commons Attribution License</a>. The model was not
        trained on x01. It was trained on b03, which is here only to show the warning.
      </footer>
    </>
  );
}
