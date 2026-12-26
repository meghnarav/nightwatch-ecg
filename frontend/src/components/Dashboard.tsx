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

function Answer({ source, result }: Shown) {
  const { flagged_minutes: flagged, scorable_minutes: scored, unscorable_minutes: skipped } = result;
  const unsure = result.signal_quality?.reliable === false;
  return (
    <div className={unsure ? "unsure" : undefined}>
      {unsure && (
        <section className="caution" role="alert">
          <h2>Don&rsquo;t trust this result. The signal looks unreliable.</h2>
          <ul>
            {result.signal_quality?.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </section>
      )}
      <p className="source">{source}</p>
      {scored === 0 ? (
        <h2 className="answer">No minute of this recording could be scored</h2>
      ) : (
        <h2 className="answer">
          <strong>
            {flagged} of {scored}
          </strong>{" "}
          scored minutes look like apnea
        </h2>
      )}
      <p className="lede">
        {result.apnea_minutes_per_hour !== null &&
          `That is about ${Math.round(result.apnea_minutes_per_hour)} minutes in every scored hour. `}
        {skipped > 0 && `Another ${skipped} ${skipped === 1 ? "minute was" : "minutes were"} too noisy to score.`}
      </p>
    </div>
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
        if (active) setShown((now) => now ?? { source: "Example night, scored in advance", result: { ...result, job_id: "x01" } });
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
    <div className="page">
      <header className="masthead">
        <h1>Nightwatch</h1>
        <p>Finds the minutes of an overnight ECG that look like sleep apnea. Research prototype, not for clinical use.</p>
        <a href={REPO}>Code and study results</a>
      </header>

      <main>
        <div className="top">
          {shown ? <Answer {...shown} /> : <p className="source">Loading an example night…</p>}

          <div className="controls">
            {BROWSER_DEMO ? (
              <>
                <button
                  type="button"
                  className="main"
                  disabled={busy}
                  onClick={() => score("Example night, just scored on your device", 100, () => fetchExample("x01"))}
                >
                  Score the example night live
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => score("Example with a bad signal", 100, () => fetchExample("b03"))}
                >
                  Try a recording with a bad signal
                </button>
              </>
            ) : (
              <button type="button" className="main" disabled={busy} onClick={() => score("Synthetic 5-minute sample", 100, loadSyntheticSample)}>
                Score a 5-minute sample
              </button>
            )}
            <div className="own">
              <div className="own-row">
                <label className={busy ? "file off" : "file"}>
                  Open your own ECG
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
                  recorded at
                  <input type="number" min={1} value={sampleRate} onChange={(e) => setSampleRate(e.target.value)} />
                  Hz
                </label>
              </div>
              <p className="note">
                One lead, 100 samples a second, as .csv or .npy.
                {BROWSER_DEMO && " It is scored on this device and never uploaded."}
              </p>
            </div>
            <p className={error ? "status bad" : "status"} role="status">
              {error || status}
            </p>
          </div>
        </div>

        {result && result.minutes.length > 0 && (
          <section className={busy ? "night waiting" : "night"} aria-label="The night, minute by minute">
            <div className="readout-row">
              <p className="readout">
                {selected === null
                  ? "Point at any minute to read it."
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
            <h2>How far to trust it</h2>
            <p>
              The model never sees the ECG itself, only the time between heartbeats and how beat height rises and falls with
              breathing. In our study of 35 recordings, given one apnea minute and one normal minute from the same
              night, it ranked them correctly about 88% of the time.
            </p>
            <p>
              So single minutes are often wrong, and the overall pattern is more useful than any one of them. Apnea minutes per
              hour are also not the AHI score a sleep clinic reports.
            </p>
          </section>
        </div>
      </main>

      <footer className="note">
        The example recordings, x01 and b03, come from the{" "}
        <a href="https://physionet.org/content/apnea-ecg/1.0.0/">PhysioNet Apnea-ECG Database</a> and are shared under the{" "}
        <a href="https://opendatacommons.org/licenses/by/1-0/">Open Data Commons Attribution License</a>. The model was not
        trained on x01. It was trained on b03, which is here only to show the warning.
      </footer>
    </div>
  );
}
