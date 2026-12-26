// Runs the project's own Python scoring code (backend/src/screening.py) in the visitor's browser.
// The ECG is never uploaded, and Python itself is served from this site, not a third party.
import { loadPyodide } from "./pyodide/pyodide.mjs";

const FILES = ["screening.py", "preprocess.py", "extract_rr_edr_v4.py", "best_model.npz", "best_model_meta.json"];

let python = null;

async function start() {
  const py = await loadPyodide({ indexURL: new URL("./pyodide/", import.meta.url).href });
  await py.loadPackage(["numpy", "scipy"]);
  await Promise.all(
    FILES.map(async (name) => {
      const res = await fetch(new URL(name, import.meta.url));
      if (!res.ok) throw new Error(`Could not download ${name}`);
      py.FS.writeFile(name, new Uint8Array(await res.arrayBuffer()));
    })
  );
  py.runPython("import sys; sys.path.insert(0, '.'); from screening import screen_in_browser");
  return py;
}

self.onmessage = async ({ data }) => {
  const { id, filename, bytes, sampleRate } = data;
  try {
    if (!python) {
      self.postMessage({ id, status: "Downloading Python, about 30 MB. This happens only the first time…" });
      python = start();
      python.catch(() => (python = null)); // a failed download can be retried
    }
    const py = await python;
    self.postMessage({ id, status: "Scoring each minute on your device…" });
    const raw = py.toPy(new Uint8Array(bytes));
    const screen = py.globals.get("screen_in_browser");
    const reply = JSON.parse(screen(".", filename, raw.tobytes ? raw.tobytes() : raw, sampleRate));
    raw.destroy();
    self.postMessage({ id, ...reply });
  } catch (err) {
    self.postMessage({ id, error: `Could not score this recording: ${err.message}` });
  }
};
