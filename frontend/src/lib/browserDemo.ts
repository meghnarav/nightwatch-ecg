import { ScreeningResult } from "./types";

/** True on the public site, where the model runs in the visitor's browser. */
export const BROWSER_DEMO = process.env.NEXT_PUBLIC_BROWSER_DEMO === "1";
export const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH || "";
const MAX_FILE_BYTES = 64 * 1024 * 1024;

interface Reply {
  id: number;
  status?: string;
  result?: Omit<ScreeningResult, "job_id">;
  error?: string;
}

let worker: Worker | null = null;
let lastId = 0;

export async function fetchExample(record: string): Promise<File> {
  const res = await fetch(`${BASE_PATH}/examples/${record}.npz`);
  if (!res.ok) throw new Error("The example could not be downloaded. Check your connection and try again.");
  return new File([await res.blob()], `${record}.npz`);
}

export async function screenInBrowser(
  file: File,
  sampleRate: number,
  onStatus: (status: string) => void
): Promise<ScreeningResult> {
  if (file.size > MAX_FILE_BYTES) throw new Error("The file is over the 64 MB limit.");
  const bytes = await file.arrayBuffer();
  const active = (worker ??= new Worker(`${BASE_PATH}/demo/worker.js`, { type: "module" }));
  const id = ++lastId;
  return new Promise((resolve, reject) => {
    const finish = () => {
      active.removeEventListener("message", onMessage);
      active.removeEventListener("error", onError);
    };
    const onMessage = ({ data }: MessageEvent<Reply>) => {
      if (data.id !== id) return;
      if (data.status) return onStatus(data.status);
      finish();
      if (data.result) resolve({ job_id: file.name.replace(/\.\w+$/, ""), ...data.result });
      else reject(new Error(data.error || "Scoring failed."));
    };
    const onError = () => {
      finish();
      worker = null;
      reject(new Error("The model could not start in this browser. Try a recent version of Chrome, Firefox or Safari."));
    };
    active.addEventListener("message", onMessage);
    active.addEventListener("error", onError);
    active.postMessage({ id, filename: file.name.toLowerCase(), bytes, sampleRate }, [bytes]);
  });
}
