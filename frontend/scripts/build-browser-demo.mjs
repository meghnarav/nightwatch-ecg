// Builds the static, server-free dashboard into frontend/out (published on GitHub Pages).
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const frontend = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repo = resolve(frontend, "..");
const demo = resolve(frontend, "public/demo");

rmSync(demo, { recursive: true, force: true });
mkdirSync(demo, { recursive: true });
for (const file of [
  "frontend/browser-demo/worker.js",
  "backend/src/screening.py",
  "backend/src/preprocess.py",
  "backend/src/extract_rr_edr_v4.py",
  "models/m1/best_model.npz",
  "models/m1/best_model_meta.json",
]) {
  cpSync(resolve(repo, file), resolve(demo, file.split("/").pop()));
}

// Python for the browser: the core comes from npm (checked by package-lock.json), and the
// NumPy and SciPy wheels from Pyodide's CDN (checked by the hashes in that npm package).
const pyodide = resolve(frontend, "node_modules/pyodide");
mkdirSync(resolve(demo, "pyodide"));
for (const file of ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]) {
  cpSync(resolve(pyodide, file), resolve(demo, "pyodide", file));
}
const { version } = JSON.parse(readFileSync(resolve(pyodide, "package.json"), "utf8"));
const { packages } = JSON.parse(readFileSync(resolve(pyodide, "pyodide-lock.json"), "utf8"));
await Promise.all(
  ["numpy", "scipy"].map(async (name) => {
    const { file_name, sha256 } = packages[name];
    const res = await fetch(`https://cdn.jsdelivr.net/pyodide/v${version}/full/${file_name}`);
    if (!res.ok) throw new Error(`Could not download ${file_name} (${res.status})`);
    const wheel = Buffer.from(await res.arrayBuffer());
    if (createHash("sha256").update(wheel).digest("hex") !== sha256) throw new Error(`${file_name} failed its checksum`);
    writeFileSync(resolve(demo, "pyodide", file_name), wheel);
  })
);

const { status } = spawnSync("npx", ["next", "build"], {
  cwd: frontend,
  stdio: "inherit",
  env: { ...process.env, NEXT_PUBLIC_BROWSER_DEMO: "1" },
});
process.exit(status ?? 1);
