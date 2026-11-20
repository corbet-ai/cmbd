// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

// Runs test/browser.html in headless Chromium and prints its JSON result.
//   CMBD_WEB_MODELS=<dir> node test/browser.mjs "dtype=q4f16&device=webgpu&n=50"
// Needs `chromium` on PATH. On a machine without a GPU the only WebGPU adapter
// is SwiftShader (no shader-f16), so only device=wasm with dtype=fp16 can pass;
// run with a real GPU to exercise q4f16 on WebGPU. Timings are only meaningful
// on real hardware (virtual time is used so that long runs can finish).

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

// CMBD_WEB_GPU=real uses the machine GPU through Vulkan (ANGLE); verified on an
// AMD RDNA2 card (RADV) where it exposes shader-f16. The default is SwiftShader.
const gpuFlags = process.env.CMBD_WEB_GPU === "real"
  ? ["--enable-features=Vulkan,UseSkiaRenderer", "--use-gl=angle", "--use-angle=vulkan", "--disable-vulkan-surface"]
  : ["--enable-features=Vulkan", "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader"];
const here = path.dirname(fileURLToPath(import.meta.url));
const pkg = path.resolve(here, "..");
const roots = {
  "/pkg/": pkg,
  "/models/": path.resolve(process.env.CMBD_WEB_MODELS ?? "."),
  "/fixtures/": path.resolve(pkg, "../../fixtures"),
};
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split("?")[0]);
  if (u === "/test.html") { res.writeHead(200, { "content-type": "text/html" }); res.end(fs.readFileSync(path.join(here, "browser.html"))); return; }
  for (const [prefix, dir] of Object.entries(roots)) {
    if (!u.startsWith(prefix)) continue;
    const f = path.join(dir, u.slice(prefix.length));
    if (f.startsWith(dir) && fs.existsSync(f) && fs.statSync(f).isFile()) {
      const type = f.endsWith(".js") || f.endsWith(".mjs") ? "text/javascript" : f.endsWith(".wasm") ? "application/wasm" : "application/octet-stream";
      res.writeHead(200, { "content-type": type, "content-length": fs.statSync(f).size });
      fs.createReadStream(f).pipe(res);
      return;
    }
  }
  res.writeHead(404).end();
}).listen(0, "127.0.0.1", () => {
  const url = `http://127.0.0.1:${server.address().port}/test.html?${process.argv[2] ?? "dtype=fp16&device=wasm&n=5"}`;
  // Real time, driven over the DevTools protocol (a virtual-time dump finishes before GPU work does).
  const port = 9300 + Math.floor(Math.random() * 500);
  const dir = fs.mkdtempSync(path.join(process.env.TMPDIR ?? "/var/tmp", "cmbd-chromium-"));
  const child = spawn("chromium", [
    "--headless=new", "--no-sandbox", "--enable-unsafe-webgpu", `--remote-debugging-port=${port}`,
    `--user-data-dir=${dir}`, ...gpuFlags, url,
  ], { stdio: "ignore" });
  const done = (msg) => { console.log(msg); child.kill(); server.close(); setTimeout(() => { try { fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch {} }, 1000); };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  (async () => {
    let target;
    for (let i = 0; i < 40 && !target; i++) {
      await sleep(500);
      try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch {}
    }
    if (!target) return done("no browser page");
    const ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener("open", r));
    let id = 0;
    const pending = new Map();
    ws.addEventListener("message", (m) => { const d = JSON.parse(m.data); pending.get(d.id)?.(d); });
    const evalText = () => new Promise((r) => {
      const n = ++id; pending.set(n, r);
      ws.send(JSON.stringify({ id: n, method: "Runtime.evaluate", params: { expression: 'document.getElementById("out")?.textContent' } }));
    });
    const limit = Number(process.env.CMBD_WEB_TIMEOUT_S ?? 280);
    for (let t = 0; t < limit; t++) {
      const r = (await evalText()).result?.result?.value;
      if (r && r !== "pending") return done(r);
      await sleep(1000);
    }
    done("timeout: still pending");
  })();
});
