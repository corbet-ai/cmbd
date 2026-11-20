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
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";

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
  execFile("chromium", [
    "--headless=new", "--no-sandbox", "--enable-unsafe-webgpu", "--enable-features=Vulkan",
    "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader", "--virtual-time-budget=250000", "--dump-dom", url,
  ], { encoding: "utf8", maxBuffer: 1 << 26 }, (err, stdout, stderr) => {
    const m = /<pre id="out">([^<]*)/.exec(stdout ?? "");
    console.log(m ? m[1] : `no result (${err?.message}): ${stderr?.slice(0, 300)}`);
    server.close();
  });
});
