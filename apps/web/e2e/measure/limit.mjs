// HTTP/1.1 allows a browser about 6 connections per host. Open `streams` task pages (each holds an SSE
// connection), then load one more page from the same origin and time it.
// Usage: node e2e/measure/limit.mjs '{"chrome": "...", "web": "http://...", "tasks": ["id", ...], "probeTimeout": 15000}'
import { chromium } from "@playwright/test";

const config = JSON.parse(process.argv[2]);
const browser = await chromium.launch({ executablePath: config.chrome });
const context = await browser.newContext();
let streaming = 0;
for (const id of config.tasks) {
  const page = await context.newPage();
  try {
    await page.goto(`${config.web}/tasks/${id}`, { timeout: config.probeTimeout });
    await page.waitForFunction(() => Number(document.querySelector(".task")?.dataset.lastEvent) > 0, null, {
      timeout: config.probeTimeout,
    });
    streaming += 1;
  } catch {
    // this page itself is stuck behind the open streams
  }
}
const probe = await context.newPage();
const start = Date.now();
let loaded = true;
try {
  await probe.goto(`${config.web}/`, { timeout: config.probeTimeout });
  // the page HTML may come from a fresh connection, but the browser JS and its API calls queue behind the streams
  await probe.waitForFunction(() => document.querySelector("form button") !== null, null, {
    timeout: config.probeTimeout,
  });
  await probe.evaluate(() => fetch("/api/v1/repos").then((r) => r.status));
} catch {
  loaded = false;
}
const out = { pages: config.tasks.length, streaming, probeLoaded: loaded, probeMs: Date.now() - start };
await browser.close();
console.log(JSON.stringify(out));
