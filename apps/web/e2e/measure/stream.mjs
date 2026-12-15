// Opens one task page and measures it: React renders, long tasks, time to end, final DOM state.
// Usage: node e2e/measure/stream.mjs '{"chrome": "...", "url": "http://.../tasks/<id>?render=each", "timeout": 120000}'
import { chromium } from "@playwright/test";

const config = JSON.parse(process.argv[2]);
const browser = await chromium.launch({ executablePath: config.chrome });
const page = await browser.newPage();
await page.addInitScript(() => {
  window.__longTasks = [];
  new PerformanceObserver((list) => {
    for (const e of list.getEntries()) window.__longTasks.push(e.duration);
  }).observe({ type: "longtask", buffered: true });
});
const start = Date.now();
await page.goto(config.url);
const firstToken = config.firstTokenSelector
  ? page.waitForSelector(config.firstTokenSelector, { timeout: config.timeout }).then(() => Date.now() - start)
  : null;
let timedOut = false;
await page.waitForSelector('.task[data-ended="true"]', { timeout: config.timeout }).catch(() => {
  timedOut = true;
});
const out = await page.evaluate(() => {
  const task = document.querySelector(".task");
  return {
    connection: document.querySelector(".connection")?.textContent ?? "",
    renders: window.__taskRenders ?? 0,
    reconnects: window.__taskReconnects ?? 0,
    longTasks: window.__longTasks.length,
    longTaskMs: Math.round(window.__longTasks.reduce((a, b) => a + b, 0)),
    status: task.dataset.status,
    lastEvent: Number(task.dataset.lastEvent),
    answer: document.querySelector(".answer").textContent,
    timeline: [...document.querySelectorAll(".timeline li")].map((li) => li.textContent),
    activity: document.querySelector(".activity").textContent,
  };
});
out.seconds = (Date.now() - start) / 1000;
out.timedOut = timedOut;
if (firstToken) out.firstTokenMs = await firstToken;
await browser.close();
console.log(JSON.stringify(out));
