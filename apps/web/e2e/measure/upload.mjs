// 18f scenarios. Usage: node e2e/measure/upload.mjs '{"chrome": "...", "web": "...", "files": {...}, "scenario": "..."}'
//   upload    choose a file / drop a file / try bad files (client check) / bypass the client check (server check)
//   feedback  thumbs down with a comment on a finished task, then reload and read it back
import { readFileSync } from "node:fs";

import { chromium } from "@playwright/test";

const c = JSON.parse(process.argv[2]);
const browser = await chromium.launch({ executablePath: c.chrome });
const page = await browser.newPage();
const out = { scenario: c.scenario };
const status = () => page.locator(".diff [role=status]").textContent();

if (c.scenario === "upload") {
  await page.goto(`${c.web}/`);
  await page.locator('input[type="file"]').setInputFiles(c.files.good);
  await page.waitForURL(/\/tasks\//);
  out.chosenQuestion = await page.locator(".question").textContent();
  await page.waitForSelector('.task[data-ended="true"]');
  out.chosenStatus = await page.locator(".task").getAttribute("data-status");

  await page.goto(`${c.web}/`);
  const text = readFileSync(c.files.good, "utf8");
  await page.evaluate((content) => {
    const dt = new DataTransfer();
    dt.items.add(new File([content], "dropped.diff", { type: "text/x-diff" }));
    document.querySelector(".dropzone").dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true }));
  }, text);
  await page.waitForURL(/\/tasks\//, { timeout: 10000 }).catch(() => {});
  out.droppedUrl = page.url();
  out.droppedMessage = await status().catch(() => null);
  out.droppedQuestion = await page.locator(".question").textContent({ timeout: 5000 }).catch(() => null);
  out.droppedBody = (await page.locator("body").innerText().catch(() => "")).slice(0, 300);

  out.client = {};
  for (const [label, path] of Object.entries(c.files.bad)) {
    await page.goto(`${c.web}/`);
    await page.locator('input[type="file"]').setInputFiles(path);
    await page.waitForFunction(() => document.querySelector(".diff [role=status]")?.textContent);
    out.client[label] = await status();
  }
  // a client that skips the browser checks: the backend must say no on its own
  await page.goto(`${c.web}/`);
  out.server = await page.evaluate(async (files) => {
    const results = {};
    for (const [label, [name, content]] of Object.entries(files)) {
      const form = new FormData();
      form.append("diff", new File([content], name));
      const r = await fetch("/api/v1/repos/httpx/diff", { method: "POST", body: form });
      results[label] = [r.status, (await r.json()).detail ?? null];
    }
    return results;
  }, c.bypass);
} else if (c.scenario === "feedback") {
  await page.goto(`${c.web}/tasks/${c.task}`);
  await page.waitForSelector('.task[data-ended="true"]');
  await page.getByRole("button", { name: /没用/ }).click();
  await page.getByLabel("哪里不对").fill("漏了 AsyncClient.send");
  await page.getByRole("button", { name: "提交" }).click();
  await page.waitForFunction(() => document.querySelector(".feedback [role=status]")?.textContent?.includes("已记录"));
  await page.reload();
  await page.waitForFunction(() => document.querySelector('.feedback button[aria-pressed="true"]'));
  out.pressedAfterReload = await page.locator('.feedback button[aria-pressed="true"]').textContent();
  out.commentAfterReload = await page.getByLabel("哪里不对").inputValue();
}
await browser.close();
console.log(JSON.stringify(out));
