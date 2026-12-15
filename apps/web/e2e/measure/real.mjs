// One real-model task through the UI. Usage: node e2e/measure/real.mjs '{"chrome": "...", "web": "...", "scenario": "ask"|"diff"|"approve", ...}'
import { chromium } from "@playwright/test";

const c = JSON.parse(process.argv[2]);
const browser = await chromium.launch({ executablePath: c.chrome });
const page = await browser.newPage();
const out = { scenario: c.scenario };
const start = Date.now();
await page.goto(`${c.web}/`);
if (c.scenario === "diff") {
  await page.locator('input[type="file"]').setInputFiles(c.file);
} else {
  await page.locator("#question").fill(c.question);
  await page.getByRole("button", { name: /提交/ }).click();
}
await page.waitForURL(/\/tasks\//, { timeout: 60000 });
out.task = page.url().split("/").pop();
out.question = await page.locator(".question").textContent();
await page
  .waitForFunction(() => (document.querySelector(".answer")?.textContent ?? "").length > 0, null, { timeout: 300000 })
  .then(() => (out.firstTextS = (Date.now() - start) / 1000))
  .catch(() => {});
if (c.scenario === "approve") {
  await page.getByRole("region", { name: "需要你批准" }).waitFor({ timeout: 300000 });
  out.approvalArgs = await page.locator(".approval").innerText();
  await page.getByRole("button", { name: "批准" }).click();
}
await page.waitForSelector('.task[data-ended="true"]', { timeout: 600000 });
out.seconds = (Date.now() - start) / 1000;
Object.assign(
  out,
  await page.evaluate(() => ({
    status: document.querySelector(".task").dataset.status,
    timeline: [...document.querySelectorAll(".timeline li")].map((li) => li.textContent),
    reportSummary: document.querySelector(".report .meta")?.textContent ?? null,
    checks: [...document.querySelectorAll(".report tbody tr")].map((tr) => [
      tr.querySelector(".badge")?.textContent.trim(),
      tr.querySelector(".check")?.textContent ?? null,
    ]),
    answer: document.querySelector(".answer").innerText,
  })),
);
await browser.close();
console.log(JSON.stringify(out));
