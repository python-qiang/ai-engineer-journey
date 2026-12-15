// 18c scenarios on the task page. Usage: node e2e/measure/controls.mjs '{"chrome": "...", "web": "...", "task": "<id>", "scenario": "..."}'
//   close     open the page, close it after `after` ms (the backend is not told anything)
//   stop      open the page, click 停止 after `after` ms (twice if `double`), wait for the end
//   versions  wait for the end, regenerate, then edit the new version's question; report what the pages show
//   draft     type a draft, reload, check it survived; then open the home page in a fresh context (no local storage)
import { chromium } from "@playwright/test";

const c = JSON.parse(process.argv[2]);
const browser = await chromium.launch({ executablePath: c.chrome });
const context = await browser.newContext();
const page = await context.newPage();
const out = { scenario: c.scenario };
const ended = () => page.waitForSelector('.task[data-ended="true"]', { timeout: 120000 });

if (c.scenario === "close") {
  await page.goto(`${c.web}/tasks/${c.task}`);
  await page.waitForTimeout(c.after);
  out.lastEventWhenClosed = Number(await page.locator(".task").getAttribute("data-last-event"));
  await page.close();
} else if (c.scenario === "stop") {
  await page.goto(`${c.web}/tasks/${c.task}`);
  await page.waitForTimeout(c.after);
  const button = page.getByRole("button", { name: "停止" });
  const clicked = Date.now();
  await button.click();
  if (c.double) await page.getByRole("button", { name: /停止/ }).click({ force: true }).catch(() => {});
  out.buttonTextAfterClick = await page.locator(".controls button").first().textContent();
  out.buttonDisabledAfterClick = await page.locator(".controls button").first().isDisabled();
  await ended();
  out.secondsToEnd = (Date.now() - clicked) / 1000;
  out.status = await page.locator(".task").getAttribute("data-status");
  out.controlsAfterEnd = await page.locator(".controls button").allTextContents();
} else if (c.scenario === "versions") {
  await page.goto(`${c.web}/tasks/${c.task}`);
  await ended();
  await page.getByRole("button", { name: "重新生成" }).click();
  await page.waitForURL((u) => !u.pathname.endsWith(c.task));
  out.regenerated = page.url().split("/").pop();
  out.regeneratedVersions = await page.locator("nav[aria-label='版本'] li").allTextContents();
  await ended();
  await page.getByRole("button", { name: "编辑问题" }).click();
  await page.getByLabel("修改问题后重新提交").fill("改了 Client.send 会影响什么? 只看 1 跳");
  await page.getByRole("button", { name: "提交新版本" }).click();
  await page.waitForURL((u) => !u.pathname.endsWith(out.regenerated));
  out.edited = page.url().split("/").pop();
  out.editedQuestion = await page.locator(".question").textContent();
  await page.goto(`${c.web}/tasks/${c.task}`);
  out.originalVersions = await page.locator("nav[aria-label='版本'] li").allTextContents();
} else if (c.scenario === "draft") {
  await page.goto(`${c.web}/`);
  await page.locator("#question").fill("一个还没发出去的问题");
  await page.reload();
  await page.waitForFunction(() => document.querySelector("#question")?.value !== "");
  out.draftAfterReload = await page.locator("#question").inputValue();
  const fresh = await (await browser.newContext()).newPage();
  await fresh.goto(`${c.web}/`);
  out.freshContextDraft = await fresh.locator("#question").inputValue();
  out.freshContextHistory = await fresh.locator(".history li").count();
}
await browser.close();
console.log(JSON.stringify(out));
