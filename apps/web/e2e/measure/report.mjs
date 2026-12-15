// 18e scenarios. Usage: node e2e/measure/report.mjs '{"chrome": "...", "web": "...", "task": "<id>", "scenario": "..."}'
//   report     the evidence report after the stream ends
//   approve / edit / reject / double   answer the approval card (double: click 批准 twice as fast as possible)
//   two_tabs   the same task open in two pages: approve in the first, then try in the second
import { chromium } from "@playwright/test";

const c = JSON.parse(process.argv[2]);
const browser = await chromium.launch({ executablePath: c.chrome });
const context = await browser.newContext();
const page = await context.newPage();
const url = `${c.web}/tasks/${c.task}`;
let decisionPosts = 0;
page.on("request", (r) => {
  if (r.method() === "POST" && r.url().endsWith("/decision")) decisionPosts += 1;
});
const out = { scenario: c.scenario };
const ended = (p) => p.waitForSelector('.task[data-ended="true"]', { timeout: 60000 });

if (c.scenario === "ask_double" || c.scenario === "regenerate_double") {
  let posts = 0;
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith("/tasks")) posts += 1;
  });
  if (c.scenario === "ask_double") {
    await page.goto(`${c.web}/`);
    await page.locator("#question").fill("改了 Client.send 会影响什么?");
    await page.evaluate(() => {
      const form = document.querySelector("form.ask");
      form.requestSubmit();
      form.requestSubmit();
    });
  } else {
    await page.goto(url);
    await ended(page);
    await page.evaluate(() => {
      const b = [...document.querySelectorAll(".controls button")].find((x) => x.textContent === "重新生成");
      b.click();
      b.click();
    });
  }
  await page.waitForURL((u) => u.pathname.startsWith("/tasks/") && !u.pathname.endsWith(c.task ?? "-"));
  await page.waitForTimeout(500);
  out.taskPosts = posts;
  await browser.close();
  console.log(JSON.stringify(out));
  process.exit(0);
}
await page.goto(url);
if (c.scenario === "report") {
  await ended(page);
  Object.assign(
    out,
    await page.evaluate(() => ({
      rows: document.querySelectorAll(".report tbody tr").length,
      badges: [...document.querySelectorAll(".report .badge")].map((b) => b.textContent.trim()),
      checks: [...document.querySelectorAll(".report .check")].map((b) => b.textContent),
      overclaimed: document.querySelectorAll(".report tr.overclaimed").length,
      summary: document.querySelector(".report .meta").textContent,
      tableAlsoInAnswer: document.querySelector(".answer").textContent.includes("可信程度"),
      links: document.querySelectorAll(".report a.citation").length,
    })),
  );
} else if (c.scenario === "two_tabs") {
  const other = await context.newPage();
  await other.goto(url);
  await page.waitForSelector(".approval");
  await other.waitForSelector(".approval");
  await page.getByRole("button", { name: "批准" }).click();
  await page.waitForSelector(".approval .meta:has-text('已提交')");
  // the second page may already have dropped the card (the decision event arrived); click only if it is there
  out.otherStillShowsCard = await other.locator(".approval").count();
  if (out.otherStillShowsCard) {
    await other.getByRole("button", { name: "批准" }).click({ timeout: 2000 }).catch(() => {});
    await other
      .waitForFunction(() => !(document.querySelector(".approval .meta")?.textContent ?? "").includes("正在提交"), null, {
        timeout: 5000,
      })
      .catch(() => {});
    out.otherMessage = await other.locator(".approval .meta").textContent({ timeout: 1000 }).catch(() => "卡片已消失");
  }
  await ended(page);
  out.status = await page.locator(".task").getAttribute("data-status");
} else {
  await page.waitForSelector(".approval");
  out.cardText = await page.locator(".approval p").first().textContent();
  if (c.scenario === "edit") {
    await page.getByLabel("评论内容(可以修改)").fill("[已人工修改] 只影响 Client.request");
    await page.getByRole("button", { name: "按修改后的内容批准" }).click();
  } else if (c.scenario === "reject") {
    await page.getByLabel("拒绝理由").fill("这个 change 已经合入");
    await page.getByRole("button", { name: "拒绝" }).click();
  } else if (c.scenario === "double") {
    // two clicks in the same tick, before React can re-render the button as disabled
    await page.evaluate(() => {
      const b = [...document.querySelectorAll(".approval button")].find((x) => x.textContent === "批准");
      b.click();
      b.click();
    });
    out.decisionRequests = 0;
  } else {
    await page.getByRole("button", { name: "批准" }).click();
  }
  out.message = await page.locator(".approval .meta").textContent().catch(() => null);
  await ended(page);
  out.status = await page.locator(".task").getAttribute("data-status");
  out.cardGone = (await page.locator(".approval").count()) === 0;
  out.timeline = await page.locator(".timeline li").allTextContents();
  out.decisionRequests = decisionPosts;
}
await browser.close();
console.log(JSON.stringify(out));
