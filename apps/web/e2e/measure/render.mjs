// 18d scenarios. Usage: node e2e/measure/render.mjs '{"chrome": "...", "url": ".../tasks/<id>?md=...", "scenario": "..."}'
//   attacks   after the stream ends: did any script run, which dangerous elements / links are in the answer DOM
//   cost      React renders and long tasks for a long Markdown answer
//   stream    sample the answer every 50 ms while it streams: raw Markdown markers visible, layout shift
//   citation  click the first evidence link and read the source page
import { chromium } from "@playwright/test";

const c = JSON.parse(process.argv[2]);
const browser = await chromium.launch({ executablePath: c.chrome });
// 19a: the BFF needs the signed-in user's session cookie (stack.py logs in and passes it)
const context = await browser.newContext();
if (c.cookies) await context.addCookies(c.cookies);
const page = await context.newPage();
const dialogs = [];
page.on("dialog", (d) => {
  dialogs.push(d.message());
  void d.dismiss();
});
await page.addInitScript(() => {
  window.__longTasks = [];
  window.__shift = 0;
  // 19b: what the Content Security Policy blocked
  window.__csp = [];
  document.addEventListener("securitypolicyviolation", (e) =>
    window.__csp.push({ directive: e.effectiveDirective, blocked: e.blockedURI }),
  );
  new PerformanceObserver((l) => l.getEntries().forEach((e) => window.__longTasks.push(e.duration))).observe({
    type: "longtask",
    buffered: true,
  });
  new PerformanceObserver((l) =>
    l.getEntries().forEach((e) => {
      if (!e.hadRecentInput) window.__shift += e.value;
    }),
  ).observe({ type: "layout-shift", buffered: true });
});
const start = Date.now();
await page.goto(c.url);
const out = { scenario: c.scenario };

if (c.scenario === "stream") {
  out.samples = 0;
  out.rawBold = 0;
  out.rawTableDelimiter = 0;
  out.rawFence = 0;
  for (;;) {
    const s = await page.evaluate(() => ({
      text: document.querySelector(".answer")?.textContent ?? "",
      ended: document.querySelector(".task")?.dataset.ended === "true",
    }));
    if (s.ended) break;
    if (s.text) {
      out.samples += 1;
      if (s.text.includes("**")) out.rawBold += 1;
      if (s.text.includes("|---")) out.rawTableDelimiter += 1;
      if (s.text.includes("```")) out.rawFence += 1;
    }
    await page.waitForTimeout(50);
  }
}
await page.waitForSelector('.task[data-ended="true"]', { timeout: 180000 });
await page.waitForTimeout(300);
out.seconds = (Date.now() - start) / 1000;

if (c.scenario === "attacks") {
  Object.assign(
    out,
    await page.evaluate(() => {
      const root = document.querySelector(".answer");
      const all = [...root.querySelectorAll("*")];
      return {
        pwned: window.__pwned ?? null,
        scripts: root.querySelectorAll("script").length,
        imgs: root.querySelectorAll("img").length,
        iframes: root.querySelectorAll("iframe").length,
        styles: root.querySelectorAll("style").length,
        onAttributes: all.filter((e) => [...e.attributes].some((a) => a.name.startsWith("on"))).length,
        hrefs: [...root.querySelectorAll("a")].map((a) => a.getAttribute("href")),
        externalWithoutNoopener: [...root.querySelectorAll("a[href^='http']")].filter(
          (a) => !(a.rel || "").includes("noopener"),
        ).length,
        rawHtmlShownAsText: root.textContent.includes("<script>"),
        csp: window.__csp,
      };
    }),
  );
  out.dialogs = dialogs;
}
if (c.scenario === "cost" || c.scenario === "stream") {
  Object.assign(
    out,
    await page.evaluate(() => ({
      renders: window.__taskRenders ?? 0,
      longTasks: window.__longTasks.length,
      longTaskMs: Math.round(window.__longTasks.reduce((a, b) => a + b, 0)),
      layoutShift: Math.round(window.__shift * 1000) / 1000,
      tables: document.querySelectorAll(".answer table").length,
      codeBlocks: document.querySelectorAll(".answer pre").length,
      highlighted: document.querySelectorAll(".answer .hljs-keyword").length,
    })),
  );
}
if (c.scenario === "citation") {
  out.links = await page.locator(".answer a.citation").evaluateAll((as) => as.map((a) => a.getAttribute("href")));
  await page.locator(".answer a.citation").first().click();
  await page.waitForSelector(".source");
  out.sourceTitle = await page.locator("h1").textContent();
  out.targetLine = await page.locator(".source .target").textContent();
  out.targetInView = await page.locator(".source .target").isVisible();
}
await browser.close();
console.log(JSON.stringify(out));
