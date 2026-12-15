import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

// The whole product through the browser on the scripted backend. Each test is one user flow; the axe checks run
// on the states a user actually sees (home, a finished task with its report, an approval, a source page).

const ended = (page: Page) => page.locator('.task[data-ended="true"]').waitFor({ timeout: 30_000 });

// 19b: every flow must run without a single CSP violation (a blocked Next script or style would break the page
// in ways the other assertions might not notice)
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    (window as unknown as { __csp: string[] }).__csp = [];
    document.addEventListener("securitypolicyviolation", (e) =>
      (window as unknown as { __csp: string[] }).__csp.push(`${e.violatedDirective} ${e.blockedURI}`),
    );
  });
});

test.afterEach(async ({ page }) => {
  const violations = await page.evaluate(() => (window as unknown as { __csp?: string[] }).__csp ?? []);
  expect(violations, "CSP violations").toEqual([]);
});

async function ask(page: Page, question: string) {
  await page.goto("/");
  await page.locator("#question").fill(question);
  await page.getByRole("button", { name: /提交/ }).click();
  await page.waitForURL(/\/tasks\//);
}

async function noViolations(page: Page, label: string) {
  const { violations } = await new AxeBuilder({ page }).analyze();
  const summary = violations.map((v) => `${v.id} (${v.nodes.length}): ${v.help}`);
  expect(summary, label).toEqual([]);
}

test("home page lists the built-in repository and is accessible", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("httpx 0.29.0").first()).toBeVisible();
  await noViolations(page, "home");
});

test("ask, stream, read the report, follow evidence to the source", async ({ page }) => {
  await ask(page, "改了 Client.send 会影响什么?");
  await expect(page.locator(".timeline li").first()).toBeVisible();
  await ended(page);
  await expect(page.locator(".task")).toHaveAttribute("data-status", "succeeded");
  await expect(page.locator(".report tbody tr")).toHaveCount(1);
  await expect(page.locator(".answer")).not.toContainText("可信程度");
  await noViolations(page, "finished task");
  await page.locator(".report a.citation").first().click();
  await expect(page.locator(".source .target")).toBeVisible();
  await noViolations(page, "source page");
});

test("stop ends the task as cancelled", async ({ page }) => {
  await ask(page, "[slow] 改了 Client.send 会影响什么?");
  await page.getByRole("button", { name: "停止" }).click();
  await ended(page);
  await expect(page.locator(".task")).toHaveAttribute("data-status", "cancelled");
});

test("a refused stop can be tried again", async ({ page }) => {
  // 19a: the first cancel answered 429 and the button stayed disabled for good
  await page.route("**/api/v1/tasks/*/cancel", (route) =>
    route.fulfill({ status: 429, json: { title: "Too many requests" }, headers: { "retry-after": "1" } }),
  );
  await ask(page, "分析 Client.send 的影响, 然后发一条评论");
  await page.getByRole("button", { name: "停止" }).click();
  await expect(page.locator(".controls [role=alert]")).toContainText("429");
  await page.unroute("**/api/v1/tasks/*/cancel");
  await page.getByRole("button", { name: "停止" }).click();
  await ended(page);
  await expect(page.locator(".task")).toHaveAttribute("data-status", "cancelled");
});

test("regenerate links the two versions", async ({ page }) => {
  await ask(page, "改了 Client.send 会影响什么?");
  await ended(page);
  const first = page.url();
  await page.getByRole("button", { name: "重新生成" }).click();
  await page.waitForURL((u) => u.href !== first);
  await expect(page.getByRole("navigation", { name: "版本" })).toContainText("上一版");
});

test("approval card: edit the comment, then approve", async ({ page }) => {
  await ask(page, "分析 Client.send 的影响, 然后发一条评论");
  const card = page.getByRole("region", { name: "需要你批准" });
  await expect(card).toBeVisible();
  await noViolations(page, "approval");
  await page.getByLabel("评论内容(可以修改)").fill("[已人工修改] 只影响 Client.request");
  await page.getByRole("button", { name: "按修改后的内容批准" }).click();
  await ended(page);
  await expect(page.locator(".task")).toHaveAttribute("data-status", "succeeded");
  await expect(card).toHaveCount(0);
});

test("diff upload and feedback", async ({ page }) => {
  await page.goto("/");
  const diff = [
    "--- a/httpx/_client.py",
    "+++ b/httpx/_client.py",
    "@@ -885,1 +885,1 @@",
    "-        if self._state == ClientState.CLOSED:",
    "+        if self._state is ClientState.CLOSED:",
    "",
  ].join("\n");
  await page.locator('input[type="file"]').setInputFiles({
    name: "change.patch",
    mimeType: "text/x-diff",
    buffer: Buffer.from(diff),
  });
  await page.waitForURL(/\/tasks\//);
  await expect(page.locator(".question")).toContainText("Client.send");
  await ended(page);
  await page.getByRole("button", { name: /没用/ }).click();
  await page.getByLabel("哪里不对").fill("漏了 AsyncClient.send");
  await page.getByRole("button", { name: "提交", exact: true }).click();
  await expect(page.locator(".feedback [role=status]")).toContainText("已记录");
  await page.reload();
  await expect(page.locator('.feedback button[aria-pressed="true"]')).toContainText("没用");
});

test("keyboard only: submit a question and reach the stop button", async ({ page }) => {
  await page.goto("/");
  await page.locator("#question").focus();
  await page.keyboard.type("[slow] 改了 Client.send 会影响什么?");
  await page.keyboard.press("Control+Enter");
  await page.waitForURL(/\/tasks\//);
  for (let i = 0; i < 10; i++) {
    await page.keyboard.press("Tab");
    if ((await page.evaluate(() => document.activeElement?.textContent)) === "停止") break;
  }
  await expect(page.locator(":focus")).toHaveText("停止");
  // and press it: a slow task left running would count against the user's running-task limit in later tests
  await page.keyboard.press("Enter");
  await ended(page);
  await expect(page.locator(".task")).toHaveAttribute("data-status", "cancelled");
});
