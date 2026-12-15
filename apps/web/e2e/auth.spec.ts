import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

import { E2E_PASSWORD, E2E_USER } from "../playwright.config";

// 19a: login, logout, and what a signed-out browser or another site can do. Starts without any cookie.

test("signed out: pages go to the login page, the API answers 401", async ({ page, request }) => {
  await page.goto("/tasks/abc");
  // the same host as the page (not localhost, which is what request.url says under next start -H 127.0.0.1)
  await expect(page).toHaveURL(/^http:\/\/127\.0\.0\.1:\d+\/login\?next=%2Ftasks%2Fabc/);
  expect((await request.get("/api/v1/repos")).status()).toBe(401);
});

test("security headers: a fresh CSP nonce per page, no framing, no sniffing", async ({ request }) => {
  const [a, b] = [await request.get("/login"), await request.get("/login")];
  const csp = a.headers()["content-security-policy"];
  expect(csp).toContain("img-src 'self'");
  expect(csp).toContain("frame-ancestors 'none'");
  expect(csp).not.toContain("upgrade-insecure-requests");
  const nonce = (h: string) => /'nonce-([^']+)'/.exec(h)?.[1];
  expect(nonce(csp)).toBeTruthy();
  expect(nonce(csp)).not.toBe(nonce(b.headers()["content-security-policy"]));
  expect(await a.text()).toContain(`nonce="${nonce(csp)}"`);
  expect(a.headers()["x-content-type-options"]).toBe("nosniff");
  expect(a.headers()["x-powered-by"]).toBeUndefined();
});

test("wrong password, then sign in, land on `next`, sign out", async ({ page, context }) => {
  await page.goto("/login?next=/");
  await page.getByLabel("用户名").fill(E2E_USER);
  await page.getByLabel("密码").fill("not the password");
  await page.getByRole("button", { name: "登录" }).click();
  await expect(page.locator("#login-error")).toContainText("用户名或密码不对");
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map((v) => v.id)).toEqual([]);

  await page.getByLabel("密码").fill(E2E_PASSWORD);
  await page.getByRole("button", { name: "登录" }).click();
  await page.waitForURL((u) => u.pathname === "/");
  await expect(page.locator(".userbar")).toContainText(E2E_USER);

  const cookie = (await context.cookies()).find((c) => c.name === "ci_session");
  expect(cookie?.httpOnly).toBe(true);
  expect(cookie?.secure).toBe(true);
  expect(cookie?.sameSite).toBe("Lax");
  expect(await page.evaluate(() => document.cookie)).not.toContain("ci_session");

  const saved = cookie!.value;
  await page.getByRole("button", { name: "退出登录" }).click();
  await expect(page).toHaveURL(/^http:\/\/127\.0\.0\.1:\d+\/login/);
  expect((await context.cookies()).some((c) => c.name === "ci_session"), "cookie removed").toBe(false);
  // a copy of the old cookie is useless after logout: the backend ended the session
  await context.addCookies([{ ...cookie!, value: saved }]);
  expect((await page.request.get("/api/v1/repos")).status()).toBe(401);
});

test("another origin cannot post with the user's cookie", async ({ page }) => {
  await page.goto("/login");
  await page.getByLabel("用户名").fill(E2E_USER);
  await page.getByLabel("密码").fill(E2E_PASSWORD);
  await page.getByRole("button", { name: "登录" }).click();
  await page.waitForURL((u) => u.pathname === "/");
  const cross = await page.request.post("/api/v1/repos/httpx/tasks", {
    data: { question: "x" },
    headers: { origin: "https://evil.example" },
  });
  expect(cross.status()).toBe(403);
  const none = await page.request.post("/api/v1/repos/httpx/tasks", { data: { question: "x" } });
  expect(none.status(), "no Origin header at all is refused too").toBe(403);
});
