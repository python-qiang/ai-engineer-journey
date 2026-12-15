import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

import { E2E_PASSWORD, E2E_USER } from "../playwright.config";

// 19a: login, logout, and what a signed-out browser or another site can do. Starts without any cookie.

test("signed out: pages go to the login page, the API answers 401", async ({ page, request }) => {
  await page.goto("/tasks/abc");
  await expect(page).toHaveURL(/\/login\?next=%2Ftasks%2Fabc/);
  expect((await request.get("/api/v1/repos")).status()).toBe(401);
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
  await expect(page).toHaveURL(/\/login/);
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
