import { test as setup } from "@playwright/test";

import { E2E_PASSWORD, E2E_USER, STORAGE } from "../playwright.config";

setup("sign in once", async ({ page }) => {
  await page.goto("/login");
  await page.getByLabel("用户名").fill(E2E_USER);
  await page.getByLabel("密码").fill(E2E_PASSWORD);
  await page.getByRole("button", { name: "登录" }).click();
  await page.waitForURL((u) => u.pathname === "/");
  await page.context().storageState({ path: STORAGE });
});
