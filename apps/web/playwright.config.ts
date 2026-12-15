import path from "node:path";

import { defineConfig } from "@playwright/test";

// End-to-end tests against real processes: the scripted-model backend (uvicorn) and the production Next.js server.
// Run under direnv from apps/web (it needs the CODEBASE_INTEL_* paths): npm run build && npm run e2e
// 19a: the backend runs with authentication on; one test user is created before it starts, and the `setup` project
// signs in once (the backend allows 5 logins per user in a burst) and saves the cookie for the product tests.
const API = 18217;
const WEB = 18200;
const APP = path.resolve(__dirname, "../codebase-intel");
const PYTHON = process.env.E2E_PYTHON ?? path.resolve(__dirname, "../../.venv/bin/python");
const DATA = path.resolve(__dirname, ".e2e-data");
export const E2E_USER = "e2e";
export const E2E_PASSWORD = "e2e-only password";
export const STORAGE = path.join(DATA, "auth.json");

export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${WEB}`,
    // the cached Chromium (Playwright's own download is not fetched from the internet here)
    launchOptions: process.env.E2E_CHROME ? { executablePath: process.env.E2E_CHROME } : {},
  },
  projects: [
    { name: "setup", testMatch: "auth.setup.ts" },
    { name: "auth", testMatch: "auth.spec.ts" },
    { name: "product", testMatch: "product.spec.ts", dependencies: ["setup"], use: { storageState: STORAGE } },
  ],
  webServer: [
    {
      // a fresh data directory per run, so the task list starts empty
      command: [
        `${PYTHON} -c "import shutil; shutil.rmtree('${DATA}', ignore_errors=True)"`,
        `echo '${E2E_PASSWORD}' | ${PYTHON} -m codebase_intel.main add-user ${E2E_USER}`,
        `${PYTHON} -m uvicorn codebase_intel.testing:fake_app --factory --host 127.0.0.1 --port ${API}${process.env.E2E_ACCESS_LOG ? ` > ${process.env.E2E_ACCESS_LOG}` : ""}`,
      ].join(" && "),
      cwd: APP,
      url: `http://127.0.0.1:${API}/health`,
      env: {
        PYTHONPATH: APP,
        SERVICE_AUTH: "on",
        SERVICE_DATA_DIR: DATA,
        FAKE_MODEL_DELAY: "0.3",
        FAKE_TOKEN_DELAY: "0.01",
        SERVICE_WORKERS: "8",
        ...(process.env.SERVICE_RATE_BURST ? { SERVICE_SESSION_RATE_BURST: process.env.SERVICE_RATE_BURST } : {}),
      },
      reuseExistingServer: false,
    },
    {
      // 19c: the standalone server the Docker image runs (next start warns it does not match output: standalone)
      command: "npm run start:standalone",
      url: `http://127.0.0.1:${WEB}/login`,
      // Secure cookies work here: Chrome treats http://127.0.0.1 and localhost as secure origins (checked in 19a).
      // Over plain http on any other host name the browser should drop it (not tested); SESSION_COOKIE_SECURE=0 there
      env: {
        HOSTNAME: "127.0.0.1",
        PORT: String(WEB),
        BACKEND_URL: `http://127.0.0.1:${API}`,
        NEXT_TELEMETRY_DISABLED: "1",
        ...(process.env.SESSION_COOKIE_SECURE ? { SESSION_COOKIE_SECURE: process.env.SESSION_COOKIE_SECURE } : {}),
      },
      reuseExistingServer: false,
    },
  ],
});
