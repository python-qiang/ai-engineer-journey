"""
19i 作品集: 用 Playwright 录 Demo、截 README 用的图(任务说明见 19i_portfolio.md)

    先起 compose(19c), 用户 alice 已存在; 再: cd src && python week19_integration/19i_demo.py

真浏览器 + compose 里的服务 + 真实模型(apps/.env 里配的), 一条完整的流程:
登录 -> 首页 -> 提一个影响分析问题 -> 看 Agent 一步步执行 -> 证据报告 -> 点证据看源码 -> 上传一个 diff -> 报告。
Playwright 的录屏要它自己那一版 ffmpeg(本机缓存的版本对不上, 不从外网下载), 所以改成边走边截图, 用 Pillow 拼成 GIF:
GitHub 的 README 里 GIF 能直接播放, 视频文件不能。
输出: apps/docs/demo.gif、apps/docs/images/*.png(另有一张 changewitness PR #1 上 Action 的评论)。脚本化, 改了界面可以重录。
"""

import json
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "apps" / "web"
DOCS = ROOT / "apps" / "docs"
FRAMES = ROOT / "devenv_temp" / "test_results" / "week19" / "frames"
CHROME = Path.home() / ".cache/ms-playwright/chromium-1223/chrome-linux64/chrome"
SITE = "http://127.0.0.1:3000"
USER, PASSWORD = "alice", "compose-test password"
QUESTION = "改了 Client.send 会影响哪些方法? 只算静态分析确认的调用, 2 跳以内。"
DIFF = (
    "--- a/httpx/_client.py\n+++ b/httpx/_client.py\n@@ -885,1 +885,1 @@\n"
    "-        if self._state == ClientState.CLOSED:\n+        if self._state is ClientState.CLOSED:\n"
)

SCRIPT = """
import { chromium } from "@playwright/test";
const c = JSON.parse(process.argv[2]);
const browser = await chromium.launch({ executablePath: c.chrome });
const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, locale: "zh-CN" });
const page = await context.newPage();
let n = 0;
const frames = [];
// one frame; hold = how many frame slots it stays on screen in the GIF
const frame = async (hold = 1) => {
  const path = `${c.frames}/${String(n++).padStart(3, "0")}.png`;
  await page.screenshot({ path });
  frames.push({ path, hold });
};
const shot = (name, full = false) => page.screenshot({ path: `${c.images}/${name}.png`, fullPage: full });
// keep taking frames while waiting, so the GIF shows the stream arriving
const until = async (locator, timeout) => {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    if ((await locator.count()) > 0) return;
    await frame();
    await page.waitForTimeout(700);
  }
  throw new Error("timed out waiting for " + locator);
};
const out = {};

await page.goto(`${c.site}/login`);
await page.getByLabel("用户名").fill(c.user);
await page.getByLabel("密码").fill(c.password);
await shot("login");
await frame(4);
await page.getByRole("button", { name: "登录" }).click();
await page.waitForURL((u) => u.pathname === "/");
await shot("home");
await frame(4);
await page.locator("#question").fill(c.question);
await frame(4);
await page.getByRole("button", { name: /提交/ }).click();
await page.waitForURL(/\\/tasks\\//);
await until(page.locator(".timeline li").nth(2), 60000);
await shot("task-running");
await until(page.locator('.task[data-ended="true"]'), 180000);
out.status = await page.locator(".task").getAttribute("data-status");
await frame(4);
await page.locator(".report").scrollIntoViewIfNeeded();
await frame(8);
await shot("evidence-report", true);
await page.locator(".report a.citation").first().click();
await page.locator(".source .target").waitFor();
await shot("source");
await frame(8);

await page.goto(`${c.site}/`);
await page.locator("#diff-title").scrollIntoViewIfNeeded();
await frame(4);
await page.locator('input[type="file"]').setInputFiles({ name: "change.patch", mimeType: "text/x-diff", buffer: Buffer.from(c.diff) });
await page.waitForURL(/\\/tasks\\//);
await until(page.locator('.task[data-ended="true"]'), 180000);
out.diffStatus = await page.locator(".task").getAttribute("data-status");
await page.locator(".report").scrollIntoViewIfNeeded();
await frame(10);

const gh = await (await browser.newContext({ viewport: { width: 1280, height: 900 } })).newPage();
await gh.goto(c.pr, { waitUntil: "domcontentloaded" });
const comment = gh.locator(".timeline-comment").filter({ hasText: "ChangeWitness 影响报告" }).first();
await comment.waitFor({ timeout: 30000 });
await comment.screenshot({ path: `${c.images}/pr-comment.png` });
await browser.close();
out.frames = frames;
console.log(JSON.stringify(out));
"""


def make_gif(frames: list[dict], path: Path, width=960, slot_ms=350):
    """Downscaled frames, one shared palette per frame; repeated frames become longer durations, not copies."""
    images, durations = [], []
    for f in frames:
        img = Image.open(f["path"]).convert("RGB")
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
        images.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        durations.append(slot_ms * f["hold"])
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main():
    images = DOCS / "images"
    images.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    for old in FRAMES.glob("*.png"):
        old.unlink()
    script = WEB / "e2e" / "measure" / ".demo.mjs"
    script.write_text(SCRIPT)
    config = {
        "chrome": str(CHROME),
        "site": SITE,
        "user": USER,
        "password": PASSWORD,
        "question": QUESTION,
        "diff": DIFF,
        "images": str(images),
        "frames": str(FRAMES),
        "pr": "https://github.com/python-qiang/changewitness/pull/1",
    }
    try:
        r = subprocess.run(
            ["node", str(script), json.dumps(config)],
            cwd=WEB,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
    finally:
        script.unlink()
    if r.returncode:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-3000:])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    make_gif(out["frames"], DOCS / "demo.gif")
    print(
        out["status"],
        out["diffStatus"],
        len(out["frames"]),
        "frames,",
        (DOCS / "demo.gif").stat().st_size // 1024,
        "KB",
    )


if __name__ == "__main__":
    main()
