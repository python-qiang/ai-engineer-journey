"""
18f diff 上传做影响分析 + 👍👎 反馈接回回归用例: 实验脚本(任务说明见 18f_diff_feedback.md), 不调用模型

    cd src && python week18_frontend/18f_diff_feedback.py

真浏览器 + 生产构建 + 假模型后端(auth 打开)。
    upload    选文件 / 拖拽上传一个改了 Client.send 的 diff -> 服务端算出改动的方法 -> 影响分析任务;
              坏文件被浏览器拦下; 绕过浏览器直接调接口, 服务端照样拦下
    feedback  对一个任务点 👎 并写一句话, 刷新后还在; 用 admin key 导出回归用例候选
"""

import difflib
import json
import subprocess
import sys
from pathlib import Path

import httpx
from stack import APP, RESULTS, Stack, browser, build_web

sys.path.insert(0, str(APP))
from codebase_intel.domain.corpus import HTTPX_DIR

FILES = RESULTS / "18f_files"


def write_files() -> dict:
    FILES.mkdir(parents=True, exist_ok=True)
    path = "httpx/_client.py"
    old = (HTTPX_DIR / path).read_text().splitlines(keepends=True)
    new = list(old)
    send = next(i for i, line in enumerate(old) if line.startswith("    def send("))
    new[send + 6] = new[send + 6].rstrip("\n") + "  # changed\n"
    good = FILES / "change.patch"
    good.write_text("".join(difflib.unified_diff(old, new, f"a/{path}", f"b/{path}")))
    bad = {
        "wrong_suffix": FILES / "change.exe",
        "not_a_diff": FILES / "notes.txt",
        "too_big": FILES / "big.diff",
    }
    bad["wrong_suffix"].write_text(good.read_text())
    bad["not_a_diff"].write_text("这不是 diff\n")
    bad["too_big"].write_text(good.read_text() + "x" * 70_000)
    return {"good": str(good), "bad": {k: str(v) for k, v in bad.items()}}


def main():
    build_web()
    files = write_files()
    out = {}
    with Stack("18f", FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.0) as s:
        out["upload"] = browser(
            "upload",
            {
                "web": s.web,
                "scenario": "upload",
                "files": files,
                "bypass": {
                    "wrong_suffix": ["change.exe", Path(files["good"]).read_text()],
                    "not_a_diff": ["notes.txt", "这不是 diff"],
                    "unknown_file": [
                        "x.patch",
                        "--- a/nope/x.py\n+++ b/nope/x.py\n@@ -1 +1 @@\n-a\n+b\n",
                    ],
                },
            },
        )
        task = s.submit()
        out["feedback"] = browser(
            "upload", {"web": s.web, "task": task, "scenario": "feedback"}
        )
        admin = (
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "codebase_intel.main",
                    "issue-key",
                    "ops",
                    "admin",
                ],
                cwd=APP,
                env={
                    **__import__("os").environ,
                    "PYTHONPATH": str(APP),
                    "SERVICE_DATA_DIR": str(s.data),
                },
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        h = {"Authorization": f"Bearer {admin}"}
        out["export"] = httpx.get(f"{s.api}/v1/feedback/export", headers=h).json()
        out["export_with_user_key"] = httpx.get(
            f"{s.api}/v1/feedback/export", headers={"Authorization": f"Bearer {s.key}"}
        ).status_code
        # every user of the BFF shares its key: use up that key's burst, then load the pages
        task = s.submit()
        codes = [
            httpx.get(
                f"{s.api}/v1/repos", headers={"Authorization": f"Bearer {s.key}"}
            ).status_code
            for _ in range(30)
        ]
        home, page = httpx.get(f"{s.web}/"), httpx.get(f"{s.web}/tasks/{task}")
        out["rate_limited"] = {
            "direct_calls_429": codes.count(429),
            "home": [
                home.status_code,
                "请求太频繁" in home.text or "暂时加载不了" in home.text,
            ],
            "task_page": [page.status_code, "请求太频繁" in page.text],
        }
    for k, v in out.items():
        print(k, json.dumps(v, ensure_ascii=False)[:900])
    (RESULTS / "18f.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
