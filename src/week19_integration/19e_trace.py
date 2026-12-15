"""
19e 产品验收: 产品的 trace 发到本机 Phoenix, 用故障注入证明"失败时能定位到具体步骤"(任务说明见 19e_acceptance.md)

    先起 Phoenix(tools/phoenix/README.md), 再: cd src && python week19_integration/19e_trace.py

两次运行, 都是真的 uvicorn 子进程, 设了 OTEL_EXPORTER_OTLP_TRACES_ENDPOINT:
  fault  假模型, 第 2 次模型调用抛出"额度用完"的 429(FAKE_ERROR_AT=2): 任务 failed
  real   真实模型(百炼 deepseek-v4.1-flash-1214), 一道影响分析题
然后从 Phoenix 的 REST 接口读回 span: 每个 trace 的结构、红色(ERROR)的 span 是哪一个, 和任务事件日志里的失败记录对照。
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "apps" / "codebase-intel"
RESULTS = ROOT / "devenv_temp" / "test_results" / "week19"
PHOENIX = "http://127.0.0.1:6006"
PROJECT = "changewitness-19e"
PORT = 18317
QUESTION = "改了 Client.send 会影响哪些方法? 只算静态分析确认的调用, 2 跳以内。"


def serve(target: list[str], data: Path, **env) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            *target,
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
        ],
        cwd=APP,
        env={
            **os.environ,
            "PYTHONPATH": str(APP),
            "SERVICE_AUTH": "off",
            "SERVICE_DATA_DIR": str(data),
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"{PHOENIX}/v1/traces",
            "OTEL_RESOURCE_ATTRIBUTES": f"openinference.project.name={PROJECT}",
            **env,
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    for _ in range(300):
        try:
            if (
                httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=1).status_code
                == 200
            ):
                return proc
        except httpx.HTTPError:
            time.sleep(0.2)
    raise RuntimeError(proc.stderr.read().decode()[-2000:])


def run_task(question: str) -> tuple[str, dict]:
    base = f"http://127.0.0.1:{PORT}"
    task = httpx.post(
        f"{base}/v1/repos/httpx/tasks", json={"question": question}, timeout=30
    ).json()["id"]
    for _ in range(1200):
        detail = httpx.get(f"{base}/v1/tasks/{task}", timeout=30).json()
        if detail["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.5)
    events = httpx.get(f"{base}/v1/tasks/{task}/events", timeout=60).text
    failures = [
        json.loads(line[5:])
        for block in events.split("\n\n")
        if "event: failure" in block
        for line in block.splitlines()
        if line.startswith("data:")
    ]
    return task, {"status": detail["status"], "failure_events": failures}


def phoenix_spans(task_id: str) -> list[dict]:
    """All spans of the trace whose invoke_agent span carries this task id."""
    for _ in range(30):
        r = httpx.get(
            f"{PHOENIX}/v1/projects/{PROJECT}/spans", params={"limit": 1000}, timeout=30
        )
        if r.status_code == 200:
            spans = r.json()["data"]
            roots = [s for s in spans if s["attributes"].get("task.id") == task_id]
            if roots:
                trace_id = roots[0]["context"]["trace_id"]
                return [s for s in spans if s["context"]["trace_id"] == trace_id]
        time.sleep(1)
    raise RuntimeError(f"no spans for {task_id}: HTTP {r.status_code} {r.text[:300]}")


def shape(spans: list[dict]) -> list[dict]:
    rows = sorted(spans, key=lambda s: s["start_time"])
    return [
        {
            "name": s["name"],
            "status": s.get("status_code"),
            "message": s.get("status_message") or None,
            "tokens": [
                s["attributes"].get("gen_ai.usage.input_tokens"),
                s["attributes"].get("gen_ai.usage.output_tokens"),
                s["attributes"].get("gen_ai.usage.cache_read.input_tokens"),
            ]
            if "chat" in s["name"]
            else None,
            "args": s["attributes"].get("gen_ai.tool.call.arguments"),
        }
        for s in rows
    ]


def main():
    out = {}
    for name, target, env in (
        (
            "fault",
            ["codebase_intel.testing:fake_app", "--factory"],
            {"FAKE_ERROR_AT": "2", "FAKE_MODEL_DELAY": "0.2"},
        ),
        (
            "real",
            ["codebase_intel.main:app"],
            {"PRODUCT_MODEL": "deepseek-v4.1-flash-1214"},
        ),
    ):
        data = ROOT / "devenv_temp" / f"service-19e-{name}"
        subprocess.run(["rm", "-r", str(data)], check=False, capture_output=True)
        proc = serve(target, data, **env)
        try:
            task, result = run_task(QUESTION)
        finally:
            proc.terminate()
            proc.wait(30)
        spans = shape(phoenix_spans(task))
        out[name] = {"task": task, **result, "spans": spans}
        print(
            name, json.dumps(out[name], ensure_ascii=False, indent=1)[:3000], flush=True
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "19e_trace.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    main()
