"""
17d WebSocket: 同一条连接上看进度、取消任务、审批有副作用的工具; 和"SSE + REST 命令"对比

基于: 17c 的 TaskService 和事件日志, 第 13 周 13c 的 interrupt() 审批(approve / edit / reject), 第 15 周的取消和幂等键。
服务代码: service/actions.py(假的"发评论"工具 + 幂等键)、tasks.py 的 decide()、api.py 的 /v1/tasks/{id}/ws 和 /decision;
第 15 周的 AgentRuntime 加了 awaiting_input 状态(图调用 interrupt() 时进入, run(resume=...) 继续)。

为什么做:
产品的可选扩展是"生成 PR / 发评论"这类有副作用的动作, 必须有人批准。审批意味着客户端要往服务端发消息,
SSE 是单向的, 所以要么上 WebSocket(双向), 要么 SSE 推进度 + 普通 REST 接口发命令。本任务两种都做, 用同一批场景比较, 再决定产品用哪个。

需要掌握的:
1. WebSocket 的结构: 一条连接上同时有"服务端推事件"和"客户端发命令"两个方向, 服务端要两个协程(sender / receiver)并发跑,
   任意一个结束就收尾; 两个协程都会发消息, 发送要加锁
2. 审批流程: 模型提出 post_review_comment -> 图在 review 节点 interrupt() -> 任务进入 awaiting_input, 推送 interrupt 事件(带参数)
   -> 人给出 approve / edit(改参数) / reject(附原因) -> 任务在 worker 里继续。审批前连接断了也没关系: 状态在 SQLite 里, 重连后再批
3. 并发审批: 两个客户端(或同一个客户端双击)同时批准, 只能有一个生效。"检查状态 + 认领"必须在一把锁里完成, 否则任务会被恢复两次
4. 心跳(heartbeat): 等审批时连接可能几分钟没有数据, 代理会把它当成空闲断掉。服务端空闲 15 秒发一个 ping 帧;
   协议层的 ping / pong 由 uvicorn 处理(默认 20 秒), 浏览器的 WebSocket API 发不了协议层 ping, 所以应用层也要有
5. 选型: 单向推送 + 偶尔一个命令, 用 SSE + REST 就够(普通 HTTP, 鉴权、代理、日志都现成, 浏览器断线自动重连);
   命令很频繁、需要低延迟双向交互(协同编辑、语音)时才值得上 WebSocket

不需要关心的:
- WebSocket 的鉴权(17e: 浏览器的 WebSocket 不能自定义请求头, 要用别的方式带 key)
- 真的连 Gerrit / GitHub 发评论(这里只写 SQLite)
- 多个待批准调用同时出现的界面(这里每次只有一个)

练习(都已实现, 读代码 + 看结果):
- Part A 审批三种决定(WebSocket, 假模型): approve / edit / reject 各一次, 看事件顺序和评论表; 再连发两次 approve, 看第二次是否被拒
- Part B 同样三种决定走 SSE + REST(POST /decision), 结果是否一致
- Part C 等审批时断线: 收到 interrupt 后断开, 3 秒后任务状态, 重连(?after=)后批准; 以及完全不开流、只用 REST 批准
- Part D 取消延迟: 模型调用 1.5 秒, 在第 2 秒取消, WebSocket 和 REST 各 3 次
- Part E 心跳: 等审批时保持连接 35 秒不动, 收到几个 ping; 以及等审批时取消
- Part F 并发: 20 个 WebSocket 客户端各管一个任务, 收到 interrupt 就批准; 是否全部完成、每个任务正好 1 条评论
- Part G 真实模型(SCNet-Max, starlette): 要求发评论 -> 批准; 要求发评论 -> 拒绝(看模型怎么说); 不要求发评论(看会不会自己去发)
- Part H 对比表: 两种方案各写了多少行、需要几条连接、断线重连、代理和鉴权
- 运行: python 17d_websocket.py approve | rest | disconnect | cancel | heartbeat | concurrency | real | compare | all

提示:
- 假模型服务: uvicorn --factory week17_backend.17d_websocket:fake_app; 复用 17c 的 Server / read_sse / submit
- WebSocket 客户端用 websockets 库的同步接口(websockets.sync.client), venv 里已有(uvicorn 带进来的)
- 结果: devenv_temp/test_results/week17/17d_results.json; 结论写在 week17 notes §4
"""

import importlib
import inspect
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage
from websockets.sync.client import connect

from framework.free_models import ensure_quota
from framework.harness import TaskStore
from framework.providers import split
from week13_langgraph.react_graph import build_react_graph
from week16_evaluation.product import MAX_MODEL_CALLS
from week17_backend.service import api
from week17_backend.service.actions import APPROVE_TOOLS, CommentStore, comment_tool
from week17_backend.service.api import create_app
from week17_backend.service.core import ProductService
from week17_backend.service.repos import RepoService, RepoStore, system_for, tools_for
from week17_backend.service.tasks import TaskService

w17c = importlib.import_module("week17_backend.17c_tasks_sse")

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week17"
RESULTS_PATH = RESULTS_DIR / "17d_results.json"
COMMENT = "compile_path 的改动会影响 Route / Mount / Host / WebSocketRoute 的构造和 Router 的 4 个方法。"
REAL_MODEL = "scnet/SCNet-Max"
REAL_PROMPTS = {
    "asked_approve": "分析修改 `compile_path`(starlette.routing.compile_path)在 1 跳以内会影响哪些方法, 然后把结论作为评论发到 change 12345。",
    "asked_reject": "分析修改 `compile_path`(starlette.routing.compile_path)在 1 跳以内会影响哪些方法, 然后把结论作为评论发到 change 12345。",
    "not_asked": "分析修改 `compile_path`(starlette.routing.compile_path)在 1 跳以内会影响哪些方法。",
}


# ---------- fake service ----------


def script() -> list[AIMessage]:
    return [
        AIMessage(
            "",
            tool_calls=[
                {"id": "c1", "name": "find_symbol", "args": {"name": "Client.send"}}
            ],
        ),
        AIMessage(
            "",
            tool_calls=[
                {
                    "id": "c2",
                    "name": "post_review_comment",
                    "args": {"change": "12345", "comment": COMMENT},
                }
            ],
        ),
        AIMessage("已按你的决定处理评论。"),
    ]


def fake_app():
    data = Path(os.environ["SERVICE_DATA_DIR"])
    comments = CommentStore(data / "comments.sqlite")
    delay = float(os.environ.get("FAKE_MODEL_DELAY", "0.3"))
    repos = RepoService(
        RepoStore(data / "repos.sqlite"), scripted_by_task(comments, delay)
    )
    tasks = TaskService(
        TaskStore(data / "tasks.sqlite", wal=True),
        data / "checkpoints.sqlite",
        repos,
        scripted_by_task(comments, delay),
        workers=int(os.environ.get("FAKE_WORKERS", "32")),
        max_queue=int(os.environ.get("FAKE_MAX_QUEUE", "64")),
    )
    return create_app(
        ProductService(lambda: None, "unused"),
        repos,
        tasks,
        shutdown_grace=float(os.environ.get("FAKE_SHUTDOWN_GRACE", "20")),
    )


def scripted_by_task(comments: CommentStore, delay: float):
    """The graph is rebuilt on every resume; the scripted model must continue where the checkpoint is, so it
    replays only the AI turns after the ones already in the checkpointed history."""

    def build(index, checkpointer=None):
        class Continuing(w17c.StreamingScriptedModel):
            def _generate(self, messages, *args, **kwargs):
                done = sum(1 for m in messages if isinstance(m, AIMessage))
                self.messages = iter(script()[done:])
                return super()._generate(messages, *args, **kwargs)

        llm = Continuing(messages=iter([]), model_delay=delay, token_delay=0.0)
        return build_react_graph(
            llm,
            [*tools_for(index, "v2"), comment_tool(comments)],
            system_prompt=system_for(index, "v2"),
            max_model_calls=MAX_MODEL_CALLS,
            checkpointer=checkpointer,
            approve_tools=APPROVE_TOOLS,
        )

    return build


def comments_of(server, task_id: str) -> list[dict]:
    conn = sqlite3.connect(server.dir / "comments.sqlite")
    rows = conn.execute(
        "SELECT change, comment FROM comments WHERE task_id = ?", (task_id,)
    ).fetchall()
    conn.close()
    return [{"change": c, "comment": m} for c, m in rows]


def ws_url(server, task_id: str, after: int = 0) -> str:
    return (
        server.url.replace("http://", "ws://") + f"/v1/tasks/{task_id}/ws?after={after}"
    )


def ws_run(
    server,
    task_id: str,
    on_interrupt,
    after: int = 0,
    timeout: float = 120,
    stop_on=None,
) -> list[dict]:
    """Read frames until end (or stop_on(frame)); on_interrupt(frame) -> list of frames to send back."""
    frames = []
    with connect(ws_url(server, task_id, after), open_timeout=10) as ws:
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame = json.loads(ws.recv(timeout=deadline - time.time()))
            frame["received"] = time.time()
            frames.append(frame)
            if frame.get("event") == "interrupt" and on_interrupt:
                for command in on_interrupt(frame):
                    ws.send(json.dumps(command))
            if frame.get("event") == "end" or (stop_on and stop_on(frame)):
                break
    return frames


def summary(frames: list[dict]) -> list[str]:
    keep = (
        "status",
        "interrupt",
        "ack",
        "decision",
        "command_error",
        "result",
        "end",
        "tool_start",
    )
    out = []
    for f in frames:
        e = f.get("event")
        if e not in keep:
            continue
        d = f.get("data") or {}
        if e == "status":
            out.append(f"status:{d.get('to')}")
        elif e == "tool_start":
            out.append(f"tool:{d.get('name')}")
        elif e == "ack":
            out.append(f"ack:{d.get('command')}")
        else:
            out.append(e)
    return out


DECISIONS = {
    "approve": [{"type": "approve"}],
    "edit": [
        {
            "type": "edit",
            "args": {"change": "12345", "comment": "[已人工修改] " + COMMENT},
        }
    ],
    "reject": [{"type": "reject", "message": "这个 change 已经合入, 不要再发评论"}],
}


# ---------- Part A / B ----------


def approve() -> dict:
    out = {}
    with w17c.Server("week17_backend.17d_websocket:fake_app") as s:
        for name, decisions in DECISIONS.items():
            task_id = w17c.submit(s.url)
            frames = ws_run(
                s,
                task_id,
                lambda f, d=decisions: [{"type": "decision", "decisions": d}],
            )
            interrupt = next(f for f in frames if f.get("event") == "interrupt")
            out[name] = {
                "sequence": summary(frames),
                "interrupt_request": interrupt["data"]["requests"][0][
                    "action_requests"
                ][0],
                "comments": comments_of(s, task_id),
                "final_status": frames[-1]["data"]["status"],
            }
            print(
                f"  {name}: {out[name]['sequence']} comments={len(out[name]['comments'])}"
            )
        task_id = w17c.submit(s.url)
        double = {"type": "decision", "decisions": DECISIONS["approve"]}
        frames = ws_run(s, task_id, lambda f: [double, double])
        out["double_approve"] = {
            "sequence": summary(frames),
            "errors": [
                f["data"]["detail"] for f in frames if f.get("event") == "command_error"
            ],
            "comments": len(comments_of(s, task_id)),
            "model_starts": sum(1 for f in frames if f.get("event") == "model_start"),
        }
        print(f"  double approve: {out['double_approve']}")
    return out


def rest() -> dict:
    out = {}
    with w17c.Server("week17_backend.17d_websocket:fake_app") as s:
        for name, decisions in DECISIONS.items():
            task_id = w17c.submit(s.url)
            url = f"{s.url}/v1/tasks/{task_id}/events"
            events = []

            def listen(u=url, sink=events):
                sink.extend(w17c.read_sse(u))

            listener = threading.Thread(target=listen)
            listener.start()
            while (
                httpx.get(f"{s.url}/v1/tasks/{task_id}").json()["status"]
                != "awaiting_input"
            ):
                time.sleep(0.05)
            r = httpx.post(
                f"{s.url}/v1/tasks/{task_id}/decision", json={"decisions": decisions}
            )
            listener.join(60)
            again = httpx.post(
                f"{s.url}/v1/tasks/{task_id}/decision", json={"decisions": decisions}
            )
            out[name] = {
                "decision_status": r.status_code,
                "sequence": summary(
                    [{"event": e["event"], "data": e.get("data")} for e in events]
                ),
                "comments": comments_of(s, task_id),
                "second_decision": [again.status_code, again.json().get("type")],
            }
            print(
                f"  {name}: {out[name]['sequence']} comments={len(out[name]['comments'])} again={out[name]['second_decision']}"
            )
    return out


# ---------- Part C ----------


def disconnect() -> dict:
    out = {}
    with w17c.Server("week17_backend.17d_websocket:fake_app") as s:
        task_id = w17c.submit(s.url)
        first = ws_run(
            s, task_id, None, stop_on=lambda f: f.get("event") == "interrupt"
        )
        time.sleep(3)
        status = httpx.get(f"{s.url}/v1/tasks/{task_id}").json()["status"]
        frames = []
        with connect(ws_url(s, task_id, first[-1]["id"])) as ws:
            ws.send(json.dumps({"type": "decision", "decisions": DECISIONS["approve"]}))
            while True:
                frame = json.loads(ws.recv(timeout=60))
                frames.append(frame)
                if frame.get("event") == "end":
                    break
        out["ws_reconnect"] = {
            "first_connection_last_event": first[-1]["event"],
            "status_after_3s_disconnected": status,
            "second_connection_first_id": frames[0].get("id") or frames[1].get("id"),
            "sequence_after_reconnect": summary(frames),
            "comments": len(comments_of(s, task_id)),
        }
        task_id = w17c.submit(s.url)
        while (
            httpx.get(f"{s.url}/v1/tasks/{task_id}").json()["status"]
            != "awaiting_input"
        ):
            time.sleep(0.05)
        httpx.post(
            f"{s.url}/v1/tasks/{task_id}/decision",
            json={"decisions": DECISIONS["approve"]},
        )
        while httpx.get(f"{s.url}/v1/tasks/{task_id}").json()["status"] not in (
            "succeeded",
            "failed",
        ):
            time.sleep(0.05)
        out["rest_only_no_stream"] = {
            "status": httpx.get(f"{s.url}/v1/tasks/{task_id}").json()["status"],
            "comments": len(comments_of(s, task_id)),
        }
    print(json.dumps(out, ensure_ascii=False))
    return out


# ---------- Part D / E ----------


def cancel() -> dict:
    out = {"ws": [], "rest": []}
    with w17c.Server(
        "week17_backend.17d_websocket:fake_app", FAKE_MODEL_DELAY=1.5
    ) as s:
        for _ in range(3):
            task_id = w17c.submit(s.url)
            sent = {}
            with connect(ws_url(s, task_id)) as ws:

                def send_cancel(conn=ws, mark=sent):
                    mark["t"] = time.time()
                    conn.send(json.dumps({"type": "cancel"}))

                # the same moment as the REST case (2 s after submit, mid model call), not at a frame boundary
                threading.Timer(2.0, send_cancel).start()
                while True:
                    frame = json.loads(ws.recv(timeout=60))
                    if (
                        frame.get("event") == "status"
                        and frame["data"]["to"] == "cancelled"
                    ):
                        out["ws"].append(round(time.time() - sent["t"], 2))
                    if frame.get("event") == "end":
                        break
            task_id = w17c.submit(s.url)
            time.sleep(2)
            t0 = time.time()
            httpx.post(f"{s.url}/v1/tasks/{task_id}/cancel")
            events = w17c.read_sse(f"{s.url}/v1/tasks/{task_id}/events")
            done = next(
                e
                for e in events
                if e["event"] == "status" and e["data"]["to"] == "cancelled"
            )
            out["rest"].append(round(done["data"]["ts"] - t0, 2))
    print(json.dumps(out))
    return out


def heartbeat() -> dict:
    out = {}
    with w17c.Server("week17_backend.17d_websocket:fake_app") as s:
        task_id = w17c.submit(s.url)
        pings, start = [], None
        with connect(ws_url(s, task_id)) as ws:
            while True:
                frame = json.loads(ws.recv(timeout=60))
                if frame.get("event") == "interrupt":
                    start = time.time()
                if frame.get("event") == "ping":
                    pings.append(round(time.time() - start, 1))
                if start and time.time() - start > 35 and "cancel_sent" not in out:
                    out["cancel_sent"] = True
                    ws.send(json.dumps({"type": "cancel"}))
                if frame.get("event") == "end":
                    out["end_status"] = frame["data"]["status"]
                    break
        out["idle_seconds"] = 35
        out["pings_at"] = pings
        out["ws_ping_seconds"] = api.WS_PING_SECONDS
        out["comments"] = len(comments_of(s, task_id))
    print(json.dumps(out))
    return out


# ---------- Part F ----------


def concurrency(n: int = 20) -> dict:
    with w17c.Server(
        "week17_backend.17d_websocket:fake_app", FAKE_MODEL_DELAY=0.5
    ) as s:
        ids = [w17c.submit(s.url) for _ in range(n)]
        start = time.time()

        def one(task_id):
            frames = ws_run(
                s,
                task_id,
                lambda f: [{"type": "decision", "decisions": DECISIONS["approve"]}],
            )
            return frames[-1]["data"]["status"], len(comments_of(s, task_id))

        with ThreadPoolExecutor(n) as pool:
            results = list(pool.map(one, ids))
        out = {
            "tasks": n,
            "succeeded": sum(1 for st, _ in results if st == "succeeded"),
            "comments_per_task": sorted({c for _, c in results}),
            "wall_seconds": round(time.time() - start, 2),
        }
    print(json.dumps(out))
    return out


# ---------- Part G ----------


def real() -> dict:
    ensure_quota({REAL_MODEL: 40_000})
    data = Path(tempfile.mkdtemp(prefix="17d_real_", dir=ROOT / "devenv_temp"))
    proc, url = w17c.start_server(
        "week17_backend.service.main:app",
        {
            "SERVICE_DATA_DIR": str(data),
            "PRODUCT_MODEL": REAL_MODEL,
            "PRODUCT_VERSION": "v2",
            "SERVICE_AUTH": "off",
        },
        factory=False,
    )

    class S:
        pass

    s = S()
    s.url, s.dir = url, data
    out = {}
    try:
        repo = httpx.post(f"{url}/v1/repos", json=w17c.STARLETTE, timeout=30).json()
        while (repo := httpx.get(f"{url}/v1/repos/{repo['id']}").json())[
            "status"
        ] not in ("ready", "failed"):
            time.sleep(1)
        for name, prompt in REAL_PROMPTS.items():
            task_id = w17c.submit(url, prompt, repo["id"])
            decision = DECISIONS["reject" if name == "asked_reject" else "approve"]
            frames = ws_run(
                s,
                task_id,
                lambda f, d=decision: [{"type": "decision", "decisions": d}],
                timeout=300,
            )
            interrupt = next((f for f in frames if f.get("event") == "interrupt"), None)
            result = next((f["data"] for f in frames if f.get("event") == "result"), {})
            usage = [f["data"] for f in frames if f.get("event") == "model_end"]
            out[name] = {
                "model": REAL_MODEL,
                "provider": split(REAL_MODEL)[0].name,
                "sequence": summary(frames),
                "proposed": interrupt["data"]["requests"][0]["action_requests"]
                if interrupt
                else None,
                "comments": comments_of(s, task_id),
                "answer_tail": (result.get("answer") or "")[-600:],
                "prompt_tokens": sum(u["input_tokens"] for u in usage),
                "completion_tokens": sum(u["output_tokens"] for u in usage),
            }
            print(
                f"  {name}: {out[name]['sequence']} comments={len(out[name]['comments'])}"
            )
    finally:
        w17c.stop_server(proc)
        shutil.rmtree(data)
    return out


# ---------- Part H ----------


def compare() -> dict:
    """Non-blank source lines of each approach's routes in api.create_app."""
    source = inspect.getsource(api.create_app)

    def lines_between(start: str, end: str) -> int:
        i = source.index(start)
        j = source.index(end, i + len(start))
        return len([x for x in source[i:j].splitlines() if x.strip()])

    out = {
        "rest_cancel_and_decision": lines_between(
            '"/v1/tasks/{task_id}/cancel"', "@app.websocket"
        )
        + 1,
        "websocket": lines_between(
            '@app.websocket("/v1/tasks/{task_id}/ws")', "@app.get("
        ),
        "sse": lines_between('"/v1/tasks/{task_id}/events",', "return app"),
    }
    print(json.dumps(out))
    return out


def save(part: str, data: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = (
        json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if RESULTS_PATH.exists()
        else {}
    )
    results[part] = data
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "approve"
    parts = {
        "approve": approve,
        "rest": rest,
        "disconnect": disconnect,
        "cancel": cancel,
        "heartbeat": heartbeat,
        "concurrency": concurrency,
        "real": real,
        "compare": compare,
    }
    for name in [p for p in parts if p != "real"] if cmd == "all" else [cmd]:
        print(f"== {name}")
        save(name, parts[name]())


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. WebSocket 路由里为什么要 sender 和 receiver 两个协程? 只写一个循环"先收命令再推事件"会出什么问题?
# 2. 两个客户端同时批准同一个任务, 如果 decide() 先检查状态、再提交恢复, 中间不加锁, 会发生什么? 幂等键能挡住哪一部分, 挡不住哪一部分?
# 3. 等审批时 WebSocket 断了, 任务会怎样? 为什么不需要特殊处理?
# 4. 浏览器的 WebSocket 已经有协议层 ping / pong, 为什么服务端还要发应用层的 ping 帧?
# 5. 产品最后选了哪种方案(WebSocket 还是 SSE + REST)? 说出两条最重要的理由, 以及什么情况下会改选另一种。
