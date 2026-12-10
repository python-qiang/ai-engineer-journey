"""
Pure-Python tests for framework.tools.ToolRegistry with the office tools (no API calls).

Run: PYTHONPATH=./src:./src/week04_function_calling .venv/bin/python src/week04_function_calling/tests/03a_test_dispatcher.py
"""

import json
import sys
import time

from office_tools import GOOD_TOOLS, make_registry

from framework.tools import check_tool_protocol


def call(call_id, name, **args):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def raw_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def check(name, condition):
    return None if condition else name


def main():
    registry, outbox = make_registry(backoff=0)
    ok = registry.execute(call("c1", "get_order_detail", order_id="ORD-482913"))
    missing = registry.execute(call("c2", "get_order_detail", order_id="ORD-000000"))
    bad_pattern = registry.execute(call("c3", "get_order_detail", order_id="ORD-12345"))
    bad_json = registry.execute(raw_call("c4", "search_kb", '{"query": "退货'))
    unknown = registry.execute(call("c5", "delete_order", order_id="ORD-482913"))
    over_limit = registry.execute(
        call("c6", "search_orders", keyword="鼠标", limit=100)
    )
    defaults = registry.execute(call("c7", "search_orders", status="delivered"))
    extra_field = registry.execute(call("c8", "search_kb", query="退货", lang="zh"))

    flaky, _ = make_registry({"search_kb": "transient_once"}, backoff=0)
    recovered = flaky.execute(call("f1", "search_kb", query="退货"))
    down, _ = make_registry({"search_kb": "transient_always"}, backoff=0, max_retries=2)
    gave_up = down.execute(call("f2", "search_kb", query="退货"))

    email = {"to": ["alice@example.com"], "subject": "周会改期", "body": "改到周四"}
    first = registry.execute(call("e1", "send_email", **email))
    replay = registry.execute(call("e2", "send_email", **email))
    timeout_reg, timeout_box = make_registry(
        {"send_email": "timeout_after_send"}, backoff=0
    )
    timed_out = timeout_reg.execute(call("e3", "send_email", **email))

    slow, _ = make_registry(delay=0.3)
    calls = [
        call(f"p{i}", "get_order_detail", order_id=oid)
        for i, oid in enumerate(["ORD-482913", "ORD-771204", "ORD-330981"])
    ]
    start = time.perf_counter()
    parallel = slow.dispatch(calls)
    parallel_s = time.perf_counter() - start
    start = time.perf_counter()
    serial = slow.dispatch(calls, parallel=False)
    serial_s = time.perf_counter() - start

    assistant = {"role": "assistant", "content": "", "tool_calls": calls}
    history = [
        {"role": "user", "content": "q"},
        assistant,
        *[r.message for r in parallel],
    ]

    tiny, _ = make_registry(max_result_chars=20)
    truncated = tiny.execute(call("t1", "search_orders"))

    results = [
        check("schemas match GOOD_TOOLS", registry.schemas() == GOOD_TOOLS),
        check(
            "ok result",
            ok.ok and ok.payload["result"]["item"] == "蓝牙耳机" and ok.attempts == 1,
        ),
        check(
            "business error not retried",
            missing.payload["error_type"] == "business_error" and missing.attempts == 1,
        ),
        check(
            "pattern -> invalid_arguments",
            bad_pattern.payload["error_type"] == "invalid_arguments"
            and bad_pattern.payload["errors"][0]["field"] == "order_id"
            and bad_pattern.attempts == 0,
        ),
        check(
            "bad json -> invalid_arguments",
            bad_json.payload["error_type"] == "invalid_arguments",
        ),
        check(
            "unknown tool lists available",
            unknown.payload["error_type"] == "unknown_tool"
            and "search_kb" in unknown.payload["message"],
        ),
        check(
            "limit 100 rejected",
            over_limit.payload["error_type"] == "invalid_arguments",
        ),
        check(
            "defaults applied", defaults.ok and defaults.payload["result"]["total"] == 2
        ),
        check(
            "extra field rejected",
            extra_field.payload["error_type"] == "invalid_arguments",
        ),
        check(
            "transient once -> recovered on 2nd attempt",
            recovered.ok and recovered.attempts == 2,
        ),
        check(
            "transient always -> gives up after 3",
            gave_up.payload["error_type"] == "transient_error"
            and gave_up.attempts == 3,
        ),
        check("email sent", first.ok and not first.payload["result"]["duplicate"]),
        check(
            "identical email deduplicated",
            replay.payload["result"]["duplicate"] and len(outbox.sent) == 1,
        ),
        check(
            "side-effect timeout -> status_unknown, no retry",
            timed_out.payload["error_type"] == "status_unknown"
            and timed_out.attempts == 1
            and len(timeout_box.sent) == 1,
        ),
        check(
            "parallel keeps call order",
            [r.call_id for r in parallel] == ["p0", "p1", "p2"]
            and [r.payload["result"]["order_id"] for r in parallel]
            == ["ORD-482913", "ORD-771204", "ORD-330981"],
        ),
        check(
            "parallel faster than serial",
            parallel_s < 0.6 < serial_s and len(serial) == 3,
        ),
        check("tool messages pass protocol check", check_tool_protocol(history) == []),
        check(
            "tool message content is json",
            json.loads(parallel[0].message["content"])["ok"] is True,
        ),
        check(
            "long result truncated",
            truncated.payload.get("truncated") is True
            and len(truncated.payload["result"]) == 20,
        ),
    ]
    failures = [r for r in results if r]
    print(
        f"{len(results) - len(failures)}/{len(results)} passed (parallel {parallel_s:.2f}s, serial {serial_s:.2f}s)"
    )
    for f in failures:
        print(f"FAIL: {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
