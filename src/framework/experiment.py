"""
framework/experiment.py - Mini experiment runner (04e).

Runs several prompt variants over one dataset, optionally several times, and reports
per-variant metrics. Deliberately small: no caching, no parallelism, no plugins.

    evaluator(content, item) -> dict
        must contain "correct": True / False / None (None = invalid, cannot judge);
        any other bool values (e.g. "strict_json") are reported as rates.
    Variants with `tools` (week 4) call evaluator(content, item, tool_calls) instead, and records keep tool_calls.
"""

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from framework.chat import stream_chat
from framework.consts import beijing_openai_base_http_api_url


@dataclass
class Variant:
    name: str
    build_messages: Callable[[dict], list[dict]]
    model: str
    url: str = beijing_openai_base_http_api_url
    enable_thinking: bool = False
    response_format: dict | None = None
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None


def _call(variant, item, evaluator):
    record = {
        "variant": variant.name,
        "model": variant.model,
        "content": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "error": None,
        "metrics": {},
    }
    start = time.time()
    tool_calls = [] if variant.tools else None
    try:
        content, usage, _ = stream_chat(
            variant.build_messages(item),
            model=variant.model,
            url=variant.url,
            enable_thinking=variant.enable_thinking,
            print_content=False,
            response_format=variant.response_format,
            tools=variant.tools,
            tool_choice=variant.tool_choice,
            tool_calls=tool_calls,
        )
        record["content"] = content
        if usage:
            record["prompt_tokens"] = usage.get("prompt_tokens")
            record["completion_tokens"] = usage.get("completion_tokens")
        if tool_calls is None:
            record["metrics"] = evaluator(content, item)
        else:
            record["tool_calls"] = tool_calls
            record["metrics"] = evaluator(content, item, tool_calls)
    except (RuntimeError, httpx.HTTPError) as e:
        record["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    record["latency"] = time.time() - start
    return record


def run_experiment(name, dataset, variants, evaluator, repeats=1):
    """Return {"name", "repeats", "records"}; every record carries variant, run and item index."""
    records = []
    for run in range(1, repeats + 1):
        for variant in variants:
            for index, item in enumerate(dataset):
                record = _call(variant, item, evaluator)
                record.update({"run": run, "item": index})
                records.append(record)
    return {
        "name": name,
        "repeats": repeats,
        "n_items": len(dataset),
        "records": records,
    }


def summarize(result, variant):
    records = [r for r in result["records"] if r["variant"] == variant]
    ok = [r for r in records if not r["error"]]
    per_run = [
        sum(r["metrics"]["correct"] is True for r in ok if r["run"] == run)
        for run in range(1, result["repeats"] + 1)
    ]
    rate_keys = sorted(
        {
            k
            for r in ok
            for k, v in r["metrics"].items()
            if k != "correct" and isinstance(v, bool)
        }
    )
    with_usage = [r for r in ok if r["prompt_tokens"] is not None]
    return {
        "correct_per_run": per_run,
        "correct_mean": statistics.mean(per_run),
        "invalid": sum(r["metrics"]["correct"] is None for r in ok),
        "error": len(records) - len(ok),
        "rates": {
            k: sum(r["metrics"][k] is True for r in ok) / len(ok) if ok else None
            for k in rate_keys
        },
        "usage": f"{len(with_usage)}/{len(records)}",
        "avg_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in with_usage)
        if with_usage
        else None,
        "avg_completion_tokens": statistics.mean(
            r["completion_tokens"] or 0 for r in with_usage
        )
        if with_usage
        else None,
        "avg_latency": statistics.mean(r["latency"] for r in records),
    }


def print_report(result):
    variants = list(dict.fromkeys(r["variant"] for r in result["records"]))
    summaries = {v: summarize(result, v) for v in variants}
    rate_keys = sorted({k for s in summaries.values() for k in s["rates"]})
    n = result["n_items"]
    print(f"\n## {result['name']} (n={n}, repeats={result['repeats']})\n")
    print(
        "| Variant | correct per run | mean | invalid | error | "
        + " | ".join(rate_keys)
        + (" | " if rate_keys else "")
        + "avg prompt tok | avg out tok | usage | avg lat(s) |"
    )
    print("|" + "---|" * (9 + len(rate_keys)))
    for v, s in summaries.items():
        rates = "".join(f"{s['rates'][k]:.0%} | " for k in rate_keys)
        prompt_tok = (
            "-" if s["avg_prompt_tokens"] is None else f"{s['avg_prompt_tokens']:.0f}"
        )
        out_tok = (
            "-"
            if s["avg_completion_tokens"] is None
            else f"{s['avg_completion_tokens']:.0f}"
        )
        print(
            f"| {v} | {'/'.join(map(str, s['correct_per_run']))} (of {n}) | {s['correct_mean']:.1f} | "
            f"{s['invalid']} | {s['error']} | {rates}{prompt_tok} | {out_tok} | {s['usage']} | {s['avg_latency']:.2f} |"
        )
    return summaries


def save(result, path):
    Path(path).write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
