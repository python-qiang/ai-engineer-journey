"""
framework/free_models.py - 动态获取百炼"免费额度"里还能用的模型, 让调用方优先用免费模型

数据来源(按顺序尝试): 1) 百炼官方 CLI `bl usage free --all --output json`(2026-12-09 起, 需先 `bl auth login --oauth`);
2) 用无头浏览器(playwright + 本机已有的 chromium)打开控制台"免费额度"页面, 截获页面自己请求的
queryFreeTierQuotaAsyn 结果(需要 .env.dev 里的 BAILIAN_COOKIE)。
结果缓存在 .cache/free_models.json(6 小时); 都拿不到时用 FALLBACK(2026-12-08 手工核对过的清单)。
quotaTotal 字段表示**剩余**免费 token; 已过期的额度会被过滤掉。

用法:
    from framework.free_models import free_models
    free_models("text")       # 免费的文本对话模型, 按剩余额度从多到少
    free_models("vision")     # 能看图的免费模型(omni)
    free_models("embedding")  # 免费的 embedding 模型
"""

import glob
import json
import os
import re
import time
from pathlib import Path

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "free_models.json"
CACHE_TTL = 6 * 3600
PAGE = "https://bailian.console.aliyun.com/cn-beijing/costing-balance/free-quota"

# Preferred order inside each kind; models not listed here are appended by remaining quota.
PREFERRED = {
    "text": [
        "qwen4-max",
        "kimi-k3.1-pro",
        "qwen4-35b-a3b",
        "tongyi-xiaomi-analysis-pro",
        "tongyi-xiaomi-analysis-flash",
    ],
    "vision": ["qwen3.5-omni-plus", "qwen3.8-omni-flash"],
    "embedding": ["qwen3-vl-embedding"],
    "rerank": ["qwen3-vl-rerank"],
}
# Free but not usable for our text tasks: role-play / special-purpose models, and glm-5.4 rejects our request parameters (HTTP 400).
# deepseek-v4.1-flash(-1017): dropped 2026-12-09 at the user's request (ignores schema length limits, behaves unlike the qwen models).
EXCLUDED = {
    "glm-5.4",
    "qwen-flash-character",
    "decision-model",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1017",
}
FALLBACK = [
    {"model": m, "quotaTotal": 1.0} for kind in PREFERRED.values() for m in kind
]


def kind_of(model: str) -> str:
    if "rerank" in model:
        return "rerank"
    if "embedding" in model:
        return "embedding"
    if "omni" in model:
        return "omni_realtime" if "realtime" in model else "vision"
    if re.search(r"sambert|tts|cosyvoice", model):
        return "tts"
    if re.search(r"paraformer|asr|captioner|livetranslate|audio|fun-asr", model):
        return "audio"
    if re.search(r"image|video|happyhorse|wan|-mt-", model):
        return "media"
    return "text"


def _browser_executable() -> str | None:
    candidates = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
    )
    return candidates[-1] if candidates else None


def fetch_from_console() -> list[dict]:
    """Open the free-quota page headlessly and collect every freeTierQuotas record the page receives."""
    from playwright.sync_api import sync_playwright

    cookies = []
    for part in os.environ["BAILIAN_COOKIE"].split("; "):
        name, _, value = part.partition("=")
        cookies.append(
            {"name": name, "value": value, "domain": ".aliyun.com", "path": "/"}
        )
    records: dict[str, dict] = {}

    def on_response(resp):
        if "queryFreeTierQuota" not in resp.url:
            return
        try:
            data = resp.json()["data"]["DataV2"]["data"]["data"]
        except (ValueError, KeyError, TypeError):
            return
        for q in (
            (data or {}).get("freeTierQuotas", []) if isinstance(data, dict) else []
        ):
            records[q["model"]] = q

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=_browser_executable(), args=["--no-sandbox"]
        )
        context = browser.new_context(locale="zh-CN")
        context.add_cookies(cookies)
        page = context.new_page()
        page.on("response", on_response)
        page.goto(PAGE, wait_until="networkidle", timeout=90000)
        page.wait_for_timeout(5000)
        browser.close()
    usable = [
        q
        for q in records.values()
        if q.get("quotaStatus") == "VALID"
        and q.get("quotaTotal", 0) > 0
        and q.get("freeTierOnly")
    ]
    if not usable:
        raise RuntimeError(
            "no free-quota records captured (cookie expired or page changed)"
        )
    return usable


def fetch_from_cli() -> list[dict]:
    """Free quota from the official Bailian CLI (`bl usage free`, needs `bl auth login --oauth` once).

    Returned in the same shape as fetch_from_console: quotaTotal is the REMAINING free tokens.
    """
    import shutil
    import subprocess
    from datetime import datetime, timezone

    if not shutil.which("bl"):
        raise RuntimeError("bl (Bailian CLI) not installed")
    out = subprocess.run(
        ["bl", "usage", "free", "--all", "--output", "json"],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    today = datetime.now(timezone.utc).astimezone().date().isoformat()
    usable = [
        {
            "model": r["model"],
            "quotaTotal": float(r["remaining"]),
            "quotaInitTotal": float(r["total"]),
            "expires": r.get("expires"),
            "autoStop": r.get("autoStop"),
            "source": "bl",
        }
        for r in json.loads(out)
        if r.get("remaining", 0) > 0 and (r.get("expires") or today) >= today
    ]
    if not usable:
        raise RuntimeError("bl usage free returned no usable free quota")
    return usable


def load_quotas(refresh: bool = False) -> list[dict]:
    """Remaining free quota per model: Bailian CLI first, headless console scraping as the fallback, then cache."""
    if (
        not refresh
        and CACHE.exists()
        and time.time() - CACHE.stat().st_mtime < CACHE_TTL
    ):
        return json.loads(CACHE.read_text(encoding="utf-8"))
    try:
        quotas = fetch_from_cli()
    except Exception as cli_error:  # noqa: BLE001 - any CLI problem falls through to the old path
        print(
            f"[free_models] bl CLI not usable ({str(cli_error)[:80]}); trying the console page"
        )
        quotas = None
    if quotas is None:
        from playwright.sync_api import Error as PlaywrightError

        try:
            quotas = fetch_from_console()
        except (KeyError, RuntimeError, OSError, PlaywrightError) as e:
            # no cookie, expired cookie, no browser: fall back silently but say so
            print(
                f"[free_models] console not reachable ({str(e)[:80]}); using fallback list"
            )
            return (
                json.loads(CACHE.read_text(encoding="utf-8"))
                if CACHE.exists()
                else FALLBACK
            )
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(quotas, ensure_ascii=False, indent=1), encoding="utf-8")
    return quotas


def free_models(kind: str, refresh: bool = False, min_quota: float = 0) -> list[str]:
    """Free models of one kind, preferred ones first, the rest by remaining quota (largest first).

    min_quota drops models whose remaining free tokens are below it (e.g. an experiment's estimated usage).
    """
    quotas = [
        q
        for q in load_quotas(refresh)
        if kind_of(q["model"]) == kind
        and q["model"] not in EXCLUDED
        and q.get("quotaTotal", 0) >= min_quota
    ]
    by_quota = [
        q["model"] for q in sorted(quotas, key=lambda q: -q.get("quotaTotal", 0))
    ]
    preferred = [m for m in PREFERRED.get(kind, []) if m in by_quota]
    return preferred + [m for m in by_quota if m not in preferred]


def remaining(model: str, refresh: bool = True) -> float:
    """Remaining free tokens of one model (0 if it is not on the free list)."""
    return next(
        (q.get("quotaTotal", 0) for q in load_quotas(refresh) if q["model"] == model), 0
    )


def ensure_quota(estimates: dict[str, float], margin: float = 2.0) -> None:
    """Fail fast before an experiment: every model needs at least margin x its estimated tokens left.

    Raises RuntimeError listing the short models, instead of hitting HTTP 403 halfway through a run.
    Local Ollama models (names with ":") are skipped. "ark/..." and "scnet/..." models are checked against
    those platforms' own balances; SCNet has no auto-stop, so its check is never skipped.
    """
    from framework.providers import ark_free_quota, scnet_free_quota, split

    needs_bailian = any(":" not in m and "/" not in m for m in estimates)
    quotas = (
        {q["model"]: q.get("quotaTotal", 0) for q in load_quotas(refresh=True)}
        if needs_bailian
        else {}
    )
    ark = ark_free_quota() if any(m.startswith("ark/") for m in estimates) else {}
    scnet = scnet_free_quota() if any(m.startswith("scnet/") for m in estimates) else {}

    def left(model: str) -> float:
        if model.startswith("ark/"):
            model_id = split(model)[1]
            matches = [k for k in ark if model_id.startswith(k)]
            return ark[max(matches, key=len)] if matches else 0
        if model.startswith("scnet/"):
            return scnet.get(split(model)[1], 0)
        return quotas.get(model, 0)

    short = {
        m: (left(m), need)
        for m, need in estimates.items()
        if ":" not in m and left(m) < need * margin
    }
    if short:
        detail = ", ".join(
            f"{m}: {left:.0f} left < {need * margin:.0f} needed"
            for m, (left, need) in short.items()
        )
        raise RuntimeError(f"not enough free quota ({detail})")


def best(kind: str) -> str:
    models = free_models(kind)
    if not models:
        raise RuntimeError(f"no free {kind} model available")
    return models[0]


if __name__ == "__main__":
    quotas = load_quotas(refresh=True)
    print(f"{len(quotas)} free models with remaining quota")
    for kind in [
        "text",
        "vision",
        "embedding",
        "rerank",
        "audio",
        "tts",
        "media",
        "omni_realtime",
    ]:
        print(f"  {kind:<14} {free_models(kind)}")
