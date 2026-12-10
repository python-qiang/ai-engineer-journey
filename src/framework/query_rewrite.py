"""
framework/query_rewrite.py - 检索前改写问题: 翻译 / HyDE / Multi-Query / 分解 / 迭代检索的追问

每种改写是一次 LLM 调用(JSON Mode), 结果按 (技术, 模型, 问题, 额外输入) 缓存在 .cache/rewrite/, 10d 对比、10e 流水线共用。
prompt 里写明语料是什么语言, 改写结果用语料的语言(httpx 是英文, 第 6-8 周的样例语料是中文)。
"""

import contextlib
import hashlib
import json
import time
from pathlib import Path

from framework.chat import stream_chat

REWRITE_MODEL = "qwen4-max"
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "rewrite"

PROMPTS = {
    "translate": (
        "把用户的问题翻译成{lang}, 用于在{corpus}里检索。代码标识符、参数名、报错原文保持原样。"
        '如果问题本来就是{lang}, 原样返回。只输出 JSON: {{"query": "..."}}'
    ),
    "hyde": (
        "你是{corpus}的作者。针对用户的问题, 用{lang}写一段 60-120 词的文档段落, 像正式文档那样直接给出答案, "
        "可以包含代码标识符。不确定的细节也照常写, 这段文字只用于检索, 不会给用户看。"
        '只输出 JSON: {{"passage": "..."}}'
    ),
    "multi_query": (
        "为了在{corpus}里检索, 把用户的问题改写成 3 个不同角度的{lang}搜索查询: 换用词、换说法、补上问题里隐含的概念。"
        '只输出 JSON: {{"queries": ["...", "...", "..."]}}'
    ),
    "decompose": (
        "判断用户的问题是否包含多个需要分别查找的信息点(例如对比两样东西, 或者先问 A 再问和 A 相关的 B)。"
        "如果是, 拆成 2-3 个可以独立检索的{lang}子问题; 如果不是, 只给 1 个{lang}问题。"
        '只输出 JSON: {{"sub_questions": ["..."]}}'
    ),
    "follow_up": (
        "下面是用户的问题和已经从{corpus}检索到的段落。判断这些段落是否已经包含回答问题需要的全部信息。"
        "如果缺信息, 写一个{lang}检索查询去找缺的那部分(例如段落里提到但没有解释的参数、版本号、依赖包名、人名)。"
        '只输出 JSON: {{"enough": true 或 false, "query": "缺信息时的检索查询, 不缺时为空字符串"}}'
    ),
}
FIELDS = {
    "translate": "query",
    "hyde": "passage",
    "multi_query": "queries",
    "decompose": "sub_questions",
    "follow_up": None,
}
HTTPX_CORPUS = {"lang": "英文", "corpus": "httpx(Python HTTP 客户端库)的英文官方文档"}

stats = {
    "calls": 0,
    "errors": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "seconds": 0.0,
}


def _cache_file(model: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{model}.json"


def rewrite(
    technique: str,
    question: str,
    context: str = "",
    corpus: dict = HTTPX_CORPUS,
    model: str = REWRITE_MODEL,
) -> dict:
    """Run one rewrite technique; returns the parsed JSON plus "usage" / "seconds" of the original call.

    `context` is only used by follow_up (the passages retrieved so far). Invalid JSON returns {"error": raw}.
    """
    system = PROMPTS[technique].format(**corpus)
    user = f"问题: {question}" + (
        f"\n\n已检索到的段落:\n\n{context}" if context else ""
    )
    key = hashlib.sha256(
        json.dumps([technique, system, user], ensure_ascii=False).encode()
    ).hexdigest()
    path = _cache_file(model)
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if key not in cache:
        start = time.perf_counter()
        content, usage, _ = stream_chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            model=model,
            print_content=False,
            response_format={"type": "json_object"},
        )
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            # JSON Mode only guarantees valid JSON; qwen4-max sometimes returns a bare list (week 3 saw this too)
            parsed = {"error": content}
        parsed.update(
            usage=usage,
            seconds=round(time.perf_counter() - start, 2),
            model=model,
            technique=technique,
        )
        cache[key] = parsed
        path.write_text(
            json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    result = cache[key]
    stats["calls"] += 1
    stats["errors"] += "error" in result
    stats["prompt_tokens"] += (result.get("usage") or {}).get("prompt_tokens", 0)
    stats["completion_tokens"] += (result.get("usage") or {}).get(
        "completion_tokens", 0
    )
    stats["seconds"] += result.get("seconds", 0.0)
    return result


def queries_from(technique: str, result: dict, original: str) -> list[str]:
    """The search strings a technique produces; falls back to the original question on bad output.

    A bare JSON list (wrong shape, but valid JSON) is accepted for list-valued techniques.
    """
    field = FIELDS[technique]
    value = result.get(field) if field else None
    if value is None and "error" in result:
        with contextlib.suppress(json.JSONDecodeError):
            raw = json.loads(result["error"])
            value = raw if isinstance(raw, list) else None
    if isinstance(value, str) and value.strip():
        return [value]
    if isinstance(value, list):
        values = [v for v in value if isinstance(v, str) and v.strip()]
        if values:
            return values
    return [original]
