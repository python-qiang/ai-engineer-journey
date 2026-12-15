"""Grading helpers the product eval set needs, copied from the learning repo (weeks 12-13) so evals/ stands alone."""

import re
from functools import cache

from codebase_intel.agent import code_tools as ct

REFUSAL = [
    "不存在",
    "没有找到",
    "未找到",
    "找不到",
    "没有这个",
    "没有该",
    "没有提到",
    "没有相关",
    "not found",
    "does not exist",
    # added in week 13 13a: correct refusals phrased differently were graded wrong (week12 notes §1.2)
    "没有内置",
    "未内置",
    "不内置",
    "不提供",
    "没有提供",
    "没有任何",
    "没有。",
]


_PYTHON_ATTRS = frozenset(dir(type)) - frozenset(dir(object)) | {
    "__dict__",
    "__class__",
    "__module__",
}


_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)(?:\(\))?`")


@cache
def _identifiers() -> frozenset[str]:
    """Every identifier in the httpx source (attributes like self._mounts are not definitions)."""
    words = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    return frozenset(
        w for d in ct._graph().defs.values() for w in words.findall(d.source)
    )


def unknown_symbols(answer: str) -> list[str]:
    """httpx-looking names in backticks that the call graph does not know (fabricated or misspelled).

    Only checked: names starting with httpx., names whose first part is an httpx class (Client.xxx), and bare _private names.
    Stdlib / third-party names (time.perf_counter, httpcore.ConnectionPool), modules and file names are skipped:
    the first audit flagged those, they are not evidence errors."""
    graph = ct._graph()
    qualnames = set(graph.defs) | set(graph.classes)
    tails = {q.rsplit(".", 1)[-1] for q in qualnames}
    classes = {q.rsplit(".", 1)[-1]: q for q in graph.classes}
    modules = {q.rsplit(".", 1)[0] for q in qualnames} | {
        q.split(".")[1] for q in qualnames if "." in q
    }
    bad = []
    for name in dict.fromkeys(_SYMBOL_RE.findall(answer)):
        parts = name.split(".")
        if parts[0] == "httpx" and len(parts) == 3 and parts[1] in classes:
            parts = parts[1:]  # public alias with a member: httpx.URL.join -> URL.join
        if name in _PYTHON_ATTRS:
            continue  # __bases__, __class__, ...: Python's own attributes, not httpx code
        if parts[0] == "httpx":
            ok = (
                name in qualnames
                or any(
                    q.startswith(name + ".") for q in qualnames
                )  # a module such as httpx._client
                or (
                    len(parts) == 2 and parts[1] in tails
                )  # public alias such as httpx.Client
            )
        elif parts[0] in classes and len(parts) == 2:
            ok = (
                graph.lookup_method(classes[parts[0]], parts[1]) is not None
                or parts[1] in tails
                or (
                    parts[1].isupper() and parts[1] in _identifiers()
                )  # enum members: ClientState.CLOSED
            )
        elif len(parts) == 1 and name.startswith("_"):
            ok = name in tails or name in modules or name in _identifiers()
        else:
            continue
        if not ok:
            bad.append(name)
    return bad


_LOCATION_RE = re.compile(r"(httpx/[A-Za-z0-9_/]+\.py):(\d+)")


def _display(qualname: str) -> str:
    """httpx._models.Response.read -> Response.read; module-level functions keep only their name."""
    d = ct._graph().defs[qualname]
    return f"{d.cls.rsplit('.', 1)[-1]}.{d.name}" if d.cls else d.name


def grade_wide(task: dict, answer: str) -> dict:
    """Names: Class.method / function name present. Locations: the expected file:line present.
    Bad locations: cited file:line that is no definition start at all (fabricated or a call-site line)."""
    text = answer.lower()
    names = [q for q in task["affected"] if _display(q).lower() not in text]
    cited = {f"{p}:{n}" for p, n in _LOCATION_RE.findall(answer)}
    locs = [q for q, loc in task["affected"].items() if loc not in cited]
    starts = {f"{d.path}:{d.lineno}" for d in ct._graph().defs.values()}
    return {
        "missing_names": names,
        "missing_locations": locs,
        "bad_locations": sorted(cited - starts),
        "location_recall": 1 - len(locs) / len(task["affected"]),
        "correct": not names and not locs,
    }


def grade_hard(task: dict, answer: str, n_tool_calls: int) -> bool:
    if n_tool_calls == 0:
        return False
    text = answer.lower()
    positions = []
    for k in task["keywords"]:
        options = k if isinstance(k, tuple) else (k,)
        found = [text.find(o.lower()) for o in options if o.lower() in text]
        if not found:
            return False
        positions.append(min(found))
    if task.get("ordered"):
        last = -1
        for k in task["keywords"]:
            # the first occurrence after the previous keyword, so "send" inside "_send_handling_auth" does not count twice
            idx = text.find(k.lower(), last + 1)
            if idx < 0:
                return False
            last = idx
    return True
