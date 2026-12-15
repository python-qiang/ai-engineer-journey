"""
diffs.py - a unified diff (git diff / .patch) -> the functions and methods it changes, without any model

The indexed repository is the code *before* the change, so the old side of each hunk is what counts: a removed or
modified line marks the definition that contains it; a pure insertion marks the definition at the insertion point.
"""

import re
from dataclasses import dataclass, field

from .callgraph import CallGraph

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")
MAX_DIFF_BYTES = 60_000


class DiffRejected(ValueError):
    """Not a unified diff, or nothing in it maps to code of this repository."""


@dataclass
class FileChange:
    path: str
    old_lines: set[int] = field(default_factory=set)


def parse_unified_diff(text: str) -> list[FileChange]:
    if len(text.encode()) > MAX_DIFF_BYTES:
        raise DiffRejected(f"diff is over {MAX_DIFF_BYTES} bytes")
    files: list[FileChange] = []
    current: FileChange | None = None
    old = 0
    for line in text.splitlines():
        if line.startswith("--- "):
            current = None
        elif line.startswith("+++ "):
            path = line[4:].split("\t")[0].strip()
            path = path.removeprefix("b/")
            current = None if path == "/dev/null" else FileChange(path)
            if current:
                files.append(current)
        elif current is not None and (m := HUNK.match(line)):
            old = int(m.group(1))
        elif current is not None and old:
            if line.startswith("-"):
                current.old_lines.add(old)
                old += 1
            elif line.startswith("+"):
                current.old_lines.add(
                    max(old - 1, 1)
                )  # an insertion belongs to the code just before it
            elif line.startswith(" ") or line == "":
                old += 1
    if not files or not any(f.old_lines for f in files):
        raise DiffRejected("not a unified diff (no +++ file header with @@ hunks)")
    return files


def changed_definitions(
    graph: CallGraph, files: list[FileChange]
) -> tuple[list, list[str]]:
    """(definitions whose lines the diff touches, innermost first per line; files the repository does not have)."""
    by_path: dict[str, list] = {}
    for d in graph.defs.values():
        by_path.setdefault(d.path, []).append(d)
    changed, ignored = {}, []
    for f in files:
        defs = by_path.get(f.path)
        if not defs:
            ignored.append(f.path)
            continue
        for n in sorted(f.old_lines):
            inside = [d for d in defs if d.lineno <= n <= d.end_lineno]
            if inside:
                d = max(
                    inside, key=lambda d: d.lineno
                )  # the innermost (a method, not its class)
                changed.setdefault(d.qualname, d)
    return list(changed.values()), ignored
