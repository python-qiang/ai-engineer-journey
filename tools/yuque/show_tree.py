"""Print the current catalog of the AI Agent knowledge base as an indented tree (read-only)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from yuque import Yuque  # noqa: E402


def tree(nodes: list[dict]) -> list[tuple[int, dict]]:
    by_parent: dict[str, list[dict]] = {}
    for n in nodes:
        by_parent.setdefault(n.get("parent_uuid") or "", []).append(n)
    out = []

    def walk(parent, depth):
        for n in by_parent.get(parent, []):
            out.append((depth, n))
            walk(n["uuid"], depth + 1)

    walk("", 0)
    return out


if __name__ == "__main__":
    nodes = Yuque(68612956).catalog()
    for depth, n in tree(nodes):
        print("  " * depth + ("[+] " if n["type"] == "TITLE" else "- ") + n["title"])
    print("total nodes:", len(nodes), "docs:", sum(1 for n in nodes if n.get("doc_id")))
