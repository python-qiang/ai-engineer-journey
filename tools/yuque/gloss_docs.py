"""
Add Chinese glosses to the first use of AI terms in every doc of the knowledge base (tools/gloss.py rules).

Only inserts "(注解)" text; nothing is removed. Before each write the current Markdown is saved to
devenv_temp/yuque_backup/before_gloss/<doc_id>.md. Progress is kept in gloss_done.json, so it can resume.
Usage: python tools/yuque/gloss_docs.py [--dry-run]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss import add_glosses  # noqa: E402
from yuque import Yuque  # noqa: E402

BOOK_ID = 68612956
WORK = Path(__file__).resolve().parents[2] / "devenv_temp" / "yuque_backup"
BACKUP = WORK / "before_gloss"
DONE = WORK / "gloss_done.json"

if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    yq = Yuque(BOOK_ID, referer="https://www.yuque.com/u26340578/lvgyg9")
    done = set(json.loads(DONE.read_text())) if DONE.exists() else set()
    BACKUP.mkdir(parents=True, exist_ok=True)
    docs = [
        n
        for n in yq.catalog()
        if n.get("doc_id") and n["title"] != "00 知识库导航" and n["doc_id"] not in done
    ]
    total = 0
    for node in docs:
        markdown = yq.doc_markdown(node["doc_id"])
        updated, added = add_glosses(markdown)
        total += len(added)
        print(
            f"{'[dry] ' if dry_run else ''}{node['title'][:40]:<42} +{len(added)} {added[:8]}"
        )
        if dry_run:
            continue
        if added:
            (BACKUP / f"{node['doc_id']}.md").write_text(markdown, encoding="utf-8")
            yq.set_markdown(node["doc_id"], updated)
        done.add(node["doc_id"])
        DONE.write_text(json.dumps(sorted(done)), encoding="utf-8")
    print(f"{len(docs)} docs, {total} glosses {'to add' if dry_run else 'added'}")
