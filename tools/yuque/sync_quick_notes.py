"""
tools/yuque/sync_quick_notes.py - 把语雀"小记"全部下载到 devenv_temp/references/quick_notes/, 核对后从语雀删除

每开一个任务文件前跑一次(用户 2026-12-09 长期授权删除)。删除 = 移到语雀回收站, 网页 /dashboard/recycles 可恢复。
只删除"本次成功写到本地、且下载后没有再修改"的小记; 任何一步出错都不删。

    python tools/yuque/sync_quick_notes.py            # 下载 + 删除
    python tools/yuque/sync_quick_notes.py --dry-run  # 只下载, 不删除

接口(2026-12-09 从网页前端代码里找到并验证):
    GET    /api/modules/note/notes/NoteController/index   列表(分页)
    GET    /api/modules/note/notes/NoteController/show    单条(content.html)
    DELETE /api/modules/note/notes/NoteOperateController/batchDelete  JSON body {"ids": [...]}, 移到回收站

HTML -> Markdown 的转换照搬自用户的 ~/script/yuque_notes_export/export_yuque_notes.py。
环境变量同 yuque.py: YQ_CTOKEN、YQ_SESSION。
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "devenv_temp" / "references" / "quick_notes"
LOG = ROOT / "devenv_temp" / "references" / "quick_notes_sync.log"
NOTE_API = "/api/modules/note/notes"
PAGE = 20


def client() -> httpx.Client:
    ctoken = os.environ["YQ_CTOKEN"]
    return httpx.Client(
        base_url="https://www.yuque.com",
        timeout=30,
        cookies={"yuque_ctoken": ctoken, "_yuque_session": os.environ["YQ_SESSION"]},
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "x-csrf-token": ctoken,
            "x-requested-with": "XMLHttpRequest",
            "Origin": "https://www.yuque.com",
            "Referer": "https://www.yuque.com/dashboard/notes",
            "User-Agent": "Mozilla/5.0",
        },
    )


def call(http: httpx.Client, method: str, path: str, **kwargs) -> dict:
    resp = http.request(method, path, **kwargs)
    if resp.status_code != 200:
        raise RuntimeError(
            f"{method} {path} -> HTTP {resp.status_code}: {resp.text[:200]}"
        )
    time.sleep(0.3)
    return resp.json()


def list_notes(http) -> list[dict]:
    notes, seen, offset = [], set(), 0
    while True:
        page = call(
            http,
            "GET",
            f"{NOTE_API}/NoteController/index",
            params={
                "offset": offset,
                "q": "",
                "filter_type": "all",
                "status": 0,
                "merge_dynamic_data": 0,
                "order": "content_updated_at",
                "with_pinned_notes": "true",
                "limit": PAGE,
            },
        )
        for note in page.get("pin_notes", []) + page.get("notes", []):
            if note["id"] not in seen:
                seen.add(note["id"])
                notes.append(note)
        if not page.get("has_more"):
            return notes
        offset += PAGE


class HtmlToMarkdown(HTMLParser):
    BLOCK = frozenset(
        {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "tr"}
    )

    def __init__(self):
        super().__init__()
        self.out, self.href, self.lists, self.in_pre = [], None, [], False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in self.BLOCK:
            self.out.append("\n\n")
        if tag == "br":
            self.out.append("\n")
        elif re.fullmatch(r"h[1-6]", tag):
            self.out.append("#" * int(tag[1]) + " ")
        elif tag == "blockquote":
            self.out.append("> ")
        elif tag == "pre":
            self.in_pre = True
            self.out.append("```\n")
        elif tag in ("ul", "ol"):
            self.lists.append([tag, 0])
        elif tag == "li":
            indent = "  " * max(len(self.lists) - 1, 0)
            if self.lists and self.lists[-1][0] == "ol":
                self.lists[-1][1] += 1
                self.out.append(f"\n{indent}{self.lists[-1][1]}. ")
            else:
                self.out.append(f"\n{indent}- ")
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag == "code" and not self.in_pre:
            self.out.append("`")
        elif tag == "a":
            self.href = a.get("href")
            self.out.append("[")
        elif tag == "img" and a.get("src"):
            self.out.append(f"![]({a['src']})")
        elif tag == "hr":
            self.out.append("\n\n---\n\n")

    def handle_endtag(self, tag):
        if tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag == "code" and not self.in_pre:
            self.out.append("`")
        elif tag == "pre":
            self.in_pre = False
            self.out.append("\n```")
        elif tag == "a":
            self.out.append(f"]({self.href})" if self.href else "]")
            self.href = None
        elif tag in ("ul", "ol") and self.lists:
            self.lists.pop()
            self.out.append("\n")
        if tag in self.BLOCK:
            self.out.append("\n\n")

    def handle_data(self, data):
        self.out.append(data)


def to_markdown(html_text: str) -> str:
    parser = HtmlToMarkdown()
    parser.feed(html_text)
    text = re.sub(r"[ \t]+\n", "\n", "".join(parser.out))
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def local_time(iso: str) -> str:
    if not iso:
        return ""
    dt = datetime.strptime(iso[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return dt.astimezone().strftime("%Y-%m-%d %H:%M")


def safe_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\r\n\t]', "_", name).strip()[:40] or "untitled"


def version(note: dict) -> str:
    """What must stay the same between download and delete (an edit in between means: keep it for next time)."""
    content = note.get("content") if isinstance(note.get("content"), dict) else {}
    return f"{note.get('updated_at')}|{content.get('updated_at')}"


def export(http, item) -> tuple[Path, str] | None:
    data = call(
        http,
        "GET",
        f"{NOTE_API}/NoteController/show",
        params={"id": item["id"], "merge_dynamic_data": 0},
    )
    note = data.get("data", data)
    body = to_markdown((note.get("content") or {}).get("html", ""))
    if not body.strip():
        print(f"  skip {item['id']}: empty body")
        return None
    first_line = next((line for line in body.splitlines() if line.strip()), "")
    title = re.sub(r"[#>*`\[\]!]", "", first_line).strip()
    created = local_time(note.get("created_at", ""))
    updated = local_time(
        (note.get("content") or {}).get("updated_at") or note.get("updated_at", "")
    )
    tags = [t.get("name", "") for t in note.get("tags") or []]
    meta = f"> 创建: {created}  更新: {updated}" + (
        "  标签: " + ", ".join(f"#{t}" for t in tags) if tags else ""
    )
    for old in OUT_DIR.glob(f"*_{note['id']}.md"):
        old.unlink()
    path = OUT_DIR / f"{created[:10]}_{safe_name(title)}_{note['id']}.md"
    path.write_text(f"{meta}\n\n{body}", encoding="utf-8")
    if body not in path.read_text(encoding="utf-8"):
        raise RuntimeError(f"verification failed for {path}")
    return path, title


def main(dry_run: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    http = client()
    notes = list_notes(http)
    print(f"{len(notes)} notes on Yuque")
    exported = {}
    for item in notes:
        result = export(http, item)
        if result:
            exported[item["id"]] = (version(item), *result)
            print(f"  saved {result[0].name}")
    if dry_run or not exported:
        print("dry run: nothing deleted" if dry_run else "nothing to delete")
        return

    current = {n["id"]: version(n) for n in list_notes(http)}
    to_delete = [
        nid for nid, (ver, _, _) in exported.items() if current.get(nid) == ver
    ]
    changed = sorted(set(exported) - set(to_delete))
    if changed:
        print(
            f"  keep {changed}: edited or gone after download, will be picked up next time"
        )
    if to_delete:
        call(
            http,
            "DELETE",
            f"{NOTE_API}/NoteOperateController/batchDelete",
            json={"ids": to_delete},
        )
    remaining = {n["id"] for n in list_notes(http)}
    failed = [nid for nid in to_delete if nid in remaining]
    with open(LOG, "a", encoding="utf-8") as log:
        for nid in to_delete:
            _, path, title = exported[nid]
            status = "FAILED" if nid in failed else "moved to recycle bin"
            log.write(
                json.dumps(
                    {
                        "time": datetime.now(timezone.utc)
                        .astimezone()
                        .isoformat(timespec="seconds"),
                        "id": nid,
                        "title": title,
                        "file": path.name,
                        "status": status,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        f"deleted {len(to_delete) - len(failed)} notes (in the Yuque recycle bin){f'; FAILED: {failed}' if failed else ''}"
    )


if __name__ == "__main__":
    main("--dry-run" in sys.argv)
