"""
tools/yuque/yuque.py - 用网页 cookie 调用语雀内部接口的最小客户端

语雀的公开 OpenAPI(/api/v2)需要个人 Token; 这里用浏览器登录后的 cookie 调用网页自己用的 /api 接口。
这些接口没有公开文档, 是 2026-12-08 在测试文档上逐个验证过的(见 tools/yuque/README.md), 语雀改版后可能失效。

环境变量(放在 .env.dev, 不要提交): YQ_CTOKEN(cookie yuque_ctoken)、YQ_SESSION(cookie _yuque_session)
"""

import os
import re
import secrets
import string
import time

import httpx

BASE = "https://www.yuque.com"


class Yuque:
    def __init__(self, book_id: int, referer: str = BASE):
        ctoken = os.environ["YQ_CTOKEN"]
        self.book_id = book_id
        self.http = httpx.Client(
            base_url=BASE,
            timeout=60,
            cookies={
                "yuque_ctoken": ctoken,
                "_yuque_session": os.environ["YQ_SESSION"],
                "lang": "zh-cn",
            },
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "x-csrf-token": ctoken,
                "x-requested-with": "XMLHttpRequest",
                "Origin": BASE,
                "Referer": referer,
            },
        )

    def _call(self, method: str, path: str, **kwargs) -> dict:
        for attempt in range(3):
            resp = self.http.request(method, path, **kwargs)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"{method} {path} -> HTTP {resp.status_code}: {resp.text[:300]}"
                )
            time.sleep(0.3)
            return resp.json() if resp.text else {}
        raise RuntimeError(f"{method} {path} failed after retries")

    # ---------- read ----------

    def catalog(self) -> list[dict]:
        return self._call(
            "GET", "/api/catalog_nodes", params={"book_id": self.book_id}
        )["data"]

    def doc(self, doc_id: int) -> dict:
        """Full doc incl. 'content' (lake HTML) and 'format'."""
        return self._call(
            "GET", f"/api/docs/{doc_id}", params={"book_id": self.book_id}
        )["data"]

    def doc_markdown(self, doc_id: int) -> str:
        return (
            self._call(
                "GET",
                f"/api/docs/{doc_id}",
                params={"book_id": self.book_id, "mode": "markdown"},
            )["data"].get("sourcecode")
            or ""
        )

    # ---------- content ----------

    def markdown_to_lake(self, markdown: str) -> str:
        return self._call(
            "POST",
            "/api/docs/convert",
            json={"from": "markdown", "to": "lake", "content": markdown},
        )["data"]["content"]

    @staticmethod
    def lake_body(lake: str) -> str:
        """Lake document without its <!doctype>/<meta> header, so it can be appended to another lake document."""
        return re.sub(r"^<!doctype lake>(<meta[^>]*/>)*", "", lake)

    def create_doc(self, title: str, markdown: str) -> dict:
        """Create and publish a lake doc. It is inserted at the TOP of the catalog; move it afterwards."""
        slug = "".join(
            secrets.choice(string.ascii_lowercase + string.digits) for _ in range(16)
        )
        data = self._call(
            "POST",
            "/api/docs",
            json={
                "book_id": self.book_id,
                "type": "Doc",
                "format": "lake",
                "title": title,
                "slug": slug,
                "status": 0,
                "body_draft_asl": self.markdown_to_lake(markdown),
                "insert_to_catalog": True,
            },
        )["data"]
        self.publish(data["id"])
        return data

    def set_content(self, doc_id: int, lake: str) -> None:
        """Replace the whole body of a lake doc and publish it."""
        current = self.doc(doc_id)
        if current.get("format") != "lake":
            raise RuntimeError(
                f"doc {doc_id} has format {current.get('format')}, only lake is supported"
            )
        self._call(
            "PUT",
            f"/api/docs/{doc_id}/content",
            json={
                "format": "lake",
                "body_asl": lake,
                "save_type": "user",
                "draft_version": current.get("draft_version", 0),
            },
        )
        self.publish(doc_id)

    def set_markdown(self, doc_id: int, markdown: str) -> None:
        self.set_content(doc_id, self.markdown_to_lake(markdown))

    def append_markdown(self, doc_id: int, markdown: str) -> None:
        current = self.doc(doc_id)
        self.set_content(
            doc_id, current["content"] + self.lake_body(self.markdown_to_lake(markdown))
        )

    def publish(self, doc_id: int) -> None:
        self._call("PUT", f"/api/docs/{doc_id}/publish", json={})

    def rename_doc(self, doc_id: int, title: str) -> None:
        self._call("PUT", f"/api/docs/{doc_id}", json={"title": title})

    # ---------- catalog ----------

    def _toc(self, action: str, **params) -> None:
        self._call(
            "PUT",
            "/api/catalog_nodes",
            json={"book_id": self.book_id, "action": action, **params},
        )

    def insert_title(self, title: str) -> str:
        """Insert a TITLE (folder) node at the top of the catalog and return its uuid."""
        before = {n["uuid"] for n in self.catalog()}
        self._toc("insert", type="TITLE", title=title)
        new = [
            n for n in self.catalog() if n["uuid"] not in before and n["title"] == title
        ]
        return new[0]["uuid"]

    def rename_node(self, node_uuid: str, title: str) -> None:
        self._toc("edit", node_uuid=node_uuid, title=title)

    def append_child(self, node_uuid: str, parent_uuid: str) -> None:
        """Move node to the end of parent's children."""
        self._toc("appendChild", node_uuid=node_uuid, target_uuid=parent_uuid)

    def move_after(self, node_uuid: str, target_uuid: str) -> None:
        """Move node right after target, as its sibling (same parent as target)."""
        self._toc("moveAfter", node_uuid=node_uuid, target_uuid=target_uuid)
