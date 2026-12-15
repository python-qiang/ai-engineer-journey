"""
repos.py - 仓库导入与索引: 来源校验 -> 取代码 -> 解析调用图 -> 文档切分 + 向量化 -> 仓库地图

- 来源只有两种, 都在服务端校验(客户端传什么都不能让服务读到白名单外的文件):
  local: 本机目录, 必须在 ALLOWED_ROOTS 里(解析符号链接之后再判断), 包里的 .py 也不能是指向外面的链接;
  git: 只接受 https://github.com/<owner>/<repo>, ref 必须是 tag / 分支名(不能以 - 开头, 防止被当成 git 参数),
  浅克隆、禁用符号链接、不弹密码输入, 有超时和大小上限
- 状态存在 SQLite(RepoStore): queued -> cloning -> parsing -> embedding -> ready / failed, 每一步写进度;
  服务重启后 ready 的仓库按需重建索引(调用图几秒; 文档向量走 embedding 缓存, 不再花钱), 没做完的重新排队
- 内置一个 httpx 仓库(id = "httpx"), 用产品原样回答, 和评估集同一套工具和 prompt
"""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from ..agent import code_tools as ct
from ..agent.adapters import payload, to_langchain
from ..agent.code_tools import top_indices
from ..agent.embeddings import embed_many
from ..agent.errors import BusinessError
from ..agent.product import SYSTEMS, product_tools
from ..config import APP_ROOT, REPOS_DIR
from ..domain.answer import Answer
from ..domain.callgraph import CallGraph
from ..domain.chunking import Chunk, chunk_sections
from ..domain.corpus import CHUNK_OVERLAP, CHUNK_SIZE, HTTPX_DIR
from ..domain.parsing import parse_markdown
from ..domain.testmap import with_tests
from .service import ProductService

ROOT = APP_ROOT  # relative local paths are resolved against it
CLONE_DIR = REPOS_DIR
# local imports are only allowed below these directories (comma-separated SERVICE_ALLOWED_ROOTS adds more)
ALLOWED_ROOTS = (CLONE_DIR,) + tuple(
    Path(p) for p in os.environ.get("SERVICE_ALLOWED_ROOTS", "").split(",") if p
)
GIT_URL_RE = re.compile(
    r"https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?"
)
REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
CLONE_TIMEOUT = 180
MAX_REPO_MB = 200
MAX_PY_FILES = 3000
MAX_DOC_CHARS = 3_000_000
EMBED_BATCH = 50
BUILTIN_ID = "httpx"

Status = Literal["queued", "cloning", "parsing", "embedding", "ready", "failed"]


class LocalSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["local"]
    path: str = Field(
        description="本机目录(绝对路径, 或相对项目根目录), 必须在服务端白名单里"
    )


class GitSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["git"]
    url: str = Field(description="https://github.com/<owner>/<repo>")
    ref: str = Field(description="tag 或分支名, 如 1.10.0; 固定版本才能复现")


class RepoSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: Annotated[LocalSource | GitSource, Field(discriminator="type")]
    package: str = Field(
        description="要分析的 Python 包目录名(相对仓库根目录), 如 starlette"
    )
    label: str | None = Field(
        None, max_length=80, description="显示名, 默认 <包名> <ref>"
    )


class RepoRejected(Exception):
    """The source failed validation; nothing was read or cloned."""


class RepoNotFound(Exception):
    pass


class SourceNotFound(Exception):
    """The path is not a source or doc file of this repository (or the line is outside it)."""


SNIPPET_RADIUS = 20
SOURCE_SUFFIXES = (".py", ".md")
MAX_SOURCE_BYTES = 1_000_000


def read_snippet(index: "RepoIndex", path: str, line: int) -> dict:
    """Lines around `line` of a file the evidence cites (httpx/_client.py:879, docs/advanced/timeouts.md).
    Only .py / .md files inside the repository root, after resolving links; anything else looks missing."""
    if not path or path.startswith("/") or "\\" in path or "\x00" in path:
        raise SourceNotFound(path)
    root = index.root.resolve()
    target = (root / path).resolve()
    if (
        not target.is_relative_to(root)
        or target.suffix not in SOURCE_SUFFIXES
        or not target.is_file()
        or target.stat().st_size > MAX_SOURCE_BYTES
    ):
        raise SourceNotFound(path)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    if not 1 <= line <= max(len(lines), 1):
        raise SourceNotFound(f"{path}:{line}")
    start = max(1, line - SNIPPET_RADIUS)
    end = min(len(lines), line + SNIPPET_RADIUS)
    return {
        "path": str(target.relative_to(root)),
        "line": line,
        "start": start,
        "end": end,
        "total_lines": len(lines),
        "language": "python" if target.suffix == ".py" else "markdown",
        "lines": lines[start - 1 : end],
    }


LOCATION_RE = re.compile(
    r"((?:[A-Za-z_][\w-]*/)+[\w-]+\.py):(\d+)|((?:docs/[\w./-]+|CHANGELOG)\.md)"
)


def check_evidence(index: "RepoIndex", rows: list) -> list:
    """Each evidence row's first cited location, checked against the repository (no model involved).
    A row marked 确认 whose location does not exist, or is a call site rather than a definition, is exactly the
    kind of error week 16's graders counted; the UI shows it instead of trusting the label."""
    starts = {f"{d.path}:{d.lineno}" for d in index.graph.defs.values()}
    root = index.root.resolve()
    lengths: dict[str, int] = {}

    def length(path: str) -> int:
        if path not in lengths:
            target = (root / path).resolve()
            ok = target.is_relative_to(root) and target.is_file()
            lengths[path] = (
                len(target.read_text(errors="replace").splitlines()) if ok else 0
            )
        return lengths[path]

    for row in rows:
        m = LOCATION_RE.search(row.evidence)
        if not m:
            continue
        py, line, doc = m.groups()
        if doc:
            row.location = doc
            row.location_status = "doc" if length(doc) else "missing"
            continue
        row.location = f"{py}:{line}"
        if not 1 <= int(line) <= length(py):
            row.location_status = "missing"
        else:
            row.location_status = "definition" if row.location in starts else "line"
    return rows


class RepoNotReady(Exception):
    def __init__(self, repo_id: str, status: str):
        super().__init__(f"repo {repo_id} is {status}")
        self.status = status


@dataclass
class RepoIndex:
    repo_id: str
    name: str
    label: str
    root: Path
    graph: CallGraph
    chunks: list[Chunk] = field(default_factory=list)
    matrix: np.ndarray | None = None

    @property
    def builtin(self) -> bool:
        return self.repo_id == BUILTIN_ID

    @cached_property
    def tests_reaching(self) -> dict[str, set[str]] | None:
        """19f: function -> tests whose static call paths reach it (the repository's tests/ next to the package);
        None when the repository has no tests directory. Built once per index, on first use."""
        tm = with_tests(self.graph, self.root / "tests")
        return tm.tests_reaching() if tm else None

    def stats(self) -> dict:
        labels = Counter(e.label for e in self.graph.edges)
        return {
            "modules": len(self.graph.modules),
            "functions": sum(1 for d in self.graph.defs.values() if not d.cls),
            "methods": sum(1 for d in self.graph.defs.values() if d.cls),
            "classes": len(self.graph.classes),
            "call_edges": dict(sorted(labels.items())),
            "doc_chunks": len(self.chunks),
        }

    def repo_map(self) -> list[dict]:
        """Deterministic navigation layer (quick note on Wiki vs RAG): module -> public functions and classes."""
        rows = []
        for module in sorted(self.graph.modules):
            names = self.graph.module_funcs.get(module, {})
            public = sorted(n for n in names if not n.startswith("_"))
            defs = [d for d in self.graph.defs.values() if d.module == module]
            rows.append(
                {
                    "module": module,
                    "path": defs[0].path if defs else None,
                    "classes": sorted(
                        n for n, q in names.items() if q in self.graph.classes
                    ),
                    "public": public[:20],
                    "definitions": len(defs),
                }
            )
        return rows

    def search_docs(self, query: str, top_k: int = 3) -> list[dict]:
        """Dense top-k only (the httpx repo keeps week 13's dense -> LLM rerank pipeline)."""
        if self.matrix is None:
            raise BusinessError(f"{self.label} has no indexed docs")
        vector = np.array(embed_many([query])[0])
        hits = top_indices(self.matrix @ (vector / np.linalg.norm(vector)), top_k)
        return [
            {
                "source": self.chunks[i].metadata.get("source"),
                "section": self.chunks[i].metadata.get("section"),
                "text": self.chunks[i].text,
            }
            for i in hits
        ]


def tools_for(index: RepoIndex, version: str = "v2_prompt") -> list:
    """The httpx repo gets the week 16 product tools unchanged; other repos get the five code tools on their own
    call graph, plus a dense search_docs when they have docs."""
    if index.builtin:
        return product_tools(version)
    specs = ct.code_tools_for(index.graph, index.name)
    if version in ("v2_tool", "v2"):
        func, args_model, description = specs["get_impact"]

        def impact_with_locations(**kw):
            result = func(**kw)
            result["locations"] = {
                q: f"{index.graph.defs[q].path}:{index.graph.defs[q].lineno}"
                for names in result["affected_by_hop"].values()
                for q in names
            }
            return result

        specs["get_impact"] = (
            impact_with_locations,
            args_model,
            description
            + " 每个受影响方法附带定义位置(locations: 限定名 -> 文件:行号)。",
        )
    tools = to_langchain(specs=specs)
    if index.matrix is not None:
        _, args_model, description = ct.TOOLS["search_docs"]
        tools.insert(
            0,
            StructuredTool.from_function(
                func=lambda **kw: payload(index.search_docs(**kw)),
                name="search_docs",
                description=description.replace("httpx", index.name),
                args_schema=args_model,
            ),
        )
    return tools


def system_for(index: RepoIndex, version: str = "v2_prompt") -> str:
    """The product prompt with the repository's name; unchanged for httpx (asserted in 17b's tests)."""
    text = SYSTEMS[version]
    if index.builtin:
        return text
    return text.replace("httpx 0.29.0", index.label).replace("httpx", index.name)


# ---------- source validation ----------


def _inside(path: Path, roots) -> bool:
    return any(path.is_relative_to(r.resolve()) for r in roots)


def resolve_local(path: str, package: str) -> tuple[Path, Path]:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    try:
        root = p.resolve(strict=True)
    except (FileNotFoundError, RuntimeError) as e:
        raise RepoRejected(f"path does not exist: {path}") from e
    if not root.is_dir() or not _inside(root, ALLOWED_ROOTS):
        raise RepoRejected(f"path is not an allowed directory: {path}")
    return root, check_package(root, package)


def check_package(root: Path, package: str) -> Path:
    if not NAME_RE.fullmatch(package):
        raise RepoRejected(f"package must be a plain directory name: {package!r}")
    pkg = (root / package).resolve()
    if not pkg.is_dir() or not pkg.is_relative_to(root):
        raise RepoRejected(f"package directory not found inside the repo: {package}")
    files = list(pkg.rglob("*.py"))
    if not files:
        raise RepoRejected(f"no .py files under {package}")
    if len(files) > MAX_PY_FILES:
        raise RepoRejected(f"too many .py files ({len(files)} > {MAX_PY_FILES})")
    outside = [f for f in files if not f.resolve().is_relative_to(root)]
    if outside:
        raise RepoRejected(
            f"{len(outside)} .py file(s) are links pointing outside the repo"
        )
    return pkg


def check_git(url: str, ref: str) -> tuple[str, str]:
    m = GIT_URL_RE.fullmatch(url)
    if not m or {m.group(1), m.group(2)} & {".", ".."}:
        raise RepoRejected("only https://github.com/<owner>/<repo> URLs are accepted")
    if not REF_RE.fullmatch(ref) or ".." in ref:
        raise RepoRejected(f"ref must be a tag or branch name: {ref!r}")
    return m.group(1), m.group(2)


def clone(url: str, ref: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        subprocess.run(
            [
                "git",
                "-c",
                "core.symlinks=false",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "--branch",
                ref,
                "--",
                url,
                str(tmp),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=CLONE_TIMEOUT,
            env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin"},
        )
    except subprocess.CalledProcessError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        lines = [x for x in e.stderr.splitlines() if x.startswith(("fatal:", "error:"))]
        # only git's own error line: the full stderr has the server's absolute clone path
        raise BusinessError(
            f"git clone failed: {(lines or ['unknown error'])[-1][:200]}"
        ) from e
    except subprocess.TimeoutExpired as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise BusinessError(f"git clone timed out after {CLONE_TIMEOUT}s") from e
    size_mb = sum(f.stat().st_size for f in tmp.rglob("*") if f.is_file()) / 2**20
    if size_mb > MAX_REPO_MB:
        shutil.rmtree(tmp)
        raise BusinessError(
            f"repo is {size_mb:.0f} MB, over the {MAX_REPO_MB} MB limit"
        )
    tmp.rename(dest)


def repo_id_of(spec: RepoSpec) -> str:
    key = json.dumps(
        {"source": spec.source.model_dump(), "package": spec.package}, sort_keys=True
    )
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def default_label(spec: RepoSpec) -> str:
    if spec.label:
        return spec.label
    ref = spec.source.ref if isinstance(spec.source, GitSource) else "local"
    return f"{spec.package} {ref}"


def doc_files(root: Path) -> list[Path]:
    docs = sorted((root / "docs").rglob("*.md")) if (root / "docs").is_dir() else []
    extra = [root / n for n in ("README.md", "CHANGELOG.md") if (root / n).is_file()]
    return [p for p in docs + extra if p.resolve().is_relative_to(root)]


def build_chunks_for(root: Path) -> list[Chunk]:
    sections, total = [], 0
    for path in doc_files(root):
        for section in parse_markdown(path):
            section.metadata["source"] = str(path.relative_to(root))
            total += len(section.text)
            sections.append(section)
        if total > MAX_DOC_CHARS:
            raise BusinessError(f"docs are over {MAX_DOC_CHARS} characters")
    return chunk_sections(sections, "recursive", CHUNK_SIZE, CHUNK_OVERLAP)


# ---------- persistence ----------


class RepoStore:
    """One row per repository: spec, status, stage progress, stats, error."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS repos (id TEXT PRIMARY KEY, spec TEXT, label TEXT, status TEXT,"
                " progress TEXT, stats TEXT, error TEXT, created REAL, updated REAL)"
            )

    def upsert(self, repo_id: str, spec: dict, label: str) -> None:
        now = time.time()
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO repos VALUES (?, ?, ?, 'queued', '{}', '{}', NULL, ?, ?)"
                " ON CONFLICT(id) DO UPDATE SET status='queued', error=NULL, progress='{}', updated=?",
                (repo_id, json.dumps(spec), label, now, now, now),
            )

    def update(self, repo_id: str, **fields) -> None:
        sets = ", ".join(f"{k}=?" for k in fields) + ", updated=?"
        values = [json.dumps(v) if isinstance(v, dict) else v for v in fields.values()]
        with self.lock, self.conn:
            self.conn.execute(
                f"UPDATE repos SET {sets} WHERE id=?", [*values, time.time(), repo_id]
            )

    def get(self, repo_id: str) -> dict | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT id, spec, label, status, progress, stats, error, created, updated FROM repos WHERE id=?",
                (repo_id,),
            ).fetchone()
        return self._row(row) if row else None

    def all(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, spec, label, status, progress, stats, error, created, updated FROM repos ORDER BY created"
            ).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(row) -> dict:
        keys = (
            "id",
            "spec",
            "label",
            "status",
            "progress",
            "stats",
            "error",
            "created",
            "updated",
        )
        out = dict(zip(keys, row, strict=True))
        for k in ("spec", "progress", "stats"):
            out[k] = json.loads(out[k]) if out[k] else {}
        return out


# ---------- application service ----------


class RepoService:
    """agent_factory(index) -> a compiled product graph for that repository (decided by the composition root)."""

    def __init__(self, store: RepoStore, agent_factory: Callable, workers: int = 2):
        self.store = store
        self.agent_factory = agent_factory
        self.executor = ThreadPoolExecutor(workers, thread_name_prefix="indexer")
        self.indexes: dict[str, RepoIndex] = {}
        self.locks: dict[str, threading.Lock] = {}
        if self.store.get(BUILTIN_ID) is None:
            self.store.upsert(BUILTIN_ID, {"builtin": True}, "httpx 0.29.0")
            self.store.update(BUILTIN_ID, status="ready")
        for repo in self.store.all():
            if repo["status"] not in ("ready", "failed"):
                self.executor.submit(self._index, repo["id"])

    def submit(self, spec: RepoSpec) -> dict:
        if isinstance(spec.source, LocalSource):
            resolve_local(spec.source.path, spec.package)
        else:
            check_git(spec.source.url, spec.source.ref)
        repo_id = repo_id_of(spec)
        existing = self.store.get(repo_id)
        if existing and existing["status"] != "failed":
            return existing
        self.store.upsert(repo_id, spec.model_dump(), default_label(spec))
        self.executor.submit(self._index, repo_id)
        return self.store.get(repo_id)

    def get(self, repo_id: str) -> dict:
        repo = self.store.get(repo_id)
        if repo is None:
            raise RepoNotFound(
                f"unknown repo id {repo_id!r}; list the repos to see the ids"
            )
        return repo

    def list(self) -> list[dict]:
        return self.store.all()

    def index(self, repo_id: str) -> RepoIndex:
        """The in-memory index of a ready repository, rebuilt on first use after a restart."""
        repo = self.get(repo_id)
        if repo["status"] != "ready":
            raise RepoNotReady(repo_id, repo["status"])
        lock = self.locks.setdefault(repo_id, threading.Lock())
        with lock:
            if repo_id not in self.indexes:
                self.indexes[repo_id] = self._build(repo, progress=None)
        return self.indexes[repo_id]

    def ask(self, repo_id: str, question: str) -> Answer:
        index = self.index(repo_id)
        return ProductService(lambda: self.agent_factory(index), index.label).ask(
            question
        )

    # ---------- the background job ----------

    def _index(self, repo_id: str) -> None:
        repo = self.store.get(repo_id)
        try:
            index = self._build(repo, progress=self._progress(repo_id))
            self.indexes[repo_id] = index
            self.store.update(repo_id, status="ready", stats=index.stats(), error=None)
        except Exception as e:  # noqa: BLE001 - a failed job is data for the client, not a server crash
            self.store.update(
                repo_id, status="failed", error=f"{type(e).__name__}: {e}"
            )

    def _progress(self, repo_id: str):
        started = time.monotonic()
        timings: dict[str, float] = {}

        def report(stage: Status, **detail):
            timings[stage] = round(time.monotonic() - started, 2)
            self.store.update(
                repo_id, status=stage, progress={**detail, "stage_started_at": timings}
            )

        return report

    def _build(self, repo: dict, progress) -> RepoIndex:
        note = progress or (lambda *a, **k: None)
        if repo["id"] == BUILTIN_ID:
            graph = ct._graph()
            return RepoIndex(BUILTIN_ID, "httpx", repo["label"], HTTPX_DIR, graph)
        spec = RepoSpec.model_validate(repo["spec"])
        if isinstance(spec.source, GitSource):
            owner, name = check_git(spec.source.url, spec.source.ref)
            dest = CLONE_DIR / f"{owner}-{name}-{spec.source.ref.replace('/', '_')}"
            if not dest.exists():
                note("cloning")
                clone(spec.source.url, spec.source.ref, dest)
            root, pkg = dest.resolve(), check_package(dest.resolve(), spec.package)
        else:
            root, pkg = resolve_local(spec.source.path, spec.package)
        note("parsing")
        graph = CallGraph(pkg)
        chunks = build_chunks_for(root)
        matrix = None
        if chunks:
            vectors = []
            for start in range(0, len(chunks), EMBED_BATCH):
                note("embedding", done=start, total=len(chunks))
                vectors += embed_many(
                    [c.text for c in chunks[start : start + EMBED_BATCH]]
                )
            matrix = np.array(vectors)
            matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        return RepoIndex(
            repo["id"], spec.package, repo["label"], root, graph, chunks, matrix
        )
