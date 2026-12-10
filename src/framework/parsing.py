"""
framework/parsing.py - 把 PDF / Word / Excel / Markdown / HTML 解析成统一的 Section 列表

Section = 一段带出处信息的文本(一个章节的正文, 或一张表)。分块(chunking)在 framework/chunking.py 里做。
第 6 周 06a 讲解这里的每一步; 第 7、8 周直接复用。
"""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import docx
import openpyxl
import pymupdf
from bs4 import BeautifulSoup

OCR_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "ocr"
_PDF_HEADING = re.compile(r"^第[一二三四五六七八九十百]+章\s*\S+")
_EDGE_RATIO = 0.08  # top / bottom 8% of the page height counts as header / footer area
_SCANNED_MIN_CHARS = 20


@dataclass
class Section:
    text: str
    metadata: dict = field(default_factory=dict)


def table_to_markdown(rows: list[list]) -> str:
    rows = [
        ["" if cell is None else str(cell).replace("\n", " ") for cell in row]
        for row in rows
    ]
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def join_wrapped_lines(text: str) -> str:
    """Undo PDF line wrapping: a newline that does not follow sentence-ending punctuation is a wrap, not a paragraph break."""
    text = re.sub(r"(?<=[^。！？；：!?:\n])[ \t]*\n[ \t]*(?=\S)", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _normalize_edge_text(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip())


def _find_repeated_edge_lines(doc: pymupdf.Document) -> set[str]:
    """Header / footer = text in the top or bottom band that repeats on at least half of the pages (digits ignored)."""
    if doc.page_count < 2:
        return set()
    counts: Counter[str] = Counter()
    for page in doc:
        height = page.rect.height
        seen = set()
        for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
            if y1 < height * _EDGE_RATIO or y0 > height * (1 - _EDGE_RATIO):
                seen.add(_normalize_edge_text(text))
        counts.update(seen)
    return {text for text, n in counts.items() if n >= doc.page_count / 2}


def normalize_ocr_text(text: str) -> str:
    """OCR output often inserts spaces between CJK chars and digits ('8 8 9 9', '须知( 扫描件)'); remove them."""
    text = (
        text.replace("\u3000", " ")
        .replace("．", ".")
        .replace("，", ", ")
        .replace("（", "(")
        .replace("）", ")")
    )
    text = re.sub(r"(?<=[\u4e00-\u9fff0-9(])\s+(?=[\u4e00-\u9fff0-9)])", "", text)
    text = re.sub(r"\s+(?=[,.;:!?])", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def _ocr_page(page: pymupdf.Page, path: Path) -> str:
    """OCR one scanned page with a vision model; raw results are cached on disk by file content + page number."""
    from framework.vision import image_to_text

    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    cache_file = OCR_CACHE_DIR / f"{digest}_p{page.number + 1}.txt"
    if not cache_file.exists():
        text, _ = image_to_text(page.get_pixmap(dpi=100).tobytes("png"))
        OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(text, encoding="utf-8")
    return normalize_ocr_text(cache_file.read_text(encoding="utf-8"))


def parse_pdf(path: Path, clean: bool = True, ocr: bool = False) -> list[Section]:
    """Parse a text PDF into heading-level sections and whole tables.

    clean=True drops repeated headers / footers and joins wrapped lines; clean=False keeps the raw page text
    (used in 06a/06c to measure how much noise cleaning removes).
    Pages without extractable text are scanned pages: with ocr=True they are transcribed by a vision model
    (kind="ocr"), otherwise they are reported as needs_ocr sections and produce no chunks.
    """
    doc = pymupdf.open(path)
    edge_lines = _find_repeated_edge_lines(doc) if clean else set()
    sections: list[Section] = []
    title, buffer, buffer_page = "", [], None

    def flush():
        nonlocal buffer, buffer_page
        if buffer:
            text = join_wrapped_lines("\n".join(buffer))
            sections.append(
                Section(
                    text,
                    {
                        "source": path.name,
                        "format": "pdf",
                        "page": buffer_page,
                        "section": title,
                        "kind": "text",
                    },
                )
            )
        buffer, buffer_page = [], None

    for page_number, page in enumerate(doc, start=1):
        raw = page.get_text().strip()
        if len(raw) < _SCANNED_MIN_CHARS and page.get_images():
            flush()
            if ocr:
                text = _ocr_page(page, path)
                sections.append(
                    Section(
                        text,
                        {
                            "source": path.name,
                            "format": "pdf",
                            "page": page_number,
                            "section": text.split("\n", 1)[0][:40],
                            "kind": "ocr",
                        },
                    )
                )
            else:
                sections.append(
                    Section(
                        "",
                        {
                            "source": path.name,
                            "format": "pdf",
                            "page": page_number,
                            "section": "",
                            "kind": "scanned",
                            "needs_ocr": True,
                        },
                    )
                )
            continue
        if not clean:
            sections.append(
                Section(
                    raw,
                    {
                        "source": path.name,
                        "format": "pdf",
                        "page": page_number,
                        "section": "",
                        "kind": "raw_page",
                    },
                )
            )
            continue

        tables = page.find_tables().tables
        table_rects = [pymupdf.Rect(t.bbox) for t in tables]
        emitted_tables = set()
        for x0, y0, x1, y1, text, *_ in sorted(
            page.get_text("blocks"), key=lambda b: (b[1], b[0])
        ):
            block_rect = pymupdf.Rect(x0, y0, x1, y1)
            if _normalize_edge_text(text) in edge_lines:
                continue
            inside = [i for i, r in enumerate(table_rects) if r.intersects(block_rect)]
            if inside:
                for i in inside:
                    if i not in emitted_tables:
                        flush()
                        emitted_tables.add(i)
                        sections.append(
                            Section(
                                table_to_markdown(tables[i].extract()),
                                {
                                    "source": path.name,
                                    "format": "pdf",
                                    "page": page_number,
                                    "section": title,
                                    "kind": "table",
                                },
                            )
                        )
                continue
            text = text.strip()
            if not text:
                continue
            if _PDF_HEADING.match(text):
                flush()
                title = text
                continue
            if buffer_page is None:
                buffer_page = page_number
            buffer.append(text)
    flush()
    return sections


def _split_by_headings(
    lines: list[tuple[int, str]], source: str, fmt: str
) -> list[Section]:
    """lines: (heading_level or 0 for body text, text). Builds sections whose title is the heading path."""
    sections, path, buffer = [], [], []

    def flush():
        if buffer:
            sections.append(
                Section(
                    "\n".join(buffer),
                    {
                        "source": source,
                        "format": fmt,
                        "section": " > ".join(path),
                        "kind": "text",
                    },
                )
            )
            buffer.clear()

    for level, text in lines:
        if level:
            flush()
            path[:] = path[: level - 1] + [text]
        elif text.strip():
            buffer.append(text.strip())
    flush()
    return sections


def parse_markdown(path: Path) -> list[Section]:
    """Headings start sections; '#' lines inside fenced code blocks (``` ... ```) are code comments, not headings."""
    lines, in_fence = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else re.match(r"^(#{1,6})\s+(.*)", line)
        lines.append(
            (len(match.group(1)), match.group(2).strip()) if match else (0, line)
        )
    return _split_by_headings(lines, path.name, "markdown")


def parse_html(path: Path) -> list[Section]:
    """Keep only the main content: drop scripts, styles, navigation, ads, headers and footers."""
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup(["script", "style", "nav", "aside", "footer", "header", "form"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines = []
    for element in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        if element.name == "table":
            rows = [
                [cell.get_text(strip=True) for cell in tr.find_all(["th", "td"])]
                for tr in element.find_all("tr")
            ]
            lines.append((0, table_to_markdown(rows)))
        elif element.name.startswith("h"):
            lines.append((int(element.name[1]), element.get_text(strip=True)))
        elif not element.find_parent("table"):
            lines.append((0, element.get_text(" ", strip=True)))
    return _split_by_headings(lines, path.name, "html")


def parse_docx(path: Path) -> list[Section]:
    """Walk the body in document order so tables stay next to the text that introduces them."""
    d = docx.Document(path)
    sections: list[Section] = []
    lines = []
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = docx.text.paragraph.Paragraph(child, d)
            style = paragraph.style.name if paragraph.style is not None else ""
            match = re.match(r"Heading (\d)", style)
            lines.append(
                (int(match.group(1)), paragraph.text.strip())
                if match
                else (0, paragraph.text)
            )
        elif tag == "tbl":
            table = docx.table.Table(child, d)
            lines.append(
                (
                    0,
                    table_to_markdown(
                        [[cell.text for cell in row.cells] for row in table.rows]
                    ),
                )
            )
    sections.extend(_split_by_headings(lines, path.name, "docx"))
    return sections


def parse_xlsx(path: Path) -> list[Section]:
    """One section per sheet; every row becomes a self-describing line 'column=value; ...'.

    Flattening a sheet into one paragraph loses which number belongs to which column; keeping the
    header name next to each value means a row still makes sense after chunking.
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sections = []
    for sheet in wb.worksheets:
        rows = [
            row
            for row in sheet.iter_rows(values_only=True)
            if any(cell is not None for cell in row)
        ]
        if not rows:
            continue
        header = [str(h) for h in rows[0]]
        lines = [
            "; ".join(f"{h}={'' if v is None else v}" for h, v in zip(header, row))
            for row in rows[1:]
        ]
        sections.append(
            Section(
                "\n".join(lines),
                {
                    "source": path.name,
                    "format": "xlsx",
                    "section": sheet.title,
                    "kind": "table",
                },
            )
        )
    return sections


PARSERS = {
    ".pdf": parse_pdf,
    ".md": parse_markdown,
    ".html": parse_html,
    ".htm": parse_html,
    ".docx": parse_docx,
    ".xlsx": parse_xlsx,
}


def parse_file(path: Path, ocr: bool = False) -> list[Section]:
    parser = PARSERS.get(path.suffix.lower())
    if parser is None:
        raise ValueError(f"unsupported file type: {path.name}")
    return parser(path, ocr=ocr) if parser is parse_pdf else parser(path)


def parse_directory(directory: Path, ocr: bool = False) -> list[Section]:
    sections = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in PARSERS:
            sections.extend(parse_file(path, ocr=ocr))
    return sections
