"""Markdown docs -> Section list (a section = the text under one heading path, with where it came from)."""

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Section:
    text: str
    metadata: dict = field(default_factory=dict)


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
