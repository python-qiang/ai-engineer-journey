"""
framework/prompts.py - Load and render prompt templates from src/prompts/ (Week 2 Section 5).

Layout: src/prompts/<category>/<name>.v<version>.j2
A template renders to plain text; marker lines "[[system]]", "[[user]]", "[[assistant]]"
split it into chat messages. Missing variables raise instead of rendering as empty text.
"""

import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
_ROLE_MARKER = re.compile(r"^\[\[(system|user|assistant)\]\]\s*$", re.MULTILINE)

_env = Environment(
    loader=FileSystemLoader(PROMPTS_DIR),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=False,
    autoescape=False,
)


def template_path(name, version):
    """'classification/intent', 1 -> 'classification/intent.v1.j2' (relative to PROMPTS_DIR)."""
    return f"{name}.v{version}.j2"


def render(name, version, **variables):
    return _env.get_template(template_path(name, version)).render(**variables).strip()


def render_messages(name, version, **variables):
    """Render a template and split it into [{"role", "content"}, ...] on the marker lines."""
    text = render(name, version, **variables)
    parts = _ROLE_MARKER.split(text)
    if parts[0].strip():
        raise ValueError(
            f"{template_path(name, version)}: text before the first [[role]] marker"
        )
    messages = []
    for role, content in zip(parts[1::2], parts[2::2]):
        messages.append({"role": role, "content": content.strip()})
    return messages


def list_templates():
    return sorted(str(p.relative_to(PROMPTS_DIR)) for p in PROMPTS_DIR.rglob("*.j2"))
