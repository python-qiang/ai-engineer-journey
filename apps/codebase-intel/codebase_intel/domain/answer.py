"""The product's answer: Markdown text ending in an evidence table, plus the table parsed into rows."""

import re
from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["confirmed", "inferred", "verify", "unknown"]


class EvidenceRow(BaseModel):
    claim: str
    evidence: str
    confidence: Confidence
    location: str | None = Field(
        None, description="证据里引用的第一个位置(文件:行号 或文档路径), 没有则为空"
    )
    location_status: Literal["definition", "line", "doc", "missing"] | None = Field(
        None,
        description="服务端核对的结果: definition 是某个函数 / 方法的定义行; line 存在但不是定义行(常见于把调用处当成定义);"
        " doc 文档存在; missing 文件或行不存在。为空表示没有核对(没有位置, 或不是任务接口)",
    )


class Answer(BaseModel):
    answer: str = Field(description="完整回答(Markdown), 末尾带证据表")
    evidence: list[EvidenceRow] = Field(
        description="从证据表解析出来的行, 前端直接渲染"
    )
    stop_reason: Literal["final", "finalize", "limit"] = Field(
        description="final: 模型自己答完; finalize: 到步数上限后被要求作答; limit: 没有回答"
    )
    model_calls: int
    tool_calls: list[str]
    prompt_tokens: int
    completion_tokens: int
    seconds: float


def confidence(cell: str) -> str:
    """确认 / 推测 / 需要验证; '无法确认' and '未确认' are not confirmations."""
    if any(w in cell for w in ("需要验证", "无法", "未确认", "不确定", "待验证")):
        return "verify"
    if "推测" in cell or "inferred" in cell.lower():
        return "inferred"
    if "确认" in cell or "confirmed" in cell.lower():
        return "confirmed"
    return "unknown"


def evidence_rows(answer: str) -> list[dict]:
    """Rows of every markdown table whose header has a 可信程度 column."""
    rows, header = [], None
    for line in answer.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        if header is None:
            header = cells
            continue
        if not any("可信" in h for h in header):
            continue
        col = next(n for n, h in enumerate(header) if "可信" in h)
        rows.append(
            {
                "text": s,
                "cells": cells,
                "confidence": confidence(cells[col]) if col < len(cells) else "unknown",
            }
        )
    return rows


def parse_evidence(answer: str) -> list[EvidenceRow]:
    rows = []
    for r in evidence_rows(answer):
        cells = r["cells"] + ["", ""]
        rows.append(
            EvidenceRow(claim=cells[0], evidence=cells[1], confidence=r["confidence"])
        )
    return rows
