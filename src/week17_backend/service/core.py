"""
core.py - 北极星产品后端的领域层 + 应用层(17a 起, 第 18-19 周复用)

分层(小记《从零设计 Agent 后端》的思路, 按本项目的规模压缩成三个文件):
- 领域 + 应用(本文件): 产品自己的概念(Answer / EvidenceRow / 错误类型)和"回答一个问题"的流程;
  不 import FastAPI, 不知道请求从哪来
- 适配(api.py): HTTP 进来、JSON 出去; 把本文件的错误翻译成状态码
- 组装根(main.py): 唯一知道具体用哪个模型、哪套工具的地方; 测试时换成 ScriptedModel

模型通过 agent_factory 注入: 真实服务传"建 product v2_prompt 图"的函数, 测试传"建一个用假模型的图"的函数。
"""

import time
from collections.abc import Callable
from typing import Literal

from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from framework.lc import is_transient_model_error
from week13_langgraph.react_graph import summarize
from week16_evaluation.graders import evidence_rows

Confidence = Literal["confirmed", "inferred", "verify", "unknown"]


class EvidenceRow(BaseModel):
    claim: str
    evidence: str
    confidence: Confidence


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


class ModelUnavailable(Exception):
    """The model could not be reached after the graph's own retries.
    retryable: a later request may succeed (connection error, request-rate limit); False: quota used up."""

    def __init__(self, message: str, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


def parse_evidence(answer: str) -> list[EvidenceRow]:
    rows = []
    for r in evidence_rows(answer):
        cells = r["cells"] + ["", ""]
        rows.append(
            EvidenceRow(claim=cells[0], evidence=cells[1], confidence=r["confidence"])
        )
    return rows


class ProductService:
    """agent_factory() -> a compiled graph that takes {"messages": [...]}. One graph per request:
    graphs are cheap to build, and a fresh one keeps requests from sharing state by accident."""

    def __init__(self, agent_factory: Callable, name: str):
        self.agent_factory = agent_factory
        self.name = name

    def ask(self, question: str) -> Answer:
        graph = self.agent_factory()
        start = time.perf_counter()
        try:
            out = graph.invoke({"messages": [HumanMessage(question)]})
        except (ModelConnectionError, ModelRateLimitError) as e:
            raise ModelUnavailable(str(e), retryable=is_transient_model_error(e)) from e
        record = summarize(out["messages"], time.perf_counter() - start)
        return Answer(
            evidence=parse_evidence(record["answer"]),
            **{k: record[k] for k in Answer.model_fields if k in record},
        )
