"""
framework/rag_eval.py - RAG 评测工具: 答案关键事实检查、RAG Triad(LLM 当裁判)、失败归因

检索和生成分开评: 检索看 evidence 有没有被召回(framework/retrieval.py), 生成看答案对不对、有没有依据。
"""

import json
import re

from framework.chat import stream_chat
from framework.consts import RAG_MODEL as DEFAULT_MODEL
from framework.rag import NOT_FOUND, RagAnswer, build_context
from framework.retrieval import _compact, evidence_rank

REFUSAL_MARKERS = [
    NOT_FOUND,
    "没有找到",
    "未找到",
    "没有提到",
    "未提及",
    "无法回答",
    "不知道",
    "没有相关",
]

TRIAD_PROMPT = """你是 RAG 系统的评测员。根据<问题>、<资料>和<回答>, 判断三件事, 只输出 JSON, 不要输出其他内容:
{{"context_relevance": 0 或 1, "groundedness": 0 或 1, "answer_relevance": 0 或 1, "unsupported_claims": ["回答中资料不支持的说法, 没有就留空"]}}

- context_relevance: 资料中是否包含回答这个问题所需的信息(1=包含)
- groundedness: 回答里的每个事实性说法是否都能在资料中找到依据(1=都有依据; 回答"资料中没有找到相关信息"且资料确实没有答案, 也算 1)
- answer_relevance: 回答是否直接回应了问题(1=是)

<问题>{question}</问题>
<资料>
{context}
</资料>
<回答>{answer}</回答>"""


def is_refusal(answer: str) -> bool:
    return any(marker in answer for marker in REFUSAL_MARKERS)


def answer_correct(question: dict, answer: str) -> bool:
    """Unanswerable questions must be refused; others must contain every key fact (whitespace ignored)."""
    if not question["answer"]:
        return is_refusal(answer)
    compact = _compact(answer)
    return all(_compact(fact) in compact for fact in question["answer"])


def judge_triad(result: RagAnswer, model: str = DEFAULT_MODEL) -> dict:
    """LLM-as-judge for the RAG Triad. Returns the three 0/1 scores, or None values if the judge output is unusable."""
    prompt = TRIAD_PROMPT.format(
        question=result.question,
        context=build_context(result.retrieved) or "(无)",
        answer=result.answer,
    )
    raw, _, _ = stream_chat(
        [{"role": "user", "content": prompt}], model=model, print_content=False
    )
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    keys = ["context_relevance", "groundedness", "answer_relevance"]
    scores = {k: data.get(k) if data.get(k) in (0, 1) else None for k in keys}
    scores["unsupported_claims"] = data.get("unsupported_claims") or []
    return scores


def attribute_failure(
    question: dict, result: RagAnswer, indexed_texts: list[str]
) -> str:
    """Which stage failed first: parsing/chunking -> retrieval -> generation.

    - parse_or_chunk: the evidence is not inside any single chunk in the whole index (lost during parsing or cut by chunking)
    - retrieval: it is in the index but not among the retrieved chunks
    - generation: it was retrieved (or the question is unanswerable) but the answer is still wrong
    """
    if answer_correct(question, result.answer):
        return "ok"
    if not question["evidence"]:
        return "generation"
    if evidence_rank(question, indexed_texts) is None:
        return "parse_or_chunk"
    if evidence_rank(question, [r.chunk.text for r in result.retrieved]) is None:
        return "retrieval"
    return "generation"
