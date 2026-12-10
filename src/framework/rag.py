"""
framework/rag.py - Naive RAG: 检索 -> 拼上下文 -> 让 LLM 依据资料回答 -> 附来源

第 8 周 08a 讲解; rag_demo.py(命令行 Demo)和 08b/08c 复用。
"""

from dataclasses import dataclass, field

from framework.chat import stream_chat
from framework.consts import RAG_MODEL as DEFAULT_MODEL
from framework.consts import beijing_openai_base_http_api_url
from framework.vector_store import SearchResult, VectorStore, dedup_results

NOT_FOUND = "资料中没有找到相关信息"

PROMPTS = {
    "basic": (
        "你是公司内部的员工助手。请根据下面的参考资料回答问题, 如果资料中没有答案, 请说不知道。\n\n"
        "参考资料:\n{context}\n\n问题: {question}"
    ),
    "strict": (
        "你是公司内部的员工助手, 只能依据<资料>中的内容回答<问题>。\n"
        "规则:\n"
        "1. 只使用资料中明确写出的信息, 不要用常识补充, 不要猜测。\n"
        f"2. 资料中没有答案时, 只回答「{NOT_FOUND}」。\n"
        "3. 每个关键结论后用 [编号] 标注来源, 编号对应资料前面的序号。\n"
        "4. 如果不同资料的说法不一致, 以生效日期更新(年份更大)的为准, 并说明存在旧规定。\n"
        "5. 回答简洁, 先给结论, 再给必要的条件或例外。\n\n"
        "<资料>\n{context}\n</资料>\n\n<问题>{question}</问题>"
    ),
}


@dataclass
class RagAnswer:
    question: str
    answer: str
    retrieved: list[SearchResult] = field(default_factory=list)
    usage: dict | None = None

    def sources(self) -> list[str]:
        return [format_source(r, i) for i, r in enumerate(self.retrieved, start=1)]


def format_source(result: SearchResult, number: int) -> str:
    m = result.chunk.metadata
    parts = [m.get("source", "?")]
    if m.get("section"):
        parts.append(str(m["section"]))
    if m.get("page"):
        parts.append(f"第 {m['page']} 页")
    if m.get("year"):
        parts.append(f"{m['year']} 年")
    return f"[{number}] " + " | ".join(parts) + f" (相似度 {result.score:.2f})"


def build_context(results: list[SearchResult]) -> str:
    """Numbered context blocks; the number is what the model cites, the header line tells it where text comes from."""
    blocks = []
    for i, r in enumerate(results, start=1):
        header = format_source(r, i).rsplit(" (", 1)[0]
        blocks.append(f"{header}\n{r.chunk.text}")
    return "\n\n".join(blocks)


def rag_query(
    question: str,
    store: VectorStore,
    k: int = 5,
    prompt: str = "strict",
    where: dict | None = None,
    threshold: float | None = None,
    dedup: bool = True,
    model: str = DEFAULT_MODEL,
    url: str = beijing_openai_base_http_api_url,
    print_answer: bool = False,
) -> RagAnswer:
    """Retrieve top-k chunks, put them into the prompt and ask the LLM. Empty retrieval short-circuits to NOT_FOUND."""
    results = store.search(
        question, k=k * 2 if dedup else k, where=where, threshold=threshold
    )
    results = (dedup_results(results) if dedup else results)[:k]
    if not results:
        if print_answer:
            print(NOT_FOUND)
        return RagAnswer(question, NOT_FOUND)
    messages = [
        {
            "role": "user",
            "content": PROMPTS[prompt].format(
                context=build_context(results), question=question
            ),
        }
    ]
    answer, usage, _ = stream_chat(
        messages, model=model, url=url, print_content=print_answer
    )
    return RagAnswer(question, answer, results, usage)


def direct_query(question: str, model: str = DEFAULT_MODEL) -> str:
    """Ask the LLM without any retrieved context (the 'no RAG' baseline)."""
    answer, _, _ = stream_chat(
        [{"role": "user", "content": question}], model=model, print_content=False
    )
    return answer
