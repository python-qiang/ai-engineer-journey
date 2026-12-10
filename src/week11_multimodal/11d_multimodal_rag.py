"""
第11周 - 任务 d: 多模态 RAG —— 关键数字只在图表和架构图里的文档, 怎么检索、怎么回答

基于 11a(图片输入、framework/vision.py)和第 5-8 周的 RAG(embedding + 检索 + 依据资料回答)扩展;
语料是 media.build_report() 生成的 8 页经营报告: 4 页的关键信息只在图里(柱状图、饼图、架构图、折线图), 4 页是纯文字。

=== 本任务完成后你需要掌握的 ===

1. 第 6 周的解析只抽文字: PDF 里的图表是图片, 抽出来只剩"各区域销售额见图 1"这一句, 数字全丢了
2. 三种多模态 RAG 做法:
   - A 只抽文字: 便宜, 图里的信息丢失
   - B 图转文字(caption / 视觉 OCR): 入库时让视觉模型把每页"看"一遍, 把图表数值、箭头关系写成文字, 再做文本 embedding;
     入库贵一次, 之后和普通文本 RAG 一样
   - C 页面图片直接做 embedding(multimodal embedding: qwen3-vl-embedding 的图片和文字在同一个向量空间), 检索到的是图片,
     回答时把页面图片交给视觉模型。思路和 ColPali(把文档页当图片检索)一致
3. 检索对了不等于能答对: A 可能检索到正确的页(标题写着"区域销售"), 但页里没有数字, 模型答不出来 —— 检索和生成要分开评估(第 8 周)
4. 成本结构不同: B 在入库时花视觉 token, C 在每次查询时把图片送进生成模型

=== 本任务不需要关心的 ===

- ColPali / ColQwen 这类"每个图块一个向量"的 late interaction(后期交互)模型: 只了解, 本任务用一页一个向量
- 表格结构识别、版面分析模型
- 大规模图片库的索引和存储

=== 练习 ===

Part A 检索: 14 道题(8 道答案只在图里, 6 道在文字里), A / B / C 三种索引各检索, 比 hit@1 / hit@3(对的页排第几)
Part B 回答: 每种做法取前 2 页交给 qwen4-max(A、B 给文字, C 给页面图片), 按关键事实判对错
Part C 成本: B 入库时每页的视觉 token、C 每次查询送进生成模型的图片 token, 和 A 比

运行: python media.py 之后 python -c "import media; media.build_report()"(只需一次), 再 python 11d_multimodal_rag.py
结果追加到 devenv_temp/test_results/week11/11d_multimodal_rag.md; 模型输出存在 11d_outputs.json

=== 实际完成情况(2026-12-10) ===

- 检索: 只抽文字时 8 道图表题 hit@1 5/8(页标题还在, 能猜到是哪页); 图转文字和页面图片 embedding 都是 8/8; 文字题三种都 5-6/6
- 回答: 只抽文字 0/8 道图表题答对(检索到了正确的页, 但页里只有"见图 1"), 模型都老实说"资料中没有找到"; 图转文字 7/8、页面图片 7/8
- 唯一共同的错题 v1: 柱状图没有数据标签, 华东 412 被读成 410。图转文字把"约 410"写成了确定的"华东：410"(假精确), 页面图片方案的回答写的是"约 410"
- 成本: 图转文字入库一次 7712 个图片 token(8 页); 页面图片方案每次回答要送 2 张图, 生成的 prompt 约 2000 token, 是文字方案的 8-11 倍
- 详见 docs/notes.md §4

=== 提示 ===

- 图转文字用 qwen3.8-omni-flash(免费额度 100 万、能看图); 生成用 qwen4-max
- 页面图片 100 dpi(827×1170), 每张约 945 个图片 token
"""

import contextlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pymupdf
from media import REPORT_DIR

from framework.chat import stream_chat
from framework.embeddings import embed_images, embed_many
from framework.free_models import ensure_quota
from framework.text_metrics import normalize, numbers_to_digits
from framework.vision import image_message

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week11"
STORE_PATH = RESULTS_DIR / "11d_outputs.json"
CAPTION_MODEL = "qwen3.8-omni-flash"
GEN_MODEL = "qwen4-max"
TOP = 2
CAPTION_PROMPT = (
    "这是一页报告。请把它转成可以用于检索的文字: 先原样转写页面上的全部文字, "
    "再把每张图表里的全部数据逐条写出(柱状图每根柱子、饼图每个扇区、折线图每个点的数值), "
    "架构图写出每条箭头'从 A 到 B'。不要省略, 不要总结。"
)
ANSWER_RULES = (
    "只依据给出的资料回答, 资料里没有就回答'资料中没有找到相关信息'。先给结论, 简洁。"
)


def load_store():
    return (
        json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if STORE_PATH.exists()
        else {}
    )


def save_store(store):
    STORE_PATH.write_text(
        json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def captions(store, pages):
    out = []
    for n, png in enumerate(pages, start=1):
        key = f"caption:{n}"
        if key not in store:
            content, usage, _ = stream_chat(
                [{"role": "user", "content": image_message([png], CAPTION_PROMPT)}],
                model=CAPTION_MODEL,
                print_content=False,
            )
            store[key] = {"model": CAPTION_MODEL, "text": content, "usage": usage}
            save_store(store)
        out.append(store[key]["text"])
    return out


def unit(matrix):
    m = np.array(matrix)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def rankings(page_vectors, query_vectors):
    scores = unit(query_vectors) @ unit(page_vectors).T
    return [list(np.argsort(-row) + 1) for row in scores]


def facts(q, text):
    hyp = normalize(numbers_to_digits(text))
    return all(normalize(numbers_to_digits(a)) in hyp for a in q["answer"])


def answer(store, approach, q, pages_ranked, texts, images):
    key = f"answer:{approach}:{q['id']}"
    if key not in store:
        top = pages_ranked[:TOP]
        if approach == "C image embedding":
            content = image_message(
                [images[p - 1] for p in top],
                f"{ANSWER_RULES}\n资料是上面 {TOP} 页报告的截图。\n问题: {q['question']}",
            )
        else:
            context = "\n\n".join(f"[第 {p} 页]\n{texts[p - 1]}" for p in top)
            content = (
                f"{ANSWER_RULES}\n\n<资料>\n{context}\n</资料>\n\n问题: {q['question']}"
            )
        text, usage, _ = stream_chat(
            [{"role": "user", "content": content}], model=GEN_MODEL, print_content=False
        )
        store[key] = {
            "model": GEN_MODEL,
            "pages": [int(p) for p in top],
            "text": text,
            "usage": usage,
        }
        save_store(store)
    return store[key]


def main(store):
    questions = json.loads((REPORT_DIR / "questions.json").read_text(encoding="utf-8"))[
        "questions"
    ]
    pdf = pymupdf.open(REPORT_DIR / "report.pdf")
    page_text = [p.get_text() for p in pdf]
    images = [
        (REPORT_DIR / f"page_{n}.png").read_bytes()
        for n in range(1, len(page_text) + 1)
    ]
    caption_text = captions(store, images)
    query_vectors = embed_many([q["question"] for q in questions])
    indexes = {
        "A text only": (page_text, embed_many(page_text)),
        "B caption -> text": (caption_text, embed_many(caption_text)),
        "C image embedding": (caption_text, embed_images(images)),
    }

    print("\n## Part A: retrieval (rank of the right page, 8 pages)\n")
    print("| approach | chart / diagram hit@1 | hit@3 | text hit@1 | hit@3 |")
    print("|---|---|---|---|---|")
    ranked = {}
    for name, (_, vectors) in indexes.items():
        ranked[name] = rankings(vectors, query_vectors)
        cells = []
        for visual in (True, False):
            sub = [
                (q, r)
                for q, r in zip(questions, ranked[name])
                if (q["kind"] != "text") == visual
            ]
            hit1 = sum(r[0] == q["page"] for q, r in sub)
            hit3 = sum(q["page"] in r[:3] for q, r in sub)
            cells += [f"{hit1}/{len(sub)}", f"{hit3}/{len(sub)}"]
        print(f"| {name} | " + " | ".join(cells) + " |")

    print(
        f"\n## Part B: answers ({GEN_MODEL}, top-{TOP} pages; C gets the page images)\n"
    )
    print(
        "| approach | chart / diagram correct | text correct | right page in top-2 but wrong answer |"
    )
    print("|---|---|---|---|")
    records = {}
    for name, (texts, _) in indexes.items():
        rows = []
        for q, r in zip(questions, ranked[name]):
            rec = answer(store, name, q, [int(p) for p in r], texts, images)
            rows.append((q, rec, facts(q, rec["text"])))
        records[name] = rows
        visual = [ok for q, _, ok in rows if q["kind"] != "text"]
        text = [ok for q, _, ok in rows if q["kind"] == "text"]
        wrong_with_page = [
            q["id"] for q, rec, ok in rows if not ok and q["page"] in rec["pages"]
        ]
        print(
            f"| {name} | {sum(visual)}/{len(visual)} | {sum(text)}/{len(text)} | {', '.join(wrong_with_page) or '-'} |"
        )
    print("\n### per question\n")
    print("| id | kind | page | " + " | ".join(indexes) + " |")
    print("|---|---|---|" + "---|" * len(indexes))
    for i, q in enumerate(questions):
        cells = []
        for name in indexes:
            _, rec, ok = records[name][i]
            cells.append(f"{'✓' if ok else '✗'} p{rec['pages']}")
        print(f"| {q['id']} | {q['kind']} | {q['page']} | " + " | ".join(cells) + " |")
    print("\n### wrong answers\n")
    for name in indexes:
        for q, rec, ok in records[name]:
            if not ok:
                print(f"- {name} / {q['id']} ({q['question']}): {rec['text'][:150]!r}")

    print("\n## Part C: cost\n")
    caption_tokens = [store[f"caption:{n}"]["usage"] for n in range(1, len(images) + 1)]
    image_in = [
        ((u or {}).get("prompt_tokens_details") or {}).get("image_tokens", 0)
        for u in caption_tokens
    ]
    caption_out = [(u or {}).get("completion_tokens", 0) for u in caption_tokens]
    print(
        f"- B indexing ({CAPTION_MODEL}): {sum(image_in)} image tokens in, {sum(caption_out)} tokens out for {len(images)} pages (once)"
    )
    for name in indexes:
        prompts = [
            (rec["usage"] or {}).get("prompt_tokens", 0) for _, rec, _ in records[name]
        ]
        print(
            f"- {name}: generation prompt tokens per question, mean {np.mean(prompts):.0f}"
        )
    print("\n### page 3 as each index sees it\n")
    print(f"- A text only: {page_text[2]!r}")
    print(f"- B caption: {caption_text[2][:400]!r}")


if __name__ == "__main__":
    store = load_store()
    ensure_quota(
        {
            CAPTION_MODEL: 8 * 3000,
            GEN_MODEL: 14 * 3 * 2500,
            "qwen3-vl-embedding": 30_000,
        },
        margin=1.3,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "11d_multimodal_rag.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n# RUN: {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(
            f"- embedding qwen3-vl-embedding (text and images); caption {CAPTION_MODEL}; generation {GEN_MODEL}; one run"
        )
        main(store)
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. 只抽文字的做法, 为什么有时能检索到正确的页, 却还是答不出来?
2. "图转文字再入库"和"页面图片直接 embedding", 成本分别花在什么时候? 各适合什么规模和更新频率的文档库?
3. 图转文字时, 视觉模型读错了一个数字, 后面会发生什么? 怎么发现?
4. 页面图片直接 embedding 检索, 为什么还要把图片交给视觉模型回答, 不能只靠 embedding?
5. 你们公司的文档里有大量架构图和流程图, 你会选哪种方案? 为什么?
"""
