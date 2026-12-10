"""
阶段 A: 重排 AI Agent 知识库的目录结构(只动目录, 不改正文)

规则: 不删除任何文档; 重复的"副本"移到"99 归档"; 只删除空的文件夹节点; 每一步写操作日志。
用法: python tools/yuque/reorganize.py --dry-run   (只打印计划)
      python tools/yuque/reorganize.py             (执行)
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from yuque import Yuque  # noqa: E402

BOOK_ID = 68612956
LOG = (
    Path(__file__).resolve().parents[2]
    / "devenv_temp"
    / "yuque_backup"
    / "ops_log_phase_a.json"
)

# Existing folder (TITLE) uuids from the 2026-12-08 backup
AGENT, INTERVIEW, LLM_ARCH, LANGCHAIN, GEN_AI, EMPTY_GENAI_ROOT = (
    "GXs5ShQXo6IZcbT8",
    "DS9LqVn342lkI_nI",
    "2V5Wf_bQT_BbSoM9",
    "iDGH3_FQgA5ap6C4",
    "XoETB7bjFrXkbdyg",
    "AE-glrUvS0UJjG-i",
)
LLMS, EXPLORING, PROMPT, RAG, FINETUNE, CHOOSING, VECTOR_DB, ESHOP = (
    "T7auhsgI_rgqgXpK",
    "cep-oSZFCG3TSqXS",
    "knIsGZhjUHRkXJa9",
    "CUBtM7GZsmIwNdgF",
    "tlTgMvEfxkEhfTit",
    "p8lewc2x10_mke9f",
    "vrYI5d8aDMB-qhPW",
    "I76fT4HMdH5o4IZj",
)
# Docs to relocate
QA_DOC = "pQCNBJGvVmuJOmr4"
MODERNIZING_DOC = "O9MaJ6CzXG_mh9RO"
AUGMENTATION_FLOW_DOC = "MFEv-Tlx00cHxKsv"
DUPLICATES = [
    "DtfvlThiz5wSe5Td",
    "kHZTscs7ryWI_jzj",
    "IVKb5qSkN3Ft07Rt",
    "Chj9lu00x0qnTFj5",
    "FKY7EPbLPC6yUzic",
]
RAG_THEORY_DOCS = [
    "Jg0b4yLZbvf2TQm6",
    "QbM7mSiY-MT0v37k",
    "KQfhG8vWv7fIYmI1",
    "_Xs78gwsuxb3VpU2",
    "gq64WBBUfEQ4tFHp",
    "ZS_SneDQB0bL1e_2",
    "bw_v5pPBPNRL2Y-U",
]
EMBEDDING_DOCS = ["Q_YIuZhZQtH7qx5k", "vOLPAomX91XyZ2r_", "EjbSyBDoqNX_-GGo"]

NAV_PLACEHOLDER = "# AI Agent 知识库导航\n\n(目录整理中, 稍后自动生成完整导航)\n"


def main(dry_run: bool):
    yq = Yuque(BOOK_ID, referer="https://www.yuque.com/u26340578/lvgyg9")
    log: list[dict] = []

    def op(name, fn, *args):
        print(f"{'[dry] ' if dry_run else ''}{name} {args}")
        log.append({"op": name, "args": args, "at": time.strftime("%H:%M:%S")})
        return None if dry_run else fn(*args)

    def new_title(title):
        uuid = op("insert_title", yq.insert_title, title)
        return uuid or f"<new:{title}>"

    nav = None if dry_run else yq.create_doc("00 知识库导航", NAV_PLACEHOLDER)
    print(f"{'[dry] ' if dry_run else ''}create_doc 00 知识库导航")
    nav_uuid = (
        next((n["uuid"] for n in yq.catalog() if n.get("doc_id") == nav["id"]), None)
        if nav
        else "<nav>"
    )

    root01 = new_title("01 生成式 AI 与 LLM 基础")
    root07 = new_title("07 框架与 Agent")
    root08 = new_title("08 多模态(待补充)")
    root09 = new_title("09 可观测性、评估与 Harness(待补充)")
    root10 = new_title("10 全栈交付与部署(待补充)")
    root13 = new_title("13 AI Engineer 实战笔记")
    root99 = new_title("99 归档")
    rag_theory = new_title("RAG 原理")
    embedding = new_title("Embedding 与语义搜索")

    renames = [
        (GEN_AI, "生成式 AI 概念"),
        (LLMS, "大语言模型 LLM"),
        (EXPLORING, "02 模型选型与本地运行"),
        (PROMPT, "03 Prompt 工程"),
        (RAG, "04 RAG 检索增强生成"),
        (VECTOR_DB, "向量数据库"),
        (FINETUNE, "05 微调 Fine-Tuning"),
        (CHOOSING, "06 方案选型: Prompt / RAG / 微调"),
        (LANGCHAIN, "LangChain 与 LangGraph"),
        (AGENT, "Agent 与 MCP(待补充)"),
        (ESHOP, "11 案例: EShop 智能客服"),
        (INTERVIEW, "12 面试准备"),
        (LLM_ARCH, "LLM 架构问答"),
    ]
    for uuid, title in renames:
        op("rename_node", yq.rename_node, uuid, title)

    order = [
        root01,
        EXPLORING,
        PROMPT,
        RAG,
        FINETUNE,
        CHOOSING,
        root07,
        root08,
        root09,
        root10,
        ESHOP,
        INTERVIEW,
        root13,
        root99,
    ]
    previous = nav_uuid
    for uuid in order:
        op("move_after", yq.move_after, uuid, previous)
        previous = uuid

    for child in [GEN_AI, LLMS]:
        op("append_child", yq.append_child, child, root01)
    for child in [LANGCHAIN, AGENT]:
        op("append_child", yq.append_child, child, root07)
    op("append_child", yq.append_child, AUGMENTATION_FLOW_DOC, CHOOSING)
    op("append_child", yq.append_child, MODERNIZING_DOC, ESHOP)
    op("append_child", yq.append_child, QA_DOC, INTERVIEW)
    for doc in DUPLICATES:
        op("append_child", yq.append_child, doc, root99)

    for child in [rag_theory, embedding, VECTOR_DB]:
        op("append_child", yq.append_child, child, RAG)
    for doc in RAG_THEORY_DOCS:
        op("append_child", yq.append_child, doc, rag_theory)
    for doc in EMBEDDING_DOCS:
        op("append_child", yq.append_child, doc, embedding)

    if not dry_run:
        LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
        empty_root = next(
            (n for n in yq.catalog() if n["uuid"] == EMPTY_GENAI_ROOT), None
        )
        if empty_root and not empty_root.get("child_uuid"):
            yq._toc("remove", node_uuid=EMPTY_GENAI_ROOT)
            print("removed empty folder 'Generative AI'")
        else:
            print(
                "'Generative AI' folder not empty, left in place:",
                empty_root and empty_root.get("child_uuid"),
            )


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
