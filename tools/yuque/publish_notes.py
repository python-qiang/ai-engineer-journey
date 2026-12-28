"""
写入"13 AI Engineer 实战笔记"、在理论文档末尾追加"实战补充"、生成"00 知识库导航"。

可以重复运行: 默认只创建语雀上还没有的文档, 已有的不动(避免覆盖语雀上的手动修改);
要更新某一篇已有文档, 用 update-note / update-theory 加标题里的一段文字。已经有"实战补充"的文档不再追加。
用法: python tools/yuque/publish_notes.py notes | theory | supplements | nav
      python tools/yuque/publish_notes.py update-note "第 10 周"
      python tools/yuque/publish_notes.py update-theory "多模态 RAG"
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from show_tree import tree
from supplements import SUPPLEMENTS
from yuque import Yuque

BOOK_ID = 68612956
BOOK_URL = "https://www.yuque.com/u26340578/lvgyg9"
REPO = Path(__file__).resolve().parents[2]
CONTENT = Path(__file__).parent / "content"
NOTES_ROOT = "13 AI Engineer 实战笔记"
SUPPLEMENT_MARK = "## 实战补充"


def strip_toc(markdown: str) -> str:
    markdown = re.sub(r"(?ms)^## 目录\n.*?(?=^## |\Z)", "", markdown)
    return re.sub(r"!\[[^\]]*\]\((?!https?://)[^)]+\)", "(原图见代码仓库)", markdown)


def week_notes() -> list[tuple[str, str]]:
    week1 = strip_toc(
        (REPO / "src/week01_api_basics/docs/notes.md").read_text(encoding="utf-8")
    )
    week2 = strip_toc(
        (REPO / "src/week02_prompt/docs/notes.md").read_text(encoding="utf-8")
    )
    head, tail = week2.split("\n## 11.", 1)
    repo_link = "> 代码和原始笔记: [ai-engineer-journey](https://github.com/python-qiang/ai-engineer-journey)\n\n"
    return [
        (
            "第 1 周 API 原语、Token 与 Ollama",
            repo_link + re.sub(r"^# .*\n", "", week1),
        ),
        ("第 2 周(上) 多轮对话与上下文管理", repo_link + re.sub(r"^# .*\n", "", head)),
        ("第 2 周(下) Prompt 行为控制实验", repo_link + "## 11." + tail),
        (
            "第 5 周 Embedding 与向量检索",
            (CONTENT / "week05_embedding.md")
            .read_text(encoding="utf-8")
            .split("\n", 1)[1],
        ),
        (
            "第 6 周 文档解析与分块",
            (CONTENT / "week06_chunking.md")
            .read_text(encoding="utf-8")
            .split("\n", 1)[1],
        ),
        (
            "第 7 周 向量数据库(Chroma)",
            (CONTENT / "week07_vector_db.md")
            .read_text(encoding="utf-8")
            .split("\n", 1)[1],
        ),
        (
            "第 8 周 组装 Naive RAG 并直面缺陷",
            (CONTENT / "week08_naive_rag.md")
            .read_text(encoding="utf-8")
            .split("\n", 1)[1],
        ),
        (
            "第 11 周 多模态(图片理解 / 语音识别 / 语音问答 / 多模态 RAG)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week11_multimodal/docs/notes.md").read_text(
                    encoding="utf-8"
                ),
            ),
        ),
        (
            "第 10 周 Advanced RAG(Hybrid / Rerank / 改写 / 端到端评估 / 调用图)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week10_advanced_rag/docs/notes.md").read_text(
                    encoding="utf-8"
                ),
            ),
        ),
        (
            "第 12 周 Agent 与 MCP(create_agent / MCP 协议与 Server / 安全 / Skills / 工具路由)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week12_agent_mcp/docs/notes.md").read_text(
                    encoding="utf-8"
                ),
            ),
        ),
        (
            "第 13 周 LangGraph 编排(状态图 / 分支与并行 / Checkpoint 与审批 / 记忆 / Plan-and-Execute / Multi-Agent)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week13_langgraph/docs/notes.md").read_text(
                    encoding="utf-8"
                ),
            ),
        ),
        (
            "第 14 周 可观测性(手写 tracer / OpenTelemetry + Phoenix / 用 trace 定位问题 / 成本延迟与缓存 / 在线评估)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week14_observability/docs/notes.md").read_text(
                    encoding="utf-8"
                ),
            ),
        ),
        (
            "第 15 周 Agent Harness(任务生命周期与恢复 / 预算与死循环 / 隔离执行 / 护栏 / 自纠错 / 容错与降级)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week15_harness/docs/notes.md").read_text(encoding="utf-8"),
            ),
        ),
        (
            "第 16 周 自动化评估(评估集与评分器 / 统计 / LLM 裁判校准 / Ragas / Agent 与安全评估 / 审核 Agent / 评估驱动迭代)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week16_evaluation/docs/notes.md").read_text(
                    encoding="utf-8"
                ),
            ),
        ),
        (
            "第 17 周 FastAPI 产品后端(分层 / 仓库索引 / 长任务与 SSE / WebSocket 与审批 / 鉴权限流 / 恢复与 Docker / MCP 接口)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week17_backend/docs/notes.md").read_text(encoding="utf-8"),
            ),
        ),
        (
            "第 18 周 前端与产品抽取(产品代码抽取 / Next.js + BFF / 事件流 / 停止与版本 / 安全渲染 / 证据报告与审批 / diff 与反馈 / 端到端)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week18_frontend/docs/notes.md").read_text(
                    encoding="utf-8"
                ),
            ),
        ),
        (
            "第 19 周 产品集成与作品集(登录 / CSP / compose 部署 / 性能与成本 / 产品验收与 OTel / PR 影响报告 / GitHub Action / CI / 独立仓库)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week19_integration/docs/notes.md").read_text(
                    encoding="utf-8"
                ),
            ),
        ),
        (
            "第 20 周 工作中的真实项目、求职材料与面试准备(事实账本 / 求职流水线 / 个人 wiki / 20 周总结)",
            repo_link
            + re.sub(
                r"^# .*\n",
                "",
                (REPO / "src/week20_career/docs/notes.md").read_text(encoding="utf-8"),
            ),
        ),
    ]


def node_by_title(yq: Yuque, title: str) -> dict | None:
    return next((n for n in yq.catalog() if n["title"] == title), None)


def publish_notes(yq: Yuque, update: str | None = None) -> None:
    """Create missing practice notes; with update=<text>, rewrite only existing notes whose title contains it."""
    root = node_by_title(yq, NOTES_ROOT)
    for title, body in week_notes():
        existing = node_by_title(yq, title)
        if existing:
            if update and update in title:
                yq.set_markdown(existing["doc_id"], body)
                print("updated", title)
        else:
            doc = yq.create_doc(title, body)
            uuid = next(n["uuid"] for n in yq.catalog() if n.get("doc_id") == doc["id"])
            yq.append_child(uuid, root["uuid"])
            print("created", title)


def publish_supplements(
    yq: Yuque, only: set[int] | None = None, update: bool = False
) -> None:
    """Append "实战补充" to theory docs; with update=True, replace an existing section instead of skipping it."""
    sys.path.insert(0, str(REPO / "tools"))
    from gloss import add_glosses

    by_title = {n["title"]: n for n in yq.catalog()}
    for doc_id, (week_title, body) in SUPPLEMENTS.items():
        if only and doc_id not in only:
            continue
        markdown = yq.doc_markdown(doc_id)
        week = by_title.get(week_title)
        link = f"[{week_title}]({BOOK_URL}/{week['url']})" if week else week_title
        head = (
            markdown[: markdown.index(SUPPLEMENT_MARK)]
            if SUPPLEMENT_MARK in markdown
            else markdown
        )
        section = f"{SUPPLEMENT_MARK}\n\n> 来自自己的实验, 小规模语料、单次运行, 只代表这些实验。详细数据: {link}\n\n{add_glosses(body, already=head)[0]}\n"
        if SUPPLEMENT_MARK in markdown:
            if not update:
                print("skip (already has 实战补充)", doc_id)
                continue
            head = markdown[: markdown.index(SUPPLEMENT_MARK)].rstrip()
            head = head[: -len("---")].rstrip() if head.endswith("---") else head
            yq.set_markdown(doc_id, f"{head}\n\n---\n\n{section}")
            print("updated", doc_id)
            continue
        yq.append_markdown(doc_id, f"\n---\n\n{section}")
        print("appended", doc_id)


def publish_nav(yq: Yuque) -> None:
    lines = [
        "这个知识库分两层: **理论**(课程笔记, 01-12) + **实战**(自己的实验, 13)。",
        "",
        "- 理论文档末尾的「实战补充」是从实验里得到的数据和踩坑, 链接到 13 里的详细笔记",
        "- 每张截图下面的「图片要点」是自动转写的文字, 方便搜索; 原图保留",
        "- 核心概念保留英文原词, 第一次出现时写成 英文(中文注解)",
        '- 标注"待补充"的目录对应学习路线后面的周次, 学到时再填',
        "",
    ]
    for depth, node in tree(yq.catalog()):
        if node["title"] == "00 知识库导航":
            continue
        indent = "  " * depth
        if node["type"] == "TITLE":
            lines.append(
                f"{indent}- **{node['title']}**" if depth else f"\n## {node['title']}\n"
            )
        else:
            lines.append(f"{indent}- [{node['title']}]({BOOK_URL}/{node['url']})")
    nav = node_by_title(yq, "00 知识库导航")
    yq.set_markdown(nav["doc_id"], "\n".join(lines))
    print("navigation updated")


def publish_theory(
    yq: Yuque, title: str, source: str, folder: str, update: bool = False
) -> None:
    """Create a theory doc from tools/yuque/content/<source> in the given folder; an existing one is only rewritten with update=True."""
    body = (CONTENT / source).read_text(encoding="utf-8").split("\n", 1)[1]
    existing = node_by_title(yq, title)
    if existing:
        if update:
            yq.set_markdown(existing["doc_id"], body)
            print("updated", title)
        return
    doc = yq.create_doc(title, body)
    uuid = next(n["uuid"] for n in yq.catalog() if n.get("doc_id") == doc["id"])
    yq.append_child(uuid, node_by_title(yq, folder)["uuid"])
    print("created", title, "in", folder)


THEORY_DOCS = [
    (
        "检索评估指标: hit@k、MRR、Recall@k、nDCG 与 K 的取值",
        "theory_retrieval_metrics.md",
        "RAG 原理",
    ),
    (
        "问: Embedding 模型是怎么学会把文本 / 图片变成向量的? 是有监督还是无监督?",
        "theory_embedding_training.md",
        "Embedding 与语义搜索",
    ),
    (
        "问: 向量数据库有哪些部署模式? 学习时为什么用 Python 库? 该怎么选?",
        "theory_vectordb_deployment.md",
        "向量数据库",
    ),
    (
        "问: Chroma 的 tenant / database / collection 是什么? 和 sqlite 里的表什么关系?",
        "theory_chroma_structure.md",
        "Chroma",
    ),
    (
        "问: RAG 评测集怎么出题? 怎么检查题目有没有照抄原文?",
        "theory_eval_set_design.md",
        "RAG 原理",
    ),
    (
        "问: Hybrid、Rerank、Query Rewrite 该先上哪个? 怎么判断有没有用?",
        "theory_advanced_rag_choice.md",
        "RAG 原理",
    ),
    (
        "问: 模型可能已经背过资料, RAG 评估还有意义吗? 怎么测?",
        "theory_rag_contamination.md",
        "RAG 原理",
    ),
    (
        '问: 代码"改这里会影响哪里"怎么查? 调用图能确认什么?',
        "theory_call_graph.md",
        "RAG 原理",
    ),
    (
        "问: 文档里有图表和架构图, RAG 怎么做? 三种做法怎么选?",
        "theory_multimodal_rag.md",
        "08 多模态",
    ),
    (
        "问: 语音识别和语音问答怎么选型、怎么评估?",
        "theory_speech_pipeline.md",
        "08 多模态",
    ),
    (
        "问: 各平台都说兼容 OpenAI 接口, 为什么参数和行为还不一样?",
        "theory_openai_compatible.md",
        "02 模型选型与本地运行",
    ),
    (
        "问: MCP 和 Function Calling 是什么关系? 协议里有什么、部署时要注意什么?",
        "theory_mcp_protocol.md",
        "Agent 与 MCP",
    ),
    (
        "问: Agent 接第三方工具 / MCP server 有哪些安全风险? 怎么防?",
        "theory_agent_security.md",
        "Agent 与 MCP",
    ),
    (
        "问: Skill 是什么? Skill 和工具多了怎么办, 按需加载和工具路由怎么选?",
        "theory_skills_tool_routing.md",
        "Agent 与 MCP",
    ),
    (
        "问: 评估 Agent 时为什么不能只看最终答案?",
        "theory_agent_eval_trajectory.md",
        "09 可观测性、评估与 Harness(待补充)",
    ),
    (
        "问: LangGraph 状态图比 while 循环多了什么? checkpoint、interrupt、reducer 怎么用, 有哪些坑?",
        "theory_langgraph_state.md",
        "LangChain 与 LangGraph",
    ),
    (
        "问: Agent 要不要用 Plan-and-Execute 或多 Agent? 怎么用数据决定架构?",
        "theory_agent_architecture.md",
        "Agent 与 MCP",
    ),
    (
        "问: Agent 架构和模型能力绑得这么紧, auto model 时怎么设计? 有了通用 Agent 还要不要自己开发?",
        "theory_agent_model_and_build.md",
        "Agent 与 MCP",
    ),
    (
        "问: 长对话的上下文怎么管? 滑动窗口、摘要压缩、归档检索各丢什么?",
        "theory_context_memory.md",
        "LangChain 与 LangGraph",
    ),
    (
        "问: Agent 的可观测性怎么做? trace、span、OpenTelemetry 是什么, LangSmith / Langfuse / Phoenix 怎么选?",
        "theory_agent_observability.md",
        "09 可观测性、评估与 Harness(待补充)",
    ),
    (
        "问: 线上没有标准答案, 怎么评估 Agent 的回答? 成本和延迟的指标、告警怎么定?",
        "theory_online_eval_alerts.md",
        "09 可观测性、评估与 Harness(待补充)",
    ),
    (
        "问: Agent Harness 要做哪些事? 恢复、预算、沙箱、护栏、纠错、容错各解决什么, 代价是什么?",
        "theory_agent_harness.md",
        "09 可观测性、评估与 Harness(待补充)",
    ),
    (
        "问: 怎么评估一个 AI 应用 / Agent? 尺子要先校准吗?",
        "theory_evaluation.md",
        "09 可观测性、评估与 Harness(待补充)",
    ),
    (
        "问: 把 Agent 做成服务, 和普通 Web 后端有什么不一样?",
        "theory_agent_service.md",
        "10 全栈交付与部署(待补充)",
    ),
    (
        "问: AI Agent 的前端和普通 Web 前端有什么不一样?",
        "theory_agent_frontend.md",
        "10 全栈交付与部署(待补充)",
    ),
    (
        "问: 一个 AI 产品, 怎么让人敢信它的结论? 哪些部分不该交给模型?",
        "theory_trustworthy_product.md",
        "10 全栈交付与部署(待补充)",
    ),
    (
        "问: 从软件开发转 AI 应用工程 20 周, 最有用的是什么? 哪些结论和预期相反?",
        "theory_20_week_retro.md",
        "12 面试准备",
    ),
]


def publish_theories(yq: Yuque, update: str | None = None) -> None:
    """Create missing theory docs; with update=<text>, rewrite only those whose title contains it."""
    for title, source, folder in THEORY_DOCS:
        publish_theory(
            yq, title, source, folder, update=bool(update) and update in title
        )


if __name__ == "__main__":
    client = Yuque(BOOK_ID, referer=BOOK_URL)
    commands = {
        "notes": publish_notes,
        "supplements": publish_supplements,
        "nav": publish_nav,
        "theory": publish_theories,
        "update-supplements": lambda yq: publish_supplements(yq, update=True),
    }
    args = sys.argv[1:]
    if args and args[0] in ("update-note", "update-theory"):
        target = publish_notes if args[0] == "update-note" else publish_theories
        target(client, update=args[1])
    else:
        for command in args:
            commands[command](client)
