"""
tools/gloss.py - 给 Markdown 里的 AI 术语补中文注解(每份文档只在第一次出现时补)

规则(见 .kiro/steering/coaching-rules.md "AI 领域术语规则"): 英文原词保留, 后面加"(中文注解)", 注解要通俗, 不直译。
跳过: 代码块、行内代码、链接地址、标题行、已经带括号注解的位置。

用法:
    python tools/gloss.py check <文件...>    # 只列出缺注解的术语
    python tools/gloss.py fix <文件...>      # 直接改文件
"""

import re
import sys
from pathlib import Path

# (regex, gloss, case_sensitive). Order matters a little: longer phrases before their parts.
GLOSSARY: list[tuple[str, str, bool]] = [
    (r"RAG Triad", "RAG 三角: 检查资料相关性、回答有据性、回答切题性三件事", True),
    (r"RAG", "检索增强生成: 先从资料库找到相关内容, 再让大模型依据这些内容回答", True),
    (r"LLM", "大语言模型", True),
    (
        r"[Ee]mbedding",
        "向量嵌入: 把一段文本变成一串数字, 意思相近的文本数字也相近",
        True,
    ),
    (r"[Cc]hunk", "切片: 长文档切出来的一小段", True),
    (r"[Oo]verlap", "重叠: 相邻两个切片共享的一段内容, 防止关键句被切断", True),
    (r"[Mm]etadata", "元数据: 每段内容附带的出处信息, 如文件名、页码、章节", True),
    (r"top-k", "取相似度最高的前 k 条资料", True),
    (r"hit@(?:k|\d+)", "前 k 名命中率: 正确资料有没有排进前 k 名", True),
    (
        r"MRR",
        "平均倒数排名: 正确资料排第 1 记 1 分、第 2 记 1/2 分……再取平均, 衡量排得有多靠前",
        True,
    ),
    (r"Recall@(?:k|\d+)", "召回率: 前 k 条里找回了多少正确资料", True),
    (r"nDCG(?:@\d+)?", "归一化折损累计增益: 既看找没找到, 也看排得靠不靠前", True),
    (r"OCR", "光学字符识别: 把图片里的字识别成文字", True),
    (r"HNSW", "一种向量索引: 把向量连成多层的图, 先在上层粗跳再到下层细找", True),
    (r"ANN", "近似最近邻: 牺牲极少的准确度换取快得多的向量搜索", True),
    (r"Hybrid(?: Search)?", "混合检索: 语义检索和关键词检索一起用", True),
    (r"[Rr]erank", "重排序: 先粗检索一批, 再用更精确的模型逐条重新打分", True),
    (r"Query Rewrite", "问题改写: 先把用户的问题改写成更适合检索的说法", True),
    (r"Multi-Query", "多查询: 把一个问题改写成几种问法分别检索再合并", True),
    (r"HyDE", "先让模型写一个假想答案, 用它去检索", True),
    (r"GraphRAG", "图谱 RAG: 把实体和关系建成图, 沿关系链找答案", True),
    (r"groundedness", "有据性: 回答里的说法能不能在资料里找到出处", False),
    (r"context relevance", "上下文相关性: 找回来的资料和问题相不相关", False),
    (r"answer relevance", "回答相关性: 回答切不切题", False),
    (r"LLM-as-judge", "让大模型当裁判来打分", False),
    (r"MTEB", "文本嵌入模型的综合评测榜", True),
    (r"BEIR", "检索评测数据集合集", True),
    (r"MRL", "套娃表示学习: 向量可以截短维度而不必重新计算", True),
    (r"MoE", "混合专家: 模型由多个子网络组成, 每次只激活其中几个", True),
    (r"AST", "抽象语法树: 解析器把源码变成的树形结构, 能拿到每个函数的起止行号", True),
    (r"call graph", "调用图: 谁调用了谁的关系图", False),
    (
        r"contextual header",
        '上下文标题: 在切片开头加上"文件 | 章节", 让它脱离原文也知道在讲什么',
        False,
    ),
    (r"parent-child", "父子分块: 小块用来检索, 命中后把它所属的大块交给大模型", False),
    (r"[Pp]rompt", "提示词: 发给模型的完整输入", True),
    (r"[Tt]oken", "模型计数和计费的最小文本单位, 中文约 0.6 个 / 字", True),
    (r"few-shot", "少样本: 在提示词里给几个示例", False),
    (r"zero-shot", "零样本: 不给示例直接让模型做", False),
    (r"CoT", "思维链: 让模型先写出推理步骤再给答案", True),
    (r"dev", "开发集: 用来看失败案例、做决策的那部分测试题", True),
    (r"test", "测试集: 只用来报告最终数字、调参时不看的那部分测试题", True),
    (r"[Tt]emperature", "温度: 控制输出的随机程度, 越高越发散", True),
    (r"[Tt]op-p", "核采样: 只在累计概率达到 p 的候选词里挑下一个词", True),
]

BEFORE = r"(?<![A-Za-z0-9_\-./@$=])"
AFTER = r"(?![A-Za-z0-9_\-/@=])"
PROTECTED = re.compile(
    r"```.*?```"  # fenced code
    r"|`[^`\n]*`"  # inline code
    r"|\[[^\]\n]*\]\([^)]*\)"  # whole markdown link (text + target), e.g. table-of-contents entries
    r"|https?://\S+"  # bare URL
    r"|<!--.*?-->"  # html comment
    r"|(?m:^#[^\n]*$)"  # heading line
    r"|(?m:^\|[ \-|:]+\|$)",  # table separator
    re.DOTALL,
)


def _protected_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in PROTECTED.finditer(text)]


def _first_free_match(text: str, pattern: re.Pattern) -> re.Match | None:
    spans = _protected_spans(text)
    for m in pattern.finditer(text):
        if not any(a <= m.start() < b for a, b in spans):
            return m
    return None


def missing_glosses(text: str) -> list[str]:
    return add_glosses(text)[1]


def add_glosses(text: str, already: str = "") -> tuple[str, list[str]]:
    """Gloss the first free occurrence of each term. Terms that already appear in `already` (e.g. the earlier part
    of the same document when appending a section) are left alone."""
    added = []
    for regex, gloss, case_sensitive in GLOSSARY:
        pattern = re.compile(
            BEFORE + "(?:" + regex + ")" + AFTER, 0 if case_sensitive else re.IGNORECASE
        )
        if already and _first_free_match(already, pattern):
            continue
        m = _first_free_match(text, pattern)
        if m is None:
            continue
        tail = text[m.end() :]
        bold = re.match(r"\*\*", tail)
        insert_at = m.end() + (2 if bold else 0)
        if re.match(r"\s*[(（]", text[insert_at:]):
            continue
        head = re.split(r"[:：,]", gloss)[0].strip()
        if (
            text[insert_at:].lstrip().startswith(head)
        ):  # already explained in Chinese right after, e.g. "CoT 思维链"
            continue
        text = text[:insert_at] + f"({gloss})" + text[insert_at:]
        added.append(m.group(0))
    return text, added


if __name__ == "__main__":
    mode, files = sys.argv[1], sys.argv[2:]
    for name in files:
        path = Path(name)
        original = path.read_text(encoding="utf-8")
        updated, added = add_glosses(original)
        print(f"{path}: {len(added)} {'added' if mode == 'fix' else 'missing'} {added}")
        if mode == "fix" and added:
            path.write_text(updated, encoding="utf-8")
