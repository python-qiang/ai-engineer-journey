"""
阶段 B/C: 知识库中文化 + 截图转文字

对每篇文档:
1. 截图: 用视觉模型生成"图片要点"(中文, 保留英文术语), 插在图片下方, 原图保留
2. 正文: 中文占比低于 0.6 的文档, 用 LLM 改写成中文(核心概念 / 关键字保留英文, 首次出现写成"英文(中文注解)");
   已经以中文为主的文档, 正文一字不改, 只插入图片要点
3. 标题: 统一成中文标题, 关键英文术语保留
4. 写回语雀(整篇替换为新内容并发布); 原文的 Markdown 和 lake 都在 devenv_temp/yuque_backup/ 里, 可以回滚

所有中间结果都缓存(图片要点、改写结果), 中断后重跑会从断点继续。
用法: python tools/yuque/localize.py <文件夹标题前缀...> [--dry-run] [--limit N]
"""

import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from llm import chat, vision
from show_tree import tree
from yuque import Yuque

BOOK_ID = 68612956
WORK = Path(__file__).resolve().parents[2] / "devenv_temp" / "yuque_backup"
IMG_NOTES = WORK / "image_notes"
LOCALIZED = WORK / "localized"
DONE_FILE = WORK / "localized_done.json"
IMAGE_RE = re.compile(r"!\[[^\]]*\]\((https://cdn\.nlark\.com/[^)\s]+)\)")
ZH_THRESHOLD = 0.6

IMAGE_PROMPT = (
    "这是一份 AI 课程笔记里的截图(多为英文幻灯片或图表)。请用中文写出图片的要点, 供知识库检索和复习使用:\n"
    "- 全部用中文表述, 只有核心术语保留英文原词(如 RAG、Embedding、LLM), 不要逐句保留英文原文\n"
    "- 文字/要点列表: 逐条写成中文要点; 表格: 用 Markdown 表格完整列出; 架构图/流程图: 用 2-6 条描述组件和数据流向;\n"
    "  代码: 原样转写到代码块里\n"
    "- 忽略页码、作者署名、水印、装饰性插图\n"
    "- **只写图中实际出现的信息**, 不要补充背景知识、优缺点、适用场景或任何推断; 图中信息少就少写\n"
    "- 最多 8 条, 只输出要点本身, 不要开场白"
)

TRANSLATE_PROMPT = """把下面这篇 AI 学习笔记改写成中文。要求:
1. 核心概念和专有名词保留英文原词(如 RAG、Embedding、Vector Database、Fine-Tuning、LLM、Token、Prompt), 每个术语第一次出现时写成"英文(中文注解)", 之后可以只写英文
2. 忠实于原文, 不增加原文没有的内容, 不删减要点
3. 保留原有的 Markdown 结构: 标题层级、列表、表格、链接、粗体
4. 代码块原样保留, 不翻译代码, 只可以翻译代码里的注释
5. 形如 [[IMG_3]] 的占位符必须原样保留在原来的位置, 一个都不能少, 不能改
6. 已经是中文的句子保持不变
只输出改写后的 Markdown 正文, 不要任何解释。

---原文---
{text}"""

TITLE_PROMPT = """把下面这些 AI 知识库文档标题改成中文标题。规则: 关键英文术语(RAG、LLM、Embedding、Fine-Tuning、Prompt、Token、Ollama、Chroma、Transformer、Hugging Face 等)保留英文;
标题简洁(不超过 30 个字); 已经是中文的标题只修正明显的错别字或拼写错误, 否则保持不变。
按 JSON 对象输出, key 是原标题, value 是新标题, 不要输出其他内容。

{titles}"""


def zh_ratio(text: str) -> float:
    letters = re.findall(r"[A-Za-z]|[\u4e00-\u9fff]", IMAGE_RE.sub("", text))
    return (
        sum(1 for ch in letters if "\u4e00" <= ch <= "\u9fff") / len(letters)
        if letters
        else 1.0
    )


def image_note(url: str) -> str:
    IMG_NOTES.mkdir(parents=True, exist_ok=True)
    cache = IMG_NOTES / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".md")
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    transport = httpx.HTTPTransport(
        local_address="0.0.0.0", retries=2
    )  # force IPv4: this machine's IPv6 has no route
    with httpx.Client(
        transport=transport, timeout=60, headers={"Referer": "https://www.yuque.com/"}
    ) as http:
        image = http.get(url).content
    mime = (
        "image/jpeg"
        if url.lower().split("?")[0].endswith((".jpg", ".jpeg"))
        else "image/png"
    )
    note, _ = vision(image, IMAGE_PROMPT, mime=mime)
    cache.write_text(note.strip(), encoding="utf-8")
    return note.strip()


def quote(note: str) -> str:
    return "\n".join(
        "> " + line if line.strip() else ">"
        for line in ["**图片要点**", ""] + note.splitlines()
    )


def split_for_translation(text: str, limit: int = 5000) -> list[str]:
    parts, current = [], ""
    for block in re.split(r"(?m)^(?=#{1,4} )", text):
        if current and len(current) + len(block) > limit:
            parts.append(current)
            current = ""
        current += block
    if current:
        parts.append(current)
    return parts


def translate_part(part: str, depth: int = 0) -> str:
    """Translate one piece; on a lost placeholder / code fence retry once, then split the piece in half."""
    expected = sorted(re.findall(r"\[\[IMG_C?\d+\]\]", part))
    for _ in range(2):
        out, _ = chat(TRANSLATE_PROMPT.format(text=part))
        out = re.sub(r"^```(?:markdown)?\n|\n```$", "", out.strip())
        if sorted(re.findall(r"\[\[IMG_C?\d+\]\]", out)) == expected and part.count(
            "```"
        ) == out.count("```"):
            return out
    paragraphs = part.split("\n\n")
    if depth >= 3 or len(paragraphs) < 2:
        raise RuntimeError(
            "translation lost image placeholders or code fences; refusing to write"
        )
    middle = len(paragraphs) // 2
    return (
        translate_part("\n\n".join(paragraphs[:middle]), depth + 1)
        + "\n\n"
        + translate_part("\n\n".join(paragraphs[middle:]), depth + 1)
    )


def localize_markdown(markdown: str) -> str:
    urls = IMAGE_RE.findall(markdown)
    with ThreadPoolExecutor(max_workers=4) as pool:
        notes = dict(zip(urls, pool.map(image_note, urls)))
    placeholders = {}

    def to_placeholder(match):
        key = f"[[IMG_{len(placeholders)}]]"
        placeholders[key] = match.group(0)
        return key

    text = IMAGE_RE.sub(to_placeholder, markdown)
    code_blocks: dict[str, str] = {}

    def protect_code(match):
        key = f"[[IMG_C{len(code_blocks)}]]"
        code_blocks[key] = match.group(0)
        return key

    text = re.sub(r"(?ms)^```.*?^```[ \t]*$", protect_code, text)
    if (
        zh_ratio(markdown) < ZH_THRESHOLD
        and re.sub(r"\[\[IMG_\d+\]\]", "", text).strip()
    ):
        text = "\n\n".join(translate_part(part) for part in split_for_translation(text))
    for key, block in code_blocks.items():
        text = text.replace(key, block, 1)
    for key, original in placeholders.items():
        url = IMAGE_RE.match(original).group(1)
        text = text.replace(key, f"\n{original}\n\n{quote(notes[url])}\n\n", 1)
    assert len(IMAGE_RE.findall(text)) == len(urls)
    return text


def chinese_titles(titles: list[str]) -> dict[str, str]:
    cache = WORK / "title_map.json"
    mapping = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [t for t in titles if t not in mapping]
    for i in range(0, len(todo), 40):
        batch = todo[i : i + 40]
        raw, _ = chat(TITLE_PROMPT.format(titles="\n".join(batch)), max_tokens=4000)
        mapping.update(
            {
                k: v
                for k, v in json.loads(
                    re.search(r"\{.*\}", raw, re.DOTALL).group(0)
                ).items()
                if k in batch
            }
        )
        cache.write_text(
            json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    return mapping


def docs_under(yq: Yuque, prefixes: list[str]) -> list[dict]:
    selected, inside = [], None
    for depth, node in tree(yq.catalog()):
        if depth == 0:
            inside = any(node["title"].startswith(p) for p in prefixes)
        if inside and node.get("doc_id"):
            selected.append(node)
    return selected


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry_run = "--dry-run" in sys.argv
    limit = (
        int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    )
    yq = Yuque(BOOK_ID, referer="https://www.yuque.com/u26340578/lvgyg9")
    done = set(json.loads(DONE_FILE.read_text())) if DONE_FILE.exists() else set()
    nodes = [n for n in docs_under(yq, args) if n["doc_id"] not in done][:limit]
    titles = chinese_titles([n["title"].replace("\n", " ") for n in nodes])
    LOCALIZED.mkdir(parents=True, exist_ok=True)
    print(f"{len(nodes)} docs to process (already done: {len(done)})")
    for n in nodes:
        doc_id, old_title = n["doc_id"], n["title"].replace("\n", " ")
        new_title = titles.get(old_title, old_title)
        try:
            markdown = yq.doc_markdown(doc_id)
            if "**图片要点**" in markdown:  # already written by an interrupted run
                result = markdown
            else:
                result = localize_markdown(markdown) if markdown.strip() else markdown
        except (
            RuntimeError,
            httpx.HTTPError,
        ) as e:  # keep going; failures are listed at the end
            print(f"  FAILED {doc_id} {old_title}: {e}")
            continue
        (LOCALIZED / f"{doc_id}.md").write_text(
            f"<!-- {new_title} -->\n{result}", encoding="utf-8"
        )
        print(
            f"  {'[dry] ' if dry_run else ''}{old_title[:50]} -> {new_title} | zh {zh_ratio(markdown):.2f} -> {zh_ratio(result):.2f} | images {len(IMAGE_RE.findall(markdown))}"
        )
        if dry_run:
            continue
        if result.strip() and result != markdown:
            yq.set_markdown(doc_id, result)
        if new_title != old_title:
            yq.rename_doc(doc_id, new_title)
        done.add(doc_id)
        DONE_FILE.write_text(json.dumps(sorted(done)), encoding="utf-8")


if __name__ == "__main__":
    main()
