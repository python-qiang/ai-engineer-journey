"""
第6周 - 第1节 - 任务1: 文档解析 —— PDF / Word / Excel / Markdown / HTML -> 统一的 Section

> Month 1 交付期的临时分工: 代码由教练写好。解析逻辑在 framework/parsing.py(第 7、8 周复用),
> 本文件只跑实验。你的任务: 读懂 parsing.py 里每个解析函数、跑通实验、回答文末检查题(答案在 docs/notes.md §2)。

=== 本任务完成后你需要掌握的 ===

1. RAG 的效果上限由解析决定(garbage in, garbage out, 垃圾进垃圾出): 解析错了, 后面的检索和生成都救不回来
2. 各格式的要点:
   - PDF 存的是"在第几页什么坐标画什么字", 不是段落结构。要做: 去页眉页脚、把被换行切断的句子接回来、
     表格整块提取(PyMuPDF 的 find_tables)、按章节标题分段
   - 扫描件 PDF(scanned PDF)里只有图片, 提取文字得到 0 个字符 -> 需要 OCR(Optical Character Recognition, 光学字符识别)
   - Word: 按文档顺序遍历段落和表格(否则表格会和介绍它的段落分开), 用标题样式(Heading 1/2)划分章节
   - Excel: 每一行保留列名("城市等级=一线城市; 每晚住宿限额(元)=600"), 不要拍平成一串数字
   - HTML: 去掉导航、广告、页脚、脚本, 只保留正文(main / article)
   - Markdown: 按 # 标题层级切分, 章节路径作为 metadata
3. 统一的中间表示: Section(text + metadata: source / format / page / section / kind)。
   后面分块、入库、引用来源都依赖这些 metadata

=== 本任务不需要关心的 ===

- 复杂版面(多栏、跨页表格、页眉里夹着正文)的通用解决方案: 生产里常用专门工具(如 MinerU、Docling、Unstructured), 这里只了解
- 分块 -> 06b; 版面分析(layout analysis)模型 -> 不在本课程范围
- 多模态模型原理 -> 第 11 周(本任务只把 OCR 当一个函数调用)

=== 练习 ===

运行: python 06a_document_parsing.py [e1 e2 e3 e4 e5], 不带参数全跑。样例文档由 data/build_sample_docs.py 生成(虚构公司, 无真实数据)
- e1: 解析 6 个样例文档, 打印每个文档解析出的 section 数、字数、类型
- e2: PDF 清洗前后对比: 页眉页脚噪声出现了几次, 被换行切断的句子长什么样
- e3: 表格: PDF 表格用 find_tables 提取 vs 直接取文字; Excel 保留列名 vs 拍平
- e4: 扫描件检测: 每页可提取的字符数
- e5: 用视觉模型对扫描件做 OCR(约 0.01 元以内, 结果有缓存), 观察 OCR 的格式问题和清理效果

=== 提示 ===

- 依赖(pipenv 已安装): pymupdf==2.2, python-docx==1.2.0, openpyxl==3.1.5, beautifulsoup4==4.15.0
- OCR 用 framework/vision.py 的 image_to_text(默认模型 qwen3-vl-plus, 可用环境变量 VISION_MODEL 改)
"""

# ============================================================
# 代码
# ============================================================

import sys
from pathlib import Path

import openpyxl
import pymupdf

from framework.parsing import normalize_ocr_text, parse_directory, parse_pdf, parse_xlsx

DOCS = Path(__file__).parent / "data" / "docs"
HANDBOOK = DOCS / "employee_handbook_2024.pdf"
SCANNED = DOCS / "safety_notice_scanned.pdf"


def e1():
    print("\n=== e1: parse every sample document ===")
    sections = parse_directory(DOCS)
    by_source: dict[str, list] = {}
    for s in sections:
        by_source.setdefault(s.metadata["source"], []).append(s)
    print(f"{'source':<32}{'format':>9}{'sections':>10}{'chars':>8}  kinds")
    for source, items in by_source.items():
        kinds = sorted({s.metadata["kind"] for s in items})
        print(
            f"{source:<32}{items[0].metadata['format']:>9}{len(items):>10}{sum(len(s.text) for s in items):>8}  {kinds}"
        )
    print("\nexample section metadata:", sections[3].metadata)


def e2():
    print("\n=== e2: PDF raw text vs cleaned sections ===")
    raw = "\n".join(s.text for s in parse_pdf(HANDBOOK, clean=False))
    clean = "\n".join(s.text for s in parse_pdf(HANDBOOK, clean=True))
    for marker in ["内部资料", "页 共"]:
        print(
            f"'{marker}' occurrences: raw={raw.count(marker)}, cleaned={clean.count(marker)}"
        )
    print("\nraw text around a wrapped line:")
    start = raw.index("迟到")
    print(repr(raw[start : start + 60]))
    start = clean.index("迟到")
    print("cleaned:")
    print(repr(clean[start : start + 60]))


def e3():
    print("\n=== e3: tables ===")
    page = pymupdf.open(HANDBOOK)[1]
    print("PDF page text as extracted (cells become separate lines, structure lost):")
    print(repr(page.get_text()[page.get_text().index("累计") :][:90]))
    table_section = next(
        s for s in parse_pdf(HANDBOOK) if s.metadata["kind"] == "table"
    )
    print("\nfind_tables -> markdown (kept whole as one section):")
    print(table_section.text)

    path = DOCS / "allowance_2025.xlsx"
    sheet = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    flat = " ".join(
        str(c)
        for row in sheet.iter_rows(values_only=True)
        for c in row
        if c is not None
    )
    print("\nExcel flattened (which number belongs to which column?):")
    print(flat[:120])
    print("\nExcel with column names on every row:")
    print(parse_xlsx(path)[0].text)


def e4():
    print("\n=== e4: scanned PDF detection ===")
    for path in [HANDBOOK, SCANNED]:
        doc = pymupdf.open(path)
        counts = [len(page.get_text().strip()) for page in doc]
        images = [len(page.get_images()) for page in doc]
        print(f"{path.name:<32} chars per page={counts} images per page={images}")
    print(
        "parse_pdf result for the scanned file:",
        [s.metadata for s in parse_pdf(SCANNED)],
    )


def e5():
    print("\n=== e5: OCR the scanned page with a vision model ===")
    sections = parse_pdf(SCANNED, ocr=True)
    for s in sections:
        print(s.metadata)
        print(s.text)
    sample = "示例科技 安全生产须知( 扫描件)\n2． 发现火情立即拨打园区安保电话 8 8 9 9 ， 并按疏散指示撤离。"
    print("\nnormalize_ocr_text on a typical raw OCR output:")
    print(repr(sample))
    print(repr(normalize_ocr_text(sample)))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5"]:
        globals()[name]()


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §2) ===

1. 为什么不能直接用 page.get_text() 的结果去切分? 举出 e2 里看到的两种问题, 它们各自会让检索出什么错?
2. 页眉页脚是怎么被识别出来的? 如果一份 PDF 只有 1 页, 这个方法还管用吗? 为什么要把数字替换成 # 再比较?
3. 为什么表格要整块保留? Excel 为什么要在每一行保留列名?
4. 怎么判断一份 PDF 是扫描件? OCR 之后为什么还要做一次清理(看 e5 的 "8 8 9 9")?
5. 解析 Word 时为什么要按 body 里的顺序同时遍历段落和表格, 而不是先取所有段落再取所有表格?
"""
