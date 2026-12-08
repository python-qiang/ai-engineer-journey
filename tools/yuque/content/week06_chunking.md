# 第 6 周 文档解析与分块

> 实战笔记: 理论见"04 RAG 检索增强生成 > RAG 原理 > RAG Components: Ingestion"。代码: [week06_chunking](https://github.com/python-qiang/ai-engineer-journey/tree/main/src/week06_chunking)、[framework/parsing.py](https://github.com/python-qiang/ai-engineer-journey/blob/main/src/framework/parsing.py)、[framework/chunking.py](https://github.com/python-qiang/ai-engineer-journey/blob/main/src/framework/chunking.py)。
> 语料: 虚构公司的 6 份制度文档(PDF 含页眉页脚和表格、扫描件、Word、Excel、HTML、Markdown), 故意埋了 2 处新旧规定冲突和 1 个多跳问题。

## 1. 解析: garbage in, garbage out

| 格式 | 要做的事 | 实测 |
|---|---|---|
| PDF | 去页眉页脚(上下 8% 区域 + 至少一半页面重复, 数字换成 # 再比较); 接回被换行切断的句子; 按章节标题分段 | 原文"内部资料""第 X 页"各出现 3 次, 清洗后 0 次 |
| PDF 表格 | `page.find_tables()` 整块提取成 Markdown 表格 | `get_text()` 会把表格拍成一格一行, 行列关系丢失 |
| 扫描件 | 每页可提取字符数约 0 且有图片 -> OCR(视觉模型 qwen3-vl-plus) | OCR 会把 `8899` 拆成 `8 8 9 9`、输出全角空格; **还认错了一个字("内" -> "內")**, 清理规则修不了, 要抽查 |
| Word | 按 body 顺序同时遍历段落和表格; 用 Heading 样式划分章节 | 否则表格和介绍它的段落分开 |
| Excel | 每行保留列名: `城市等级=一线城市; 每晚住宿限额(元)=600` | 拍平后不知道 600 属于哪一列 |
| HTML | 只取 main / article, 去掉 nav / aside / footer / script | |

统一中间表示: Section = 文本 + metadata(source / format / page / section / kind)。

## 2. 分块策略

- fixed(固定长度): 简单, 但会把句子和表格切断
- paragraph(按段落): 尊重结构, 但长短不一(9 字的碎片)
- recursive(递归): 先按段落切, 太长再按句号、逗号切, 再合并到接近 size——**常用默认方案**
- overlap(重叠): 10%~20%; 能补回一部分被切断的句子(19 句里断句从 6 降到 3), 30% 的 overlap 多存 41% 的字
- 结构感知: 先按章节切成 Section, 再在内部递归切; 表格整块保留, 太长按行切并重复表头
- contextual header(上下文标题: 在切片开头加上"文件 | 章节", 让它脱离原文也知道在讲什么): chunk(切片: 长文档切出来的一小段) 开头加"[文件 | 章节]"
- 父子分块(parent-child(父子分块: 小块用来检索, 命中后把它所属的大块交给大模型)): 小块检索, 命中后返回所属的大块给 LLM(大语言模型)
- 中文约 0.57 个 Qwen token(模型计数和计费的最小文本单位) / 字; 用 nomic(512 token)时 chunk 建议不超过 400~500 字

## 3. 分块评估(24 个带标注的问题)

评测方法: 每个问题标注"答案所在的原文片段"(evidence), 检索结果里出现就算命中——和切分方式无关, 能横向比较。

| 配置 | MRR(平均倒数排名: 正确资料排第 1 记 1 分、第 2 记 1/2 分……再取平均, 衡量排得有多靠前) |
|---|---|
| 整篇固定长度 60 / 120 / 240 字 | 0.71 / 0.76 / 0.82 |
| 整篇递归 120 / 240 字(overlap 20%) | 0.96 / 0.96 |
| 按章节递归 120 字 带 / 不带 header | 0.935 / 0.957 |
| PDF 不清洗 | 0.86(换行把一句话切成两个 chunk) |
| 不做 OCR | 0.87(扫描件内容根本没进库) |
| 父子分块 60 -> 400 | 0.957 |

结论(限这份小语料): **在哪里切比切多大重要得多**; 不清洗、不 OCR 都有明确的失败; contextual header 没有可测出的提升(差 1 个问题)。

## 4. 代码按函数切分(AST)

- Python `ast` 模块拿到每个函数 / 类的起止行号, 一个函数一个 chunk, metadata 带文件、符号名、行号
- 固定 400 字符切分时, 37 个函数里有 29 个被切断; 4 个代码问题 top-1: AST(抽象语法树: 解析器把源码变成的树形结构, 能拿到每个函数的起止行号) 3/4, 固定长度 2/4
- 向量检索分不清"谁负责"和"谁调用了它", 影响分析需要调用图(call graph(调用图: 谁调用了谁的关系图))

## 5. 分块速查表

| 文档类型 | 建议 |
|---|---|
| 有章节的制度 / 手册 | 按章节切 section, 内部递归切分, overlap 10%~20% |
| PDF | 先清洗页眉页脚、接回断行 |
| 扫描件 | 检测 + OCR + 清理 + 抽查错字 |
| 表格 | 整块保留; 太长按行切并重复表头 |
| Excel | 每行一条记录并保留列名 |
| 代码 | 按函数 / 类切(AST) |
| chunk 大小 | 中文 100~400 字起步, 不超过 Embedding(向量嵌入: 把一段文本变成一串数字, 意思相近的文本数字也相近) 上限, 用自己的问题集实测 |
