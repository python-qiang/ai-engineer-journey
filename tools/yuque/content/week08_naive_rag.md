# 第 8 周 组装 Naive RAG 并直面缺陷

> 实战笔记: 理论见"04 RAG 检索增强生成 > RAG 原理"。代码: [framework/rag.py](https://github.com/python-qiang/ai-engineer-journey/blob/main/src/framework/rag.py)、[week08_naive_rag](https://github.com/python-qiang/ai-engineer-journey/tree/main/src/week08_naive_rag)(含 failure_cases.md 和 rag_demo.py)。
> 系统: 解析(清洗 + OCR)-> 按章节递归切分 240 字 -> qwen3.7-text-embedding-flash -> Chroma -> top-k -> strict prompt -> qwen-plus 生成 + 来源引用。36 个问题, 单次运行。

## 1. RAG prompt 怎么写

- 资料编号: 每条前面写"[n] 文件 | 章节 | 页码 | 年份", 模型用 [n] 引用, 程序把 [n] 还原成出处
- strict 规则: ① 只用资料里明确写出的信息 ② 资料没有答案时只回答固定的一句话(便于程序判断)③ 每个结论后标 [编号] ④ 资料冲突时以年份新的为准并说明旧规定 ⑤ 先结论后条件
- 规则 ④ 的风险: 年份从文件名推断不可靠; 新文件可能只改了部分条款

## 2. 有 RAG vs 无 RAG

- RAG 24/24, 无 RAG 11/24——而且无 RAG 的"答对"大多是巧合或通用常识(年假 15 天、婚假 3 天是国家规定)
- 无 RAG 的幻觉: 问"青鸾是什么"(公司报销系统), 模型讲了一大段神话里的神鸟; 问"研发部报销找谁审批", 编了一套通用流程

## 3. 失败案例(4 种配置 × 36 题, 11 个失败)

| 失败 | 配置 | 环节 | 办法 |
|---|---|---|---|
| 扫描件问题答"不知道" | 初版流水线(没 OCR) | 解析 | OCR |
| "年假顺延至何时"答"资料被截断" | 固定 120 字切分 | 切分 | 递归切分 |
| "哪些费用不需要发票"总召回"必须提供发票" | 所有配置 | 检索 | 改写 / Hybrid / Rerank |
| 多跳(审批人名字)说不出 | k=1 | 检索 | 增大 k、问题拆分 |
| 住宿限额答 500(旧规定), **Triad 三项全满分** | k=1 | 检索 + 版本管理 | k≥3 + 冲突规则 + 时效加权; 根本上要有生效日期 metadata |
| 弱模型编出"国外住宿 300 元/晚" | qwen2.5:1.5b | 生成 | 换更强的模型 |

按环节: 检索 7、解析 / 切分 4、生成 0(qwen-plus)。**先修解析和检索, 再谈 prompt**。

## 4. 评估方法

- 检索和生成分开: 检索看 evidence 是否在 top-k 里(不用 LLM, 便宜确定); 生成看关键事实 + RAG Triad
- RAG Triad: context relevance(资料相关吗)、groundedness(回答有依据吗)、answer relevance(切题吗)
- Triad 查不出"依据过时"; LLM 裁判也会把不相关资料判成相关——关键案例要人工看
- 自动判对很粗: "可能是 1 天、2 天或 3 天"也包含"2 天"

## 5. 简单优化

| 旋钮 | 结果 |
|---|---|
| top-k(取前 k 条资料交给大模型) 1 / 3 / 5 / 10 | 正确 31 / 35 / 35 / 36, prompt token 296 / 536 / 782 / 1386; k=3 基本到顶, Demo 用 k=5(K 怎么定见"RAG 原理 > 检索评估指标") |
| chunk_size 120 / 240 / 480 | 都是 35/36(样例章节太短, 测不出) |
| basic vs strict prompt | qwen-plus 下没差别; 弱模型下都有幻觉和冲突错误, strict 只修好了一个拒答 |
| 时效加权(每早一年减 0.1) | k=1 时把 2025 版排到第 1 |
| 手动改写 "餐补 说明 无需发票" | 找到了, 但要先知道答案在哪才能写出来 |

## 6. 踩坑

- 免费额度按模型分别计算, 用完直接 403(`Free quota exhausted`); 账号开着"只用免费额度"时不会自动转付费。准备备用模型, 把模型名做成配置
- 交给 LLM 的资料要去重, 否则重叠 chunk 占满 top-k
