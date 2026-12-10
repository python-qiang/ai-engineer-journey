# 第 10 周笔记：Advanced RAG

> 原始输出在 `devenv_temp/test_results/week10/`（不入库）。下面的结论只对 httpx 0.29.0 文档、这 56 道题、qwen3-vl-embedding 成立。

## 0. 语料和评测集为什么要换（开课复审，2026-12-09）

- 第 6-8 周的样例语料只有 23 个 chunk，36 题里 hit@10 已经是 1.00，Hybrid / Rerank 没有提升空间
- 换成 httpx 0.29.0 的 23 篇文档 + CHANGELOG（约 17 万字符），和 venv 里装的版本一致；第 10f 和之后的影响分析用同一个项目的源码
- 工作中的 CPI 文档和 Gerrit 代码不用：会发到第三方云 API、会进个人仓库、作品集也不能展示
- 外部材料（双路召回、GraphRAG 多跳）的吸收情况见大纲第 10 周复审块

## 1. 10a 语料与评测集

### 1.1 做了什么

- `corpus.py`：clone 固定版本、解析、切分、加载题目，10b-10f 共用
- `data/httpx_questions.json`：56 题，7 类（同义改写 12 / 标识符 12 / 否定 6 / 多跳 8 / 对比 6 / 冲突 4 / 无答案 8），中英各 28，dev / test 各 28。
  冲突题是文档自己矛盾的地方：troubleshooting 说"不支持 HTTPS 代理"，CHANGELOG 0.25.0 写"Support HTTPS proxies"；
  event-hooks 说 hook 可以修改 request/response，compatibility 说不能
- 修了两处框架代码：`parse_markdown` 把代码块里的 `# 注释` 当成标题（httpx 文档的代码示例里很多），递归切分加了英文句号 `". "`。
  第 6-8 周的中文语料里两种情况都没有，切分结果不变（已检查）

### 1.2 题目改写：4 道英文题贴着原文写

用户问"怎么看题目有没有照抄原文"后，在 Part B 加了一个检查：英文、非标识符题里，问题的实词有多少也出现在证据所在的 chunk 里。
话题名词（proxy、timeout）避免不了；问题的动词和句式和原文一样才算抄。查出 4 道：

| 题 | 改写前 | 原文 |
|---|---|---|
| m06 | "The app= shortcut was deprecated in favour of what" | "The `app=...` shortcut has been deprecated" |
| k02 | "Can an event hook modify the request or response object?" | "allowed to modify `request` and `response` objects" |
| k04 | "pick up credentials from ~/.netrc automatically" | "no longer automatically handled" |
| m08 | "exception is raised … connection pool" | "`PoolTimeout` exception is raised … connection pool" |

改写后这 4 道的共享词从 3-6 个降到 1-4 个，检索结果也变了：m06、m08、k02 掉出前 10，k04 排第 3。
**照抄不只让 BM25 占便宜，dense 检索同样吃这个红利**——下面的基线是改写后的数字，比改写前（dev hit@5 0.88、test 0.83）低。
出题和查照抄的通用方法记在语雀"RAG 原理 > 问: RAG 评测集怎么出题? 怎么检查题目有没有照抄原文?"。

### 1.3 dense 基线（qwen3-vl-embedding，top-10，单次运行，改写后）

chunk 大小（dev 24 道有答案的题）：

| size | chunks | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|
| 400 | 657 | 0.58 | 0.75 | 0.79 | 0.92 | 0.68 |
| 800 | 428 | 0.54 | 0.75 | 0.79 | 0.88 | 0.65 |
| 1200 | 377 | 0.58 | 0.75 | 0.88 | 0.88 | 0.67 |

三档的差别只有 1-2 道题，在这个题量下分不出好坏。选 800：每个 chunk 带的上下文更多，生成时 top-5 的总长度也还可控。

size 800 按类型（hit@5）：

| kind | dev | test | 说明 |
|---|---|---|---|
| identifier | 1.00 | 1.00 | 报错原文、环境变量名都能找到 |
| negation | 1.00 | 1.00 | httpx 的否定题不难，比第 8 周 h01 容易 |
| paraphrase | 1.00 | 0.83 | |
| comparison | 1.00 | 1.00 | hit@1 只有 0.33：两段证据要都进前几名 |
| multi_hop | 0.00 | 0.50 | 第二段证据经常排到 6-10 名或更后 |
| conflict | 0.50 | 0.00 | CHANGELOG 里的那一条（k01、k03）、改写后的 k02 都进不了前 10 |

按语言（hit@5）：dev 英文 0.82 / 中文 0.77，test 英文 0.85 / 中文 0.73。改写前英文是 0.92-1.00，看起来中文比英文差 2 成；
改写后差距缩小到 5-12 个百分点，原来的差距有一部分是英文题照抄原文造成的。

### 1.4 发现

1. **标识符类问题在 dense 检索下没有失败**。第 5 周在小语料上没复现"错误码搜不到"，这次换成 428 个 chunk 的英文语料、
   12 道带类名 / 环境变量 / 报错原文的题，hit@5 仍然是 1.00。"向量检索搜不到错误码"在这个模型和语料上不成立；
   BM25 能不能帮忙，要看它能不能把 hit@1 提上去（10b）
2. **真正的弱点是多跳和冲突，其次是中文问题**。多跳和对比需要两段证据同时进前几名；冲突题的另一半证据在 CHANGELOG 里
   （一行版本说明，和问题的措辞差很远）
3. **提升主要会体现在 hit@1 / hit@3 / MRR**。hit@10 已有 0.88-0.92，生成时只放前 5 个 chunk，前几名的排序才是重点
4. **评测集本身要审**：4 道照抄的题让基线虚高了约 1 成。出题人看着原文写题几乎一定会带上原文的词，所以要有一个机械的检查
5. **回归集**：换成 qwen3-vl-embedding 后，第 8 周的 36 题 hit@5 0.97；h01（否定）第 2 名就召回了（第 8 周用 qwen3.7-text-embedding-flash 时一直失败）；
   q08 多跳的第二段"研发部总监是周明"排在第 8，前 5 里没有，和第 9 周 03a 看到的一致

### 1.5 检查题参考答案（10a 文末）

1. 老题在 23 个 chunk 上 hit@10 已经是 1.00，任何优化都看不出差别。httpx 语料大 20 倍，有大量相似内容和 CHANGELOG 这种措辞完全不同的文本，
   多跳、冲突、跨语言都会失败，优化才有可测的对象
2. 抄原文的词，问题和证据之间就有大量相同的词，BM25 这种关键词方法会占便宜，结果高估它；真实用户不会照着文档提问
3. 看着 test 调参，test 分数就不再代表"没见过的题"，报告出来会偏高（evaluation leakage）。dev 用来做决定，test 只在最后报一次
4. 注释行会切出一个以注释为标题的新 section，正文被拆散，contextual header 也会写错（比如 "Timeout if a connection takes more than 5 seconds..."
   变成章节名），检索时这些碎片排序会乱，引用出处也是错的
5. 在生成阶段：检索总会返回 top-k，系统要判断这些内容是否真的能回答问题，不能就说"没有找到"。10e 端到端评估时测拒答率和编造率
