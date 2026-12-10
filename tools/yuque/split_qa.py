"""
把"12 面试准备 > Q&A"拆成一问一篇, 放到对应主题目录; 每篇保留原问题, 加"2026-12 复核"说明, 并修正过时 / 错误的内容。

输入: devenv_temp/qa_split/original.md(Q&A 文档的 Markdown 导出)
用法: python tools/yuque/split_qa.py --dry-run   (生成到 devenv_temp/qa_split/out/ 供检查)
      python tools/yuque/split_qa.py             (写入语雀)
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss import add_glosses
from yuque import Yuque

BOOK_ID = 68612956
BOOK_URL = "https://www.yuque.com/u26340578/lvgyg9"
WORK = Path(__file__).resolve().parents[2] / "devenv_temp" / "qa_split"
QUESTION_LINES = [1, 91, 179, 293, 365, 510, 699, 829, 916, 1021, 1173, 1229]
LLM, DEPLOY, AGENT, EMB, VDB = (
    "大语言模型 LLM",
    "02 模型选型与本地运行",
    "Agent 与 MCP",
    "Embedding 与语义搜索",
    "向量数据库",
)
METRICS_DOC = "检索评估指标"

H100_NOTE = "（具体算力以厂商规格为准）"

QA = [
    {
        "title": "问: 各家的分词方法有什么不同? 为什么有 token 上限, 怎么提高?",
        "folder": LLM,
        "review": [
            "Tiktoken 是 OpenAI 实现 BPE 的**库**, 不是一种独立的分词方法; SentencePiece 是一个工具包, 里面可以选 BPE 或 Unigram 算法。现在主流大模型基本都用 byte-level BPE(字节级 BPE), 包括 GPT 系列和千问(第 1 周笔记)",
            '中文的 token 效率取决于分词器: 千问分词器实测约 0.57 个 token / 字(第 6 周), 和早期"1 个汉字 1.5~2 个 token"的说法差别很大',
            "上下文长度的数字已过时: GPT-4 的 8K / 32K 是 2023 年的; 2026 年主流模型普遍 128K 起, 千问 qwen3.7-plus 是 1M(第 2 周笔记)。具体以官方文档为准",
            '"提高上限"里原来的"混合精度""用 BPE 压缩"两条不准确, 已改。扩展长上下文现在主要靠: 位置编码外推(如 RoPE 缩放)、FlashAttention 这类高效注意力实现、KV cache 优化; 应用开发者手里最常用的仍然是 RAG / 分块 / 摘要压缩',
        ],
        "replace": [
            (
                "| **Tiktoken** | OpenAI 的高效 BPE 实现，优化速度和内存占用。 |",
                "| **Tiktoken** | OpenAI 的高效 BPE **实现库**（不是独立的分词方法），优化速度和内存占用。 |",
            ),
            (
                "（如 GPT-4 的 32,768 Token）",
                "（如早期 GPT-4 的 32,768 Token；2026 年主流模型普遍 128K 起，千问 qwen3.7-plus 为 1M）",
            ),
            (
                "| **编解码（Compression）** | 使用压缩算法（如 BPE 编码）减少 Token 数量。 | 文本压缩需求高（如代码生成）。 |",
                "| **摘要压缩（Compression）** | 先让模型把旧内容压缩成摘要，再放进上下文（第 2 周 03b 的摘要压缩就是这个思路）。 | 长对话、长文档。 |",
            ),
            (
                "（如 LONGLLaMA 通过训练扩展到 256K Token）",
                "（如训练后期用长文本继续训练）",
            ),
            (
                "+ **混合精度训练**：  \n    - 使用混合精度（FP16/FP32）减少内存占用，支持更长的序列长度。",
                "+ **高效注意力与位置编码外推**：  \n    - FlashAttention 等实现减少显存和计算；RoPE 缩放等方法让模型处理比训练时更长的序列。",
            ),
        ],
    },
    {
        "title": "问: LLM 是怎么理解、思考并回答问题的?",
        "folder": LLM,
        "review": [
            "`[CLS]` / `[SEP]` 是 BERT 这类模型的特殊 token; GPT、千问这类对话模型用的是 chat template(对话模板)里的特殊 token, 如 `<|im_start|>` / `<|im_end|>`(第 2 周实测每条消息固定多 5 个 token), 已改",
            '"思考": 2025 年起的 reasoning model(推理模型)会先生成一段 thinking(思考过程)再给答案。本质仍是逐个预测 token, 但难题上准确率明显更高, 代价是输出 token 大增(第 2 周 04b 实测平均约 436 倍)',
            '原文"无法区分苹果是水果还是公司""会说太阳从西边升起"对现代大模型已不成立, 已改; 真正仍然存在的问题是幻觉(资料不足时自信地编造)',
            '核采样(top-p)不是"前 50% 的 token", 而是按概率从高到低累加, 只在累计概率达到 p 的那部分里挑(第 1 周 temperature / top-p 笔记), 已改',
        ],
        "replace": [
            (
                "，并添加特殊 token（如 `[CLS]` 表示分类任务）",
                "，并按对话模板加上特殊 token（如千问的 `<|im_start|>`；`[CLS]` 是 BERT 用的）",
            ),
            (
                "（如 `[CLS]` + “吃” + “了” + “吗” + `[SEP]`）",
                "（对话模型会套上对话模板，如 `<|im_start|>user 吃了吗？<|im_end|>`）",
            ),
            (
                "核采样：从概率最高的前 50% token 中随机选择，增加多样性。",
                "核采样（top-p）：把候选按概率从高到低累加，只在累计概率达到 p（如 0.9）的那部分里随机选，增加多样性。",
            ),
            (
                "它无法感知“苹果”是水果还是公司名称，只能根据上下文选择概率最高的 token。",
                "它靠上下文区分“苹果”是水果还是公司，这种区分本身也是从统计规律里学到的。",
            ),
            (
                "+ **缺乏常识推理**：LLM 可能生成逻辑错误的回答（如“太阳从西边升起”），因为它只关注 token 的概率匹配。",
                "+ **会产生幻觉**：缺少资料时可能自信地编造（第 8 周实测：问“青鸾是什么”，模型讲了神话里的神鸟，而它其实是公司的报销系统）。",
            ),
        ],
    },
    {
        "title": "问: 调用外部 API(Function Calling)是不是 Agent 的基础?",
        "folder": AGENT,
        "review": [
            '原文把"ICIO 框架"当成 Function Calling 的实现方式, 不对: ICIO 是写 prompt 的一种结构。真实流程已改写在"技术实现"里, 关键是**模型自己不执行函数**, 只告诉程序该调哪个(大纲第 4 周)',
            "Structured Output 有两种强度: JSON Mode 只保证输出是合法 JSON; Structured Outputs 传入 JSON Schema, 保证字段结构(大纲第 3 周)",
            '2025-2026 年的补充: MCP(Model Context Protocol, 模型上下文协议: 让各种工具用统一接口接入 AI 应用的标准)已成为工具接入的事实标准(大纲第 12 周)。可以记成"Agent = LLM + 工具 + 循环", 再加上状态管理、权限、预算等 Harness(运行时保障)才可靠(大纲第 15 周)',
            '文中 Letta、Composio 等平台名和"300+ API"的数字来自当时的资料, 没有核实',
        ],
        "replace_regex": [
            (
                r"\+ \*\*ICIO 框架\*\*.*?使其能自动选择并执行工具。",
                (
                    "+ **完整的通信流程**（三步握手）：  \n"
                    "    1. 程序在请求里用 `tools` 参数描述可用的函数（名字、用途、参数的 JSON Schema）。  \n"
                    "    2. 模型判断需要调用时，返回 `tool_calls`（要调哪个函数、传什么参数），**模型自己不执行函数**。  \n"
                    "    3. 程序执行函数，把结果作为 `tool` 角色的消息发回，模型再给出最终回答；需要多步时就循环这个过程。\n"
                    "+ **LangChain 工具绑定**：  \n使用 Python 装饰器（`@tool`）把普通函数注册为工具，例如：\n\n"
                    "```python\n@tool\ndef multiply(a: int, b: int) -> int:\n    return a * b\n```\n\n"
                    "然后通过 `llm.bind_tools(tools)` 绑定到模型；框架帮你做了上面第 1、3 步的样板工作。"
                ),
            ),
            (
                r"\+ \*\*实际应用\*\*：通过 ICIO 框架\s*或 LangChain\s*实现 Function Calling，",
                "+ **实际应用**：用 API 的 `tools` 参数或 LangChain 实现 Function Calling，用 MCP 接入现成的工具，",
            ),
        ],
        "replace": [
            (
                "例如要求输出必须包含 `function` 字段和 `parameters` 字典。",
                "API 层面分两种：JSON Mode 只保证是合法 JSON；Structured Outputs 传入 JSON Schema，保证字段结构。",
            ),
        ],
    },
    {
        "title": "问: Context Window 是输入加输出的 token 总数, 还是只算输入?",
        "folder": LLM,
        "review": [
            "结论仍然正确: 上下文窗口 = 输入 + 输出的 token 总数",
            '补充 1: 很多 API 另外还有单独的"最大输出长度", 比上下文窗口小得多; 开启 thinking 时, 思考过程也算输出 token',
            "补充 2: 每条消息还有对话模板的固定开销(千问实测每条 +5 个 token); 多轮对话越聊越贵、越接近上限, 第 2 周的滑动窗口和摘要压缩就是为了解决这个问题",
            "下面例子里的数字(GPT-4 8K / 32K、LLaMA 2K、DeepSeek 64K)是早期版本, 2026 年主流模型普遍 128K 起, 用之前查官方文档",
        ],
        "replace": [
            ("根据知识库中的信息（如 [1][2][7]）：\n\n", ""),
            ("## **知识库中的具体案例**", "## **早期模型的例子（数字已过时）**"),
        ],
        "replace_regex": [(r"\+ 根据知识库[^\n]*\n\n", "")],
    },
    {
        "title": "问: Ollama 适合本地调试, 企业里的大模型一般怎么部署?",
        "folder": DEPLOY,
        "review": [
            "先分清角色: 做 AI 应用开发, 大多数时候直接调用云 API(如百炼), 不自己部署; 需要自建通常是因为数据合规(数据不能出内网)、调用量极大或需要定制模型",
            "主流推理框架(2026): vLLM、SGLang、TensorRT-LLM(NVIDIA); 本地 / 边缘用 llama.cpp 和 Ollama(Ollama 底层就是 llama.cpp, 本机 `ollama ps` 显示的 runner 是 llamacpp)",
            "几个关键词: KV cache(把已经算过的注意力中间结果缓存起来, 生成下一个 token 时不用重算)、continuous batching(连续批处理: 不同用户的请求随到随拼进同一批计算)、PagedAttention(像操作系统分页一样管理 KV cache 的显存)、量化(用更少的位数存模型权重, 如 INT8 / INT4)",
            '原文的"典型行业案例"(如"交易审批从 5 分钟压缩到 10 秒")和部分硬件数字没有出处, 已删除或改成"以厂商规格为准"; 例如"H100 FP16 算力 ≥ 3000 TFLOPS"不准确(H100 稠密 FP16 约 1000 TFLOPS 量级)',
        ],
        "replace": [
            ("，FP16 算力 ≥ 3000 TFLOPS。", f"{H100_NOTE}。"),
            (
                "采用 **RTX 5090 ×8** 集群（性价比高）",
                "小团队 / 实验环境也有用 **RTX 4090 / 5090** 等消费级显卡搭集群的（性价比高，但不是数据中心标准配置）",
            ),
            (
                "| **Triton** | 多模型并发部署，支持异构硬件（GPU/TPU） |",
                "| **SGLang** | 高吞吐推理框架，擅长多轮对话 / 结构化输出等场景的缓存复用 | 高并发在线服务 |\n| **TensorRT-LLM** | NVIDIA 官方的 LLM 推理加速库 | NVIDIA GPU 上追求极致性能 |\n| **Triton** | 多模型并发部署，支持 GPU / CPU |",
            ),
            (
                "| **Transformers** | 灵活性高，生态丰富，但原生推理效率低 | 小规模原型验证、定制化微调 |",
                "| **Transformers** | 灵活性高，生态丰富，但原生推理效率低 | 小规模原型验证、定制化微调 |\n| **Ollama / llama.cpp** | 本地运行，GGUF 量化模型，安装简单 | 个人开发调试、边缘设备 |",
            ),
            (
                "+ 模型量化：将 FP16 模型压缩为 INT8（如 vLLM 的 W4A16 量化）。",
                "+ 模型量化：把 FP16 权重压缩成 INT8 / INT4（如 AWQ、GPTQ；W4A16 指权重 4 位、激活值 16 位）。",
            ),
            (
                "+ 采用液冷散热系统（如 RAKsmart 方案）降低能耗。",
                "+ 采用液冷散热系统降低能耗。",
            ),
        ],
        "replace_regex": [
            (
                r"## \*\*典型行业案例\*\*.*?(?=## \*\*总结\*\*)",
                "## **典型行业案例**\n（原文这里列了金融 / 制造 / 医疗三个案例和成效数字，没有出处，已删除。）\n\n---\n\n",
            )
        ],
    },
    {
        "title": "问: 向量的方向 / 空间分布怎么表示概念关系? Embedding 模型怎么选?",
        "folder": EMB,
        "review": [
            '"king - man + woman ≈ queen"是 word2vec(2013 年的词向量模型)时代的经典现象; 现在的句子级 Embedding 模型不一定保持这么干净的线性关系, 当作直觉理解即可',
            '原文的 5 维例子前后矛盾(先说第 3 维是"男性特征", 又说它是"性别", 数值也对不上), 已重写成一个自洽的 3 维例子。另外**单个维度通常没有可解释的含义**(见"Embedding 的基向量唯一吗"那篇), "某一维表示性别"只是为了讲解的假设',
            '"MIT 团队发现晶体结构"一条没有出处, 已删除',
            f'"如何选择"已按 2026 年的情况和我们的实验更新: 不要凭"维度 / 厂商"感觉选, 在自己的语料上比 hit@k / MRR(第 5 周实验, 方法见"{METRICS_DOC}")',
        ],
        "replace_regex": [
            (
                r"### \*\*“国王”和“女王”向量的具体示例\*\*.*?(?=### \*\*高维空间的几何意义\*\*)",
                (
                    "### **一个自洽的小例子（3 维，纯属假设）**\n"
                    "假设 3 个维度分别表示：皇室、权力、性别（正 = 男，负 = 女）：\n\n"
                    "| 词 | 皇室 | 权力 | 性别 |\n| --- | --- | --- | --- |\n| 国王 | 1.2 | 0.9 | 0.8 |\n| 女王 | 1.1 | 0.8 | -0.7 |\n| 男人 | 0.1 | 0.1 | 0.9 |\n| 女人 | 0.0 | 0.0 | -0.8 |\n\n"
                    "+ 女王 - 国王 = [-0.1, -0.1, -1.5]，女人 - 男人 = [-0.1, -0.1, -1.7]：两个差向量方向几乎一样，主要都在“性别”这一维，这就是“方向表示关系”。\n"
                    "+ 国王 - 男人 + 女人 = [1.2-0.1+0.0, 0.9-0.1+0.0, 0.8-0.9-0.8] = [1.1, 0.8, -0.9]，和女王 [1.1, 0.8, -0.7] 非常接近。\n"
                    "+ 真实模型有几百到几千维，而且单个维度一般说不出含义，规律体现在整个空间的几何关系上。\n\n---\n\n"
                ),
            ),
            (r"\+ \*\*稀疏自编码器（SAE）研究[^\n]*\n", ""),
            (
                r"### 如何选择\n.*?(?=---\n\n✅ 总结一句)",
                (
                    "### 如何选择（2026-12 更新）\n"
                    "1. **语言、模态与任务匹配**\n"
                    "    - 中文 / 多语言：云端如千问 qwen3.7-text-embedding、qwen3-vl-embedding；本地开源如 BGE-M3、nomic-embed-text-v2-moe、embeddinggemma-2。早期的 M3E 等已不是首选。\n"
                    "    - 有图片 / 视频：选多模态 Embedding（如 qwen3-vl-embedding；早期代表是 CLIP）。\n"
                    "2. **输入长度上限**：决定 chunk 能切多长；nomic 只有 512 token，超长会静默截断（第 5 周实测）。\n"
                    "3. **维度与速度**：现在常见 768~2560 维；支持 MRL（套娃表示学习）的模型可以截短维度省存储（第 5 周：1024 维降到 256 维，小语料上 MRR 0.905 → 0.870）。\n"
                    "4. **开源 or 商用 API**：商用省事但要考虑成本和**数据能否发到外部**（合规）；开源可自部署。\n"
                    "5. **最重要：在自己的语料上实测**。准备 20~50 条（问题，正确文档），加入主题相近的干扰文档，比 hit@k / MRR。我们第 5 周的结果：云端 qwen3.7-text-embedding-flash MRR 0.908 > 本地 gemma 0.845 > 本地 nomic 0.820。\n\n"
                ),
            ),
        ],
    },
    {
        "title": "问: 怎么根据余弦相似度 / 欧氏距离判断语义是否相近?",
        "folder": EMB,
        "review": [
            '**原文给的固定阈值(> 0.8 非常相似、< 0.5 差异大)不能直接用, 已删除**: 不同 Embedding 模型的分数分布差别很大, 只能在自己的语料上标定。第 5 周实测(qwen3.7-text-embedding-flash): 完全无关的问题最高也有 0.31~0.34, "我喜欢吃苹果"和"苹果公司股价上涨"有 0.52; 第 7 周的阈值实验里 0.4 和 0.5 都分不干净',
            '"计算余弦相似度必须先 L2 归一化"不准确: 余弦公式本身已经除以了向量长度; 只有想用点积代替余弦(算得更快)时, 才需要先归一化',
            "不同模型之间的分数不能直接比大小, 只能比排序结果",
        ],
        "replace_regex": [
            (
                r"\+ \*\*判断标准\*\*：\n    - \*\*> 0\.8\*\*.*?\n    - \*\*< 0\.5\*\*[^\n]*\n",
                "+ **判断标准**：没有通用阈值，要在自己的语料上标定（见上方复核说明）。\n",
            ),
            (
                r"\+ \*\*判断标准\*\*：\n    - \*\*< 0\.5\*\*.*?\n    - \*\*> 1\.0\*\*[^\n]*\n",
                "+ **判断标准**：同样没有通用阈值；归一化向量上欧氏距离和余弦可以互相换算，排序结果一致。\n",
            ),
        ],
        "replace": [
            (
                "+ **归一化需求**：通常需要先对向量进行L2归一化（单位向量），以消除长度差异的影响。",
                "+ **与点积的关系**：向量先 L2 归一化后，余弦相似度 = 点积，可以用点积算得更快。",
            ),
            (
                "+ **余弦相似度**：必须对向量进行L2归一化（单位向量），否则长度差异会干扰结果。",
                "+ **余弦相似度**：公式本身已经消除了长度的影响；想用点积代替余弦时，才需要先 L2 归一化。",
            ),
        ],
    },
    {
        "title": "问: L2 归一化是什么, 怎么计算?",
        "folder": EMB,
        "review": [
            "原答案准确, 正文未改动",
            "第 5 周实测补充: 百炼云端 Embedding 返回的向量已经归一化(长度的平方在 0.999~1.001), 所以点积直接等于余弦相似度; 用 Chroma 时我们在建 collection 时指定了 cosine 距离",
        ],
    },
    {
        "title": "问: 点之间的相对距离差异和绝对距离是什么?",
        "folder": VDB,
        "review": [
            '"相对距离差异"不是标准术语。这里想讲的现象标准叫法是 distance concentration(距离集中: 维度很高时, 最近点和最远点的距离差不多, 很难区分谁更近), 文中的"比例化差异 / 标准化距离"只是帮助理解的公式',
            "这也是向量检索常用余弦而不是看欧氏距离绝对值的原因之一; 下一篇问答给了更完整的推导",
        ],
    },
    {
        "title": "问: 为什么高维空间里距离差异变小? 向量索引(HNSW / IVF)怎么工作, 和 MySQL 索引有什么不同?",
        "folder": VDB,
        "review": [
            f'注意两个 recall: 这里的 recall@k 指"近似搜索的结果和精确搜索结果的重合度"(衡量索引本身); 评估检索效果时的 Recall@k 指"找回了多少正确资料"(衡量整个检索), 见"{METRICS_DOC}"',
            "原文数学推导第 4 步的公式写乱了, 已改成结论: 距离的相对波动大约随 1/√d 缩小",
            "实测补充: Chroma 默认用 HNSW; 第 7 周 23 条数据时, HNSW 和暴力搜索的 top-5 完全一致——数据量小时近似误差看不出来",
        ],
        "replace_regex": [
            (
                r"4\. 关键点：\*\*平均距离.*?从而难以区分哪个是真正的最近邻。",
                (
                    "4. 关键点：平均距离约随 $ \\sqrt{d} $ 增大，距离的标准差也在增大，但增得更慢；两者相除得到的“相对波动”大约随 $ 1/\\sqrt{d} $ 缩小。  \n"
                    "这意味着：当 d 很大时，最近的点和最远的点距离差不多（距离集中），检索器很难稳定区分哪个才是真正的最近邻。"
                ),
            ),
        ],
        "replace": [("SS D", "SSD")],
    },
    {
        "title": "问: 所有向量的维度和每一维的顺序必须一致吗?",
        "folder": EMB,
        "review": [
            "原答案准确, 正文未改动",
            "第 5 周实测补充: 用 nomic 编码文档、gemma 编码问题(都是 768 维, 不会报错), hit@1 只有 0.02, 等于随机猜; 维度不同(1024 vs 768)直接报错。所以我们的向量库把模型名和维度写进 collection, 用别的模型打开会被拒绝(第 7 周)",
        ],
    },
    {
        "title": "问: Embedding 的基向量唯一吗? 怎么评估一个 Embedding 模型好不好?",
        "folder": EMB,
        "review": [
            "原答案的思路准确; 修正了 recall@k 的公式(原文除以 k, 那其实是 precision@k 的算法)",
            f'评估的实操版本见第 5 周选型实验和"{METRICS_DOC}": 小白起步只需要 hit@k + MRR, 关键是语料里要有干扰文档、问题要分 dev / test',
        ],
        "replace_regex": [
            (
                r"    - \*\*recall\*\*\*\*@\*\*\*\*k\*\*（常见）\n\n```plain.*?```\n",
                (
                    "    - **recall@k**（召回率）：前 k 个结果里找回了多少正确资料 = 找回的正确资料数 / 该问题全部正确资料数；多个问题取平均。"
                    "每个问题只有一个正确答案时，它就等于 hit@k。\n"
                ),
            ),
        ],
    },
]


def split_original() -> list[tuple[str, str]]:
    lines = (WORK / "original.md").read_text(encoding="utf-8").splitlines()
    parts = []
    for i, start in enumerate(QUESTION_LINES):
        end = QUESTION_LINES[i + 1] - 1 if i + 1 < len(QUESTION_LINES) else len(lines)
        question = re.sub(r"<[^>]+>", "", lines[start - 1][2:]).strip()
        parts.append((question, "\n".join(lines[start:end]).strip()))
    return parts


def clean(body: str) -> str:
    body = re.sub(
        r"[（(]\s*(?:见|如|参考)?\s*知识库\s*(?:\[\d+\]\s*(?:和|、|,|，)?\s*)+[^）)]*[）)]",
        "",
        body,
    )
    body = re.sub(r"[，,]\s*(?:见|如)?\s*知识库\s*\[\d+\][^）)\n]*(?=[）)])", "", body)
    body = re.sub(r"[（(]\s*如?知识库 \[\d+\][^）)]*[）)]", "", body)
    return body


def build(spec: dict, question: str, body: str) -> str:
    body = clean(body)
    for pattern, new in spec.get("replace_regex", []):
        body, n = re.subn(pattern, lambda _m, s=new: s, body, flags=re.DOTALL)
        if n < 1:
            raise RuntimeError(f"[{spec['title']}] regex not found: {pattern[:60]}")
    for old, new in spec.get("replace", []):
        if old not in body:
            raise RuntimeError(f"[{spec['title']}] text not found: {old[:60]}")
        body = body.replace(old, new, 1)
    if "知识库 [" in body:
        raise RuntimeError(f"[{spec['title']}] leftover knowledge-base reference")
    review = "\n".join(f"> - {line}" for line in spec["review"])
    header = (
        f"> **原问题**(早期学习理论时记录, 原文保留):  \n> {question}\n>\n"
        f"> **2026-12 复核**: 答案保留原来的详细程度, 改了以下几处:\n>\n{review}\n\n---\n\n"
    )
    return add_glosses(header + body)[0]


def main(dry_run: bool):
    parts = split_original()
    out_dir = WORK / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for i, (spec, (question, body)) in enumerate(zip(QA, parts), start=1):
        markdown = build(spec, question, body)
        (out_dir / f"{i:02d}.md").write_text(
            f"# {spec['title']}\n\n{markdown}", encoding="utf-8"
        )
        docs.append((spec, question, markdown))
        print(
            f"{i:02d} -> {spec['folder']:<24} {spec['title'][:40]} ({len(markdown)} chars)"
        )
    if dry_run:
        return

    yq = Yuque(BOOK_ID, referer=BOOK_URL)
    by_title = {n["title"]: n for n in yq.catalog()}
    agent = by_title.get("Agent 与 MCP(待补充)")
    if agent:
        yq.rename_node(agent["uuid"], AGENT)
    links = []
    for spec, question, markdown in docs:
        existing = next((n for n in yq.catalog() if n["title"] == spec["title"]), None)
        if existing:
            yq.set_markdown(existing["doc_id"], markdown)
            node = existing
        else:
            doc = yq.create_doc(spec["title"], markdown)
            node = next(n for n in yq.catalog() if n.get("doc_id") == doc["id"])
            folder = next(n for n in yq.catalog() if n["title"] == spec["folder"])
            yq.append_child(node["uuid"], folder["uuid"])
        links.append((question, spec, node["url"]))
        print("written", spec["title"])

    index = [
        "早期学习理论时, 我按时间顺序记下的 12 个问题。每个问题现在是一篇单独的文档, 放在对应主题的目录里, 并做了 2026-12 复核(改了什么写在每篇开头)。",
        "",
        '从提问顺序能看出当时的思路: 先想弄懂 token 和 LLM 怎么"思考", 再到 Function Calling / Agent, 然后一路追问 Embedding 的几何意义、向量检索和索引的底层原理。',
        "",
    ]
    for i, (question, spec, url) in enumerate(links, start=1):
        index.append(
            f"{i}. [{spec['title'][3:]}]({BOOK_URL}/{url}) —— 位置: {spec['folder']}  \n   原问题: {question[:120]}{'…' if len(question) > 120 else ''}"
        )
    index_title = "我的提问记录(按时间顺序)"
    existing = next((n for n in yq.catalog() if n["title"] == index_title), None)
    if existing:
        yq.set_markdown(existing["doc_id"], "\n".join(index))
    else:
        doc = yq.create_doc(index_title, "\n".join(index))
        node = next(n for n in yq.catalog() if n.get("doc_id") == doc["id"])
        yq.append_child(
            node["uuid"],
            next(n for n in yq.catalog() if n["title"] == "12 面试准备")["uuid"],
        )
    original = next((n for n in yq.catalog() if n.get("doc_id") == 232958978), None)
    archive = next(n for n in yq.catalog() if n["title"] == "99 归档")
    if original and original.get("parent_uuid") != archive["uuid"]:
        yq.append_child(original["uuid"], archive["uuid"])
        print("original Q&A moved to 99 归档")


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
