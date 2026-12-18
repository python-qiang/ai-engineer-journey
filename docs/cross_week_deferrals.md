# 跨周次分流决策记录（Cross-Week Deferrals）

> **这个文件是什么：** 当我们在某一节做内容边界划分时，会把一些内容"分流"到后续周次。
> 这里记录每一次分流的**前因后果**，供将来规划对应周次时参考。
>
> **怎么用这个文件（重要）：**
> - 开新周/新节前，先查这里有没有"分流到本周"的欠账，确保衔接（承接前面埋的伏笔、不重复、不遗漏）。
> - 但这是**参考，不是照搬清单**。必须结合开课时的最新工业实践重新 review。
>   我们过往的思考很有价值，但也可能过时——不能因为"之前规划过"就跳过独立思考。
> - 分流内容一旦在目标周真正落地，就在这里标记"✅ 已落地"并简述实际怎么做的。

---

## 分流记录

### D1. Week 2 Section 4 → 多个后续周次

**分流时间/地点：** 规划 Week 2 Section 4「Prompt Behavior Control」时。

**背景：** 咨询了 Gemini + ChatGPT 关于 2026 年 Prompt 工程现状。两家都指出：现代 Prompt 相关内容（Reasoning Control、结构化输出、评估、优化、注入防御、Context Engineering）加起来远超一节课的容量。核心原则——**Section 4 只做"纯语言/排版控制模型行为 + 建立实验对比思维"，其余分流**，以保持"先手写理解、再引入框架"的学习理念。

**Section 4 保留：** Zero/Few-shot 对照、Reasoning Control（重点）、传统 CoT 对照实验、纯 prompt 约束、Prompt Cache 排版、Mini Experiment Runner。

**分流出去的内容：**

| 内容 | 分流到 | 为什么在 S4 不做 | 目标周要怎么做 / 达到什么效果 |
|------|--------|----------------|--------------------------|
| Pydantic / JSON Schema / Structured Outputs API / 校验重试 | **第3周** | S4 只让学生**体验**"纯 prompt 控制 JSON 的不确定性"(04c)，故意不给确定性方案 | 第3周开头呼应"还记得 04c 纯 prompt 控制不稳定吗"，用 Pydantic + Structured Outputs API + ValidationError 重试**彻底解决**。形成"S4 尽量让模型听话 → 第3周即使模型不听话系统也不崩"的边界 |
| Tool-use prompting（何时调工具/工具描述） | **第4周** | 工具调用是 Function Calling 的核心，独立成周 | 确认第4周覆盖 tool 描述质量、tool_choice、何时调用等 prompt 层技巧 |
| DSPy / GEPA / MIPRO / Meta-prompting | **第9周+ / 第16周** | 这些是"程序优化"层，必须先有手写 prompt + 手写实验 + 评估基础才有意义。现在直接上会让学生失去"为什么需要框架"的理解 | 第9周框架阶段可引入 DSPy 的 Signature→Module→Metric→Optimizer 思想；GEPA/自动优化留第16周评估之后。用户公司有内部 prompt 优化网站，届时可对照理解其底层 |
| 完整 Evaluation 框架 / LLM-as-Judge / Ragas / 回归测试 / golden dataset | **第16周** | S4 只建立"实验对比意识"(04e Mini Runner，50-100行，非框架)；S5 做"Micro-Eval"(固定用例跑分对比) | 第16周承接 04e 的手写 runner 和 S5 的 micro-eval，引入 Ragas/LLM-as-Judge/CI/回归测试/版本管理。让学生经历过"手写实验的局限"后，才理解自动化评估框架的价值 |
| Prompt Injection 深入 / instruction hierarchy / untrusted content 隔离 | **第12周 / 第15周** | S4 只做"纯 prompt 末尾加防御句"体验基础概念 | 第12周 Agent+MCP 做 instruction hierarchy、trust boundary；第15周 Harness 做输入/输出护栏、注入检测的工程实现 |
| Verification / self-check 深化 | **第15周** | S4 (04b) 只做 verification 的**基础概念**(prompt 里加"回答前先验证") | 第15周 Harness 承接 self-correction 循环(生成→执行→报错→反馈→重试)。**D2 后调整**: 它属于第15周"基础可靠性练习", 按时间取舍, 不影响最低验收; 第15周优先保证 checkpoint / 人工审批 / 预算停止 / 最小隔离实验 |
| Context Engineering 系统化 | **第13周** | Section 3 已手写(滑动窗口/摘要/动态prompt/token预算/memory)，属于 context engineering 雏形 | 第13周 LangGraph State 把手写的 context 管理系统化(State/Node/持久化)，呼应 Section 3 |
| KV-Cache 内部原理(K/V tensor / PagedAttention / cache eviction) | **不进入应用主线** | S4 只做应用层的"cache-friendly 排版"(观测 cached_tokens)，不碰 Transformer 内部 | 如未来想深入，属于 LLM Serving/Infra 方向，不在 AI 应用工程主线 |

**衔接检查清单（到对应周开始前逐一确认）：**
- [x] 第3周：是否呼应 04c、用 API+Pydantic 解决纯 prompt 的不确定性（2026-12-09 已落地：第 3 周全程复用 04c 的 18 条评论和分层判分，见 week03 notes）
- [x] 第4周：是否覆盖 tool prompting（2026-12-09 已落地：01a 测 tool_choice 是否被执行、强制调用会编参数；02a 对比 4 版工具描述，统计选错 / over-calling / under-calling，含信息不全和无需工具的题；05a 继续做描述优化）
- [x] 第9周：是否引入 DSPy 思想（2026-12-09 已落地：05b 用 Signature / Module / Metric / Optimizer 重做第 2 周的意图分类，对比手挑示例、随机示例和 BootstrapFewShot；MIPRO / GEPA 仍留第 16 周）
- [x] 第12周：是否做 instruction hierarchy / 注入防御（2026-12-10 已落地：12e 复现工具描述投毒、代码注释注入、图片注入；防护对比 prompt 层级规则 + spotlighting 和确定性手段（allowlist、描述扫描、描述固定、人工审批）。prompt 防护对描述投毒的效果取决于模型和思考配置（关思考的 kimi 3/3 中招，开思考 0/3），不能单独依赖；护栏工程仍留第 15 周）
- [x] 第13周：是否呼应 Section 3 的 context 管理（2026-12-11 已落地：13d 把滑动窗口、摘要压缩（复用 03b 模板）做成图里的 compact 节点，再加"硬切 + 原文存进 Store + recall 检索"；10 轮对话里 window 丢掉用户约束、summary 丢精确名单（4 次错 2 次）、archive 全对）
- [x] 第13周：Plan-and-Execute（先规划再执行）用 LangGraph 实现，和第 12 周的 ReAct 对比（2026-12-11 已落地：13e 的 plan → execute（ReAct 子图）→ replan → synthesize；8 道多步题上两者都全对，P&E token 2.8 倍；去掉 get_impact 后 ReAct 仍全对、P&E 8/10，错误都来自计划本身）
- [x] 第15周：是否承接 04b 的 verification 做 self-correction（2026-12-14 已落地：15e 用 14e 的检查触发针对性反馈，对比每次都"再检查一遍"；弱模型上针对性反馈修好全部编名字的错，笼统检查还能补漏查但 token 3 倍，强模型上都没收益）
- [x] 第16周：是否承接 04e/S5 的 runner，引入完整评估 + 回收 DSPy/GEPA（2026-12-14 已落地：04e 的 runner 演进成 `eval.py`（缓存、dev / test、区间、配对比较、回归门槛）；完整评估覆盖评估集、统计、LLM 裁判校准、Ragas、Agent 轨迹与安全、审核 Agent；GEPA 优化产品 system prompt，test 上和人手改的版本分不开，它会把评分器的反馈写进 prompt）

---

### D2. 确定最终产品（北极星），20 周大纲改为产品驱动

**决策时间/地点：** 2026-12，Week 2 Section 4（04b Part 2 开始前）。触发点是对照外部课程大纲。

**参考来源：** 黑马程序员「AI大模型开发」课程，V6.5 版本，官方页面 https://ai.itheima.com/#navkcdg（课程大纲及学习安排【详细版】），访问日期 2026-12-02。原文属第三方版权内容，不放进仓库，只在本地留存参考（`devenv_temp/references/`，已 gitignore）；本条只记录我们自己的对比结论。

**背景：**
- 对照发现我们大纲最大的缺口是**没有定义最终产品**：第 19 周只写"将前 18 周的组件整合为一个完整产品"，各周是"学一项技术"，最后只能拼组件。
- 黑马 V6.5 新增 Agentic Workflow / Agent Loop / Agent Harness / Skills / Multi-Agent / Vibe Coding，其中 Skills、Multi-Agent、完整 Harness 是我们大纲没覆盖的。
- 和 ChatGPT 讨论三轮后收敛。最初提议是完整的"AI 研发交付助手"（需求 → 改代码 → 测试 → PR），但这条链路正是 Claude Code / Codex / Kiro 的主战场，业余时间做出来容易变成玩具版，作品集里不占优势，所以收窄。

**决定：**
- 产品：**AI Codebase Intelligence & Change Impact Copilot**（AI 代码库理解与变更影响分析助手），服务研发团队
- 必做：RAG 知识问答、代码库理解、影响分析、实施计划、证据引用；可选：Patch → 测试 → PR
- 产品特色：重要结论附代码/文档证据和可信程度，证据不足时标注"需要验证"
- 架构原则：Single-Agent 优先，Multi-Agent 由第 13 周实验决定（和 04b"用数据决定要不要开 thinking"同一思路）
- Harness 不再只在第 15 周出现：早期手写的 Session、上下文管理、token 预算、reasoning router、tool dispatcher、Agent Loop 都是 **Harness Primitives**（Harness 原语，不夸大为完整 Harness），第 15 周整合成 Runtime，第 17-19 周用于产品
- 最终目标：求职作品集优先，同时把 Agent / Harness 学深；不按收费产品来做

**各周调整（只定方向和验收要点，不写详细课件）：**

| 周 | 调整 | 为什么 |
|----|------|-------|
| 大纲开头 | 新增北极星、课程主线 Build → Orchestrate → Harness → Evaluate → Deliver、路线图 | 让每周都朝同一个产品推进 |
| 第 6 周 | 代码感知分块（AST / 函数 / 类级切分 + 符号元数据） | 产品要理解代码，原大纲只有文档分块。解决"代码在哪里、做什么" |
| 第 10 周 | 结构化代码关系检索（调用图、依赖图），补充而不替代 Hybrid Search / Rerank | 解决"改这里会影响哪里"，是影响分析的基础 |
| 第 12 周 | Agent Skills（SKILL.md、按需加载、和 Tool / MCP / Workflow / Agent 的分层） | 黑马新增且业界常用；用户日常用 Kiro skills，有现成对照 |
| 第 13 周 | Multi-Agent 模式 + A/B/C 三方案对比实验 | 掌握多 Agent，但不预设产品必须用 |
| 第 15 周 | 标题改为 Agent Harness Engineering，补 State / Tools 权限 / Safety / Resource 预算 | 原内容（自纠错、Guardrails、熔断）只覆盖 Reliability，不足以支撑真实 Runtime |
| 第 16 周 | 产品级评估（证据准确率、影响范围召回率、编造率等 5 项） | 只评估单项技术证明不了产品可用 |
| 第 17-20 周 | 周目标和验收都围绕产品；第 19 周验收从"公网可访问"提升为产品能力闭环 | 原内容是通用全栈练习，没有业务闭环 |

**明确不做：**
- 第 3-11 周不推倒重来，除第 6、10 周外保持原样
- 不新建产品定义文档（北极星放大纲开头，决策放本条 D2，避免多处同步）
- 不把 ML / DL / 微调 / 蒸馏放进主线（对应算法岗方向，不是本课程目标）
- A2A 只作拓展阅读
- 不在价值主张里写未经验证的数字（如"效率提升 30%"），只用评估集数据
- ChatGPT 引用但无法核实的说法（某篇 Anthropic 文章的"单 Agent 快 2 倍"）不作为决策依据

**暂缓决定：**
- 产品评估用哪个目标代码库（需要有已知答案的中等规模开源项目）：第 8 周或第 16 周开课时选
- 是否最终采用 Multi-Agent：第 13 周实验后决定 → **已定（2026-12-11，13f + 13g）**：默认 Single Agent + 强工具 + 确定性校验，主 Agent 可以按需派生子 Agent（动态编排）；写代码时加一轮评审（只读 reviewer，出于权限隔离）。不采用固定的 Orchestrator / Verifier 拓扑。依据见 week13 notes §6-§7

**范围控制（来自 5811feb 的外部 review，ed2edd9 之后已同步进主大纲 Week 10 / 15 / 19，开课时再细化）：**
- 第 10 周：静态调用图（如 Python `ast`）推断不了动态属性访问、反射、运行时依赖注入、动态分派、monkey patching。实践时把调用关系分成"静态分析能确认的 / 只能推测的 / 无法解析的动态调用"三类。这也是产品特色的一部分：不确定的关系不能伪装成确定的影响路径
- 第 15 周：每周 15-20 小时装不下完整的生产级 Runtime。最低验收只要求：一个中断任务能从 checkpoint 恢复、一个高风险工具需要人工批准、超出步数或 token 预算时安全停止、一个最小的隔离执行实验（理解沙箱边界即可，不做完整的容器级沙箱）。通用事件溯源系统不作为硬性任务
- 第 19 周：验收拆成两档。核心必做：产品能力闭环、Docker 部署、基本性能数据、完整 Demo。可选增强：Redis 缓存、完整 CI/CD、自动 Patch → 测试 → PR。标题从「系统联调与商业级打磨」改为「产品集成与作品集打磨」，和 D2 "作品集优先、不按收费产品来做"对齐

**衔接检查清单（到对应周开始前逐一确认）：**
- [ ] 第 6 周：是否做了代码按 AST / 函数 / 类切分，chunk 带文件路径、符号名、行号
- [ ] 第 8 周：是否选定产品评估用的目标代码库（或推迟到第 16 周）
- [x] 第 10 周：是否做了调用图 / 依赖图检索，并和纯语义检索对比；调用关系是否分了"确认 / 推测 / 无法解析"三类（10f：`framework/callgraph.py`，httpx 源码 687 条边分三类；语义检索召回调用者 18/52，入口找对后图能补全；已落地，见 week10 notes §6）
- [ ] 第 12 周：是否写出可被 Agent 发现和加载的 Skill，并有全量 vs 按需加载的 token 对比
- [ ] 第 13 周：是否有 A/B/C 对比表，并定下产品架构
- [ ] 第 15 周：是否把前面的 Harness Primitives 整合成 Runtime（checkpoint 恢复、人工审批、预算停止、最小隔离执行实验），且没有扩成完整生产级沙箱
- [ ] 第 16 周：是否有覆盖 5 项的产品级评估集
- [ ] 第 17-20 周：是否每周产出都服务于同一个产品；第 19 周是否按"核心必做 / 可选增强"两档验收，标题是否已改为「产品集成与作品集打磨」
  - 第 17 周（2026-12-15）：全部围绕北极星产品后端（仓库索引、影响分析任务、审批、鉴权、部署、MCP 接口），未偏离
  - 第 18 周（2026-12-15）：产品抽取到 `apps/codebase-intel` + 前端 `apps/web`（证据报告、审批、diff 影响分析、反馈），未偏离；图片 / 语音输入见 D4

---

### D3. 团队 Month 1 任务：临时跳到第 5-8 周（RAG），暂停 Week 2 Section 4

**决策时间/地点：** 2026-12-03，Week 2 Section 4（04b Part 2 刚完成 5.5 步的任务描述，尚未写代码）。

**背景：**
- 团队从 2026-12-01 起做 Month 1「Applied AI Technology Learning」：5 个专题小组各自学习再分享，第 4 周做 45-60 分钟技术分享，交付物是可运行 Demo + 技术总结。
- 用户在第 02 组 RAG（组长是庞兴）。组内的"Embedding / Vector DB"分工只是**学习侧重点**，不是开发分工；这是一个学习任务，本意是每个人都掌握全链条，只是因时间紧采用分工学习再分享。所以按**一个人从头到尾走完整条 RAG 链**来做。
- 用户只有晚上的时间，原计划的第 2 周练习和团队任务无法并行，所以自己的练习全部暂停。
- 团队要求的技术点和大纲第 5-8 周基本重合（Embedding 选型、文档解析、切分、向量库、检索、RAG Pipeline），只是被压缩到约 4 周。
- 团队 Demo 代码放在用户自己的仓库（团队暂时没有公共仓库）。

**决定：**
- 暂停 Week 2 Section 4 和 5。**续做位置：** 04a ✅、04b Part 1 ✅；04b Part 2 停在"5.5 判分 + 结构化记录"之前（先写 `judge`，再重跑 M1/M2，注意 Monty Hall 题措辞已改，旧结果作废）；04c-04e、Section 5 未开始。
- 团队 Demo 直接在 `week05_embedding` - `week08_naive_rag` 里按原任务文件规则做（用户写代码，教练给脚手架 + review），做完基础版后回头走自己的计划时，这几周只补深度部分。
- 向量库先选**能最快跑通整条链**的（不增加部署负担）；组长倾向 MongoDB Vector Search，他的分享会覆盖这部分，用户的实现把向量库藏在一层薄接口后面，便于以后替换。

**团队技术点 ↔ 大纲对应：**

| 团队要求 | 大纲位置 | 差距/调整 |
|---|---|---|
| RAG Fundamentals | 第 8 周 §1 | 概念，提前读 |
| Embedding Model 选型 | 第 5 周 §1、§3 | 选型方法改为**用检索指标在自己的语料上比**（见第 5 周对齐块） |
| 向量检索 / 相似度 / Top-K | 第 5 周 §2、§4；第 7 周 §2 | 无 |
| PDF / Word 解析 | 第 6 周 §1 | 无 |
| **Excel 解析** | 大纲没有 | 第 6 周补一项 |
| 切分（size / overlap / 策略） | 第 6 周 §2、§3 | 无 |
| Metadata 过滤 | 第 6 周 §4；第 7 周 §2 | 无 |
| Vector DB（MongoDB / Qdrant） | 第 7 周（大纲原用 ChromaDB） | 先用最容易跑通的，MongoDB 跟组长分享学 |
| RAG Pipeline、检索结果交给 LLM | 第 8 周 §1 | 无 |
| 分享里的"遇到的问题和解决方案" | 第 8 周 §2 失败案例集 | 直接作为分享素材 |

**本月明确不做（仍按原计划留在后面）：** Hybrid Search / Rerank / Query Rewrite（第 10 周）、LangChain 重构（第 9 周）、ANN 索引原理深入（第 7 周只了解）、代码 AST 切分与目标代码库选择（D2，第 6、8 周的北极星块）、完整评估框架（第 16 周）。

**注意：** 团队最终项目是 HR AI Assistant，HR 文档可能含个人信息。学习阶段只用公开或自造的样例文档，不把真实 HR 文档发到外部 API；真正上项目时，Embedding 用云端还是本地要先确认合规。

**衔接检查清单：**
- [x] 第 5 周：选型是否用了检索指标（hit@k / MRR）而不只是句子对相似度；本地 Ollama 是否已 pull 了 embedding 模型（05c 已用 hit@k / MRR；本地已有 nomic 和 gemma）
- [x] 第 6 周：是否补了 Excel 解析（06a：每行保留列名）
- [x] 第 7 周：向量库是否放在一层接口后面；是否了解 MongoDB Vector Search 的用法（来自组长分享）（`framework/vector_store.py` 的 VectorStore 接口；MongoDB 要点记在 week07 notes §3，未实测）
- [x] 第 8 周：失败案例集是否整理成分享素材；Month 1 的 Demo 和技术方案是否交付（`week08_naive_rag/docs/failure_cases.md`、`rag_demo.py`；分享材料现在整理在 `docs/knowledge_system_handbook.md`）
- [ ] 回到 Week 2：从 04b Part 2 的 `judge` 续做，先重跑 M1/M2

**外部线索筛选（2026-12-03）：** 把个人收藏的 9 篇 RAG 相关摘要（视频/文章，只留本地参考 `devenv_temp/references/quick_notes/`，不入库）筛了一遍。

- **已吸收，作为待验证项补进第 5、6、8 周的对齐块：** query 与文档必须同模型编码、PDF 解析链路（分流、版面还原、表格整块、元数据）、父子分块、失败归因、多文档冲突案例、检索与生成分开评估。
- **暂不做，留在后面：** 双路召回 / Rerank / Query 改写 / 标签加权（第 10 周）；GraphRAG 多跳（第 10 周）；Self-RAG、偏好优化、小模型微调（超出本课程主线）；RAG 安全（第 12/15 周，与 D1 一致）；LLM Wiki 与 Ontology（只了解概念，分享时可用一页对比）。
- **来源可靠性提醒：** 多为对别人内容的 AI 摘要。其中的数字（如"一半以上问题出在解析""召回率提升 X%"）没有实验依据；有一处术语疑似转写错误（把 Agentic RAG 写成了 "Organic RAG"）；关于"RAG 是否过时"，两篇材料说法相反（一篇说被 LLM Wiki 取代，一篇说三者互补），没有证据支持"过时"。所以只当线索，用自己的实验验证后再写进结论。

**高级 RAG 技术放到第 9-10 周（2026-12-03 决定：先做基础，高级的放后面）。** 到时按第 8 周的失败归因来选技术，不要提前整块学（**已落地 2026-12-10**：第 10 周 10b-10e 逐项实测，Rerank 收益最大、Hybrid 和改写在 rerank 之后没有收益、GraphRAG 只做了调用图版本，见 week10 notes §5.8）：

| 失败现象 | 对症的技术 |
|---|---|
| 用户问法和文档措辞不一致，搜不到 | 查询扩展 / 多查询 |
| 专有名词、编号、条款号搜不到 | Hybrid（BM25 + 向量） |
| 正确内容在 Top-K 里但排得靠后 | Rerank（重排） |
| 答案跨多个块 | 父子分块 / 多查询 |
| 表格被切断、有页眉页脚噪声 | 先修解析，不是检索问题 |
| 答案要沿关系链推出 | GraphRAG |

对照参考：本地的 `advanced-rag-techniques` 仓库（Udemy 课程代码，只有查询扩展 / 重排 / DPR）。它的模型全是英文，需换成支持中文的；没有评估、没有 hybrid；没有 LICENSE，**不复制代码**；DPR 不建议花时间。

**材料索引：** 所有外部材料的状态（已吸收 / 暂缓 / 未读）记在本地 `devenv_temp/references/INDEX.md`（不入库）。开新周前先查该周有没有未读材料。

---

### D4. 第 18 周 §5 多模态交互：图片和语音输入不做（2026-12-15）

- **背景：** 原大纲第 18 周 §5 是通用聊天应用的多模态（上传图片调视觉模型、语音输入）。北极星产品是代码库助手，用户输入是问题和代码改动。
- **决定：** §5 改成"上传 diff / patch 文件做变更影响分析"，文件上传、拖拽、大小和类型校验照样练到。
- **分流：**

| 内容 | 去向 | 理由 |
|---|---|---|
| 上传图片 → 视觉模型 | 不做（第 11 周 11a / 11d 已做过图片理解和图片注入） | 和产品关系不大 |
| 语音输入 | 不做（第 11 周 11b / 11c 已做过语音识别和语音问答） | 和产品关系不大；Chrome 的 Web Speech API 会把音频发到外部服务，公司环境不合适 |
| 报错截图转成问题 | 第 19 周复审（2026-12-15）评估后不做 | 产品的输入是问题和 diff；截图里的报错文字用户复制粘贴更准，OCR 会认错字（06a 实测）；第 11 周已练过图片理解 |

<!-- 后续每次分流，在下面追加 D5、D6... 保持同样的结构：背景/决定(或保留)/调整(或分流)表/衔接清单 -->
