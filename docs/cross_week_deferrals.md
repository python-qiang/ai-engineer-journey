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
- [ ] 第3周：是否呼应 04c、用 API+Pydantic 解决纯 prompt 的不确定性
- [ ] 第4周：是否覆盖 tool prompting
- [ ] 第9周：是否引入 DSPy 思想
- [ ] 第12周：是否做 instruction hierarchy / 注入防御
- [ ] 第13周：是否呼应 Section 3 的 context 管理
- [ ] 第15周：是否承接 04b 的 verification 做 self-correction（D2 后为可选练习，排在最低验收之后）
- [ ] 第16周：是否承接 04e/S5 的 runner，引入完整评估 + 回收 DSPy/GEPA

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
- 是否最终采用 Multi-Agent：第 13 周实验后决定

**范围控制（来自 5811feb 的外部 review，ed2edd9 之后已同步进主大纲 Week 10 / 15 / 19，开课时再细化）：**
- 第 10 周：静态调用图（如 Python `ast`）推断不了动态属性访问、反射、运行时依赖注入、动态分派、monkey patching。实践时把调用关系分成"静态分析能确认的 / 只能推测的 / 无法解析的动态调用"三类。这也是产品特色的一部分：不确定的关系不能伪装成确定的影响路径
- 第 15 周：每周 15-20 小时装不下完整的生产级 Runtime。最低验收只要求：一个中断任务能从 checkpoint 恢复、一个高风险工具需要人工批准、超出步数或 token 预算时安全停止、一个最小的隔离执行实验（理解沙箱边界即可，不做完整的容器级沙箱）。通用事件溯源系统不作为硬性任务
- 第 19 周：验收拆成两档。核心必做：产品能力闭环、Docker 部署、基本性能数据、完整 Demo。可选增强：Redis 缓存、完整 CI/CD、自动 Patch → 测试 → PR。标题从「系统联调与商业级打磨」改为「产品集成与作品集打磨」，和 D2 "作品集优先、不按收费产品来做"对齐

**衔接检查清单（到对应周开始前逐一确认）：**
- [ ] 第 6 周：是否做了代码按 AST / 函数 / 类切分，chunk 带文件路径、符号名、行号
- [ ] 第 8 周：是否选定产品评估用的目标代码库（或推迟到第 16 周）
- [ ] 第 10 周：是否做了调用图 / 依赖图检索，并和纯语义检索对比；调用关系是否分了"确认 / 推测 / 无法解析"三类
- [ ] 第 12 周：是否写出可被 Agent 发现和加载的 Skill，并有全量 vs 按需加载的 token 对比
- [ ] 第 13 周：是否有 A/B/C 对比表，并定下产品架构
- [ ] 第 15 周：是否把前面的 Harness Primitives 整合成 Runtime（checkpoint 恢复、人工审批、预算停止、最小隔离执行实验），且没有扩成完整生产级沙箱
- [ ] 第 16 周：是否有覆盖 5 项的产品级评估集
- [ ] 第 17-20 周：是否每周产出都服务于同一个产品；第 19 周是否按"核心必做 / 可选增强"两档验收，标题是否已改为「产品集成与作品集打磨」

---

<!-- 后续每次分流，在下面追加 D3、D4... 保持同样的结构：背景/决定(或保留)/调整(或分流)表/衔接清单 -->
