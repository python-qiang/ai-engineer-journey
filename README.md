# AI Engineer Journey

20 周从软件开发工程师转型 AI 应用工程师的实战学习项目。

## 学习路线

| 阶段 | 周数 | 主题 | 状态 |
|------|------|------|------|
| 一 | 1-4 | 底层原语、成本与本地化 | ✅ |
| 二 | 5-8 | 手搓 RAG 与 Embedding 选型 | ✅ |
| 三 | 9-12 | 框架、进阶 RAG、多模态与 MCP | ✅ |
| 四 | 13-16 | 编排、可观测性与 Harness | ✅ |
| 五 | 17-20 | 全栈整合与业务交付 | ✅ |

## 技术栈

- **语言**: Python / JavaScript
- **本地模型**: Ollama (qwen3:4b, qwen2.5:1.5b)
- **云端 API**: 阿里云百炼、火山方舟、超算互联网 SCNet (都是 OpenAI 兼容格式, 差异见 week12 notes §9)
- **框架**: LangChain 1.5 (langchain-core / -openai / -ollama / -chroma), DSPy 3.5
- **检索**: Chroma, rank-bm25 + jieba (BM25 关键词检索)
- **Agent / 工具协议**: LangChain create_agent, MCP Python SDK 1.30 (FastMCP), langchain-mcp-adapters
- **编排**: LangGraph 1.3 (langgraph-checkpoint-sqlite)
- **可观测性**: OpenTelemetry SDK + OpenInference, Phoenix(本机), LangSmith
- **评估**: Ragas 0.4, agentevals / openevals, DSPy GEPA
- **后端**: FastAPI 0.168 (原生 SSE), uvicorn
- **前端**: Next.js 16 (App Router, BFF), TypeScript 5.9, openapi-typescript, react-markdown, Vitest, Playwright

## 项目结构

```
ai-engineer-journey/
├── docs/                          # 学习大纲与参考文档
│   ├── AI_Engineer_20周实战大纲.md  # 20 周大纲(开头含最终产品北极星)
│   ├── cross_week_deferrals.md    # 跨周次分流与方向决策记录
│   ├── progress.md                # 进度与续做位置: 做到哪、下一步、待定事项
│   ├── knowledge_system_handbook.md  # 知识库与记忆系统选型手册: 每个技术点怎么选、依据、实测数据; 附录是分享议程和 Demo
│   └── self_study_guide.md        # 自学续航指南: 换电脑 / 换 AI 助手后怎么继续
├── apps/backend/          # 北极星产品后端(第 18 周 18-0 从各周目录抽出, 不 import 周目录): changewitness/(domain / agent / runtime / api), evals/(评估集、评分器、门槛), tests/(pytest), deploy/
├── apps/web/                      # 北极星产品前端(Next.js 16 App Router + BFF, 第 18 周; 登录、CSP、Dockerfile 第 19 周)
├── apps/compose.yaml              # 第 19 周 19c: docker compose 一条命令起前后端(.env.example 写模型配置)
├── deploy/                      # 第 17 周 17f 的 Dockerfile 和 requirements.txt(学习记录; 产品的在 apps/backend/deploy/)
├── tools/yuque/                   # 维护语雀个人知识库的脚本(接口说明见其 README)
├── tools/phoenix/                 # 本机 Phoenix trace 界面(单独的 pipenv 环境, 见其 README)
├── tools/provider_probe.py        # 多平台 OpenAI 兼容性探测(思考开关 / JSON / tool_choice / 流式 tool_calls 等)
├── src/
│   ├── framework/                 # 共享模块: 配置、chat、embeddings、parsing、chunking、vector_store、hybrid、rerank、query_rewrite、callgraph、vision、audio、text_metrics、rag、experiment、prompts、structured、tools、agent、lc、providers、skills、tracing、otel、caching、harness、sandbox、guards、resilience、eval_stats 等
│   ├── prompts/                   # Prompt 模板库(Jinja2, <类别>/<名字>.v<版本>.j2)
│   ├── week01_api_basics/         # HTTP调用、Token计算、SSE流式、Ollama、参数调优
│   │   └── docs/                  # Week 1 学习笔记
│   ├── week02_prompt/             # Prompt工程与对话管理
│   │   └── docs/                  # Week 2 学习笔记
│   ├── week03_structured_output/  # Pydantic、JSON Schema、JSON Mode、Structured Outputs、校验重试
│   ├── week04_function_calling/   # 手写 Function Calling: 工具调度器、Agent 循环 (office_tools / general_tools 为假数据工具)
│   ├── week05_embedding/          # 向量与语义搜索 (data/ 为自造语料)
│   ├── week06_chunking/           # 文档解析与分块 (data/ 为虚构公司样例文档)
│   ├── week07_vector_db/          # Chroma 向量库
│   ├── week08_naive_rag/          # Naive RAG、失败案例集、rag_demo.py
│   ├── week09_langchain/          # LangChain 1.x: LCEL、模板与结构化输出、LCEL 版 RAG、对话历史、框架边界、DSPy 入门
│   ├── week10_advanced_rag/       # Advanced RAG: httpx 语料与 56 题评测集(corpus.py), Hybrid(10b) / Rerank(10c) / Query Rewrite(10d) / Pipeline 与评估(10e) / 调用图(10f)
│   ├── week11_multimodal/         # 多模态: media.py 生成测试图片(data/images/), 图片理解(11a) / 语音识别(11b) / 语音问答(11c) / 多模态 RAG(11d, data/report/)
│   ├── week12_agent_mcp/          # Agent 与 MCP: codebase_tools.py(httpx 代码库工具) + adapters.py(ToolRegistry / LangChain 包装), create_agent(12a) / 手写 MCP 协议(12b, mini_server.py) / 代码库 MCP Server(12c, codebase_server.py) / Agent + 两个 MCP Server + 人工审批(12d) / MCP 安全: 投毒与注入(12e, evil_server.py) / Agent Skills(12f, skills/) / 工具路由(12g, tool_pool.py)
│   ├── week13_langgraph/          # LangGraph: react_graph.py(手写 ReAct 图), 00 search_docs 换 LLM 重排 / 状态图基础与模型选型(13a) / 分支、并行、节点策略与 Router 工作流(13b) / Checkpoint、审批与时间回溯(13c) / 记忆与上下文压缩策略(13d) / 子图与 Plan-and-Execute vs ReAct(13e, hard_tasks.py) / Multi-Agent A/B/C(13f) / 固定 fan-out vs 动态派生子 Agent、coder + reviewer 与产品架构结论(13g, coding_sandbox.py)
│   ├── week14_observability/      # 可观测性: 手写 tracer(14a, framework/tracing.py) / OpenTelemetry + Phoenix(14b, framework/otel.py) / 用 trace 自动归因失败(14c) / 成本延迟指标、告警与缓存(14d, framework/caching.py) / 在线评估与回归用例(14e, trace_checks.py) / LangSmith 补做(14f)
│   ├── week15_harness/            # Agent Harness: Runtime 骨架(15a, framework/harness.py: 状态机、事件日志、kill -9 恢复、取消、幂等键) / 预算与死循环检测(15b) / 隔离执行(15c, framework/sandbox.py: 进程级 vs Docker、攻击测试表) / 护栏(15d, framework/guards.py: 注入检测、密钥脱敏) / 自纠错(15e) / 容错与降级(15f, framework/resilience.py)
│   ├── week16_evaluation/         # 自动化评估: 产品评估集(eval_set.py, data/product_eval.json 121 题) + 确定性评分器(graders.py) + 被测产品 v1(product.py)(16a) / 统计: 重复运行、bootstrap、配对比较、pass^k(16b, framework/eval_stats.py) / LLM 裁判校准(16c) / Ragas(16d) / 轨迹与注入安全评估(16e) / 审核 Agent 评估(16f) / eval.py 一键评估 + test_eval_gate.py 回归门槛 + GEPA(16g)
│   ├── week17_backend/            # 产品后端: service/(core 领域 + 应用、api HTTP 适配、main 组装根), FastAPI 基础与事件循环阻塞(17a) / 仓库导入与索引(17b, service/repos.py + repo_eval.py) / 长任务 + SSE(17c, service/tasks.py) / WebSocket 与人工审批(17d, service/actions.py) / 鉴权限流与越权测试(17e, service/security.py) / 恢复、优雅关闭、压测与 Docker(17f, deploy/) / MCP 接口(17g, service/mcp_surface.py)
│   ├── week18_frontend/           # 前端: 18x_*.md 任务说明 + 实验脚本(stack.py 起真进程, Playwright 量), 产品抽取与行为对比(18-0)
│   ├── week19_integration/        # 产品集成: 19x_*.md 任务说明 + 实验脚本, 登录与按用户身份(19a) / CSP 与安全响应头(19b) / compose 部署与通用模型配置(19c) / 性能与成本基线(19d) / 产品验收与 OTel(19e) / PR 影响报告与覆盖率标准答案(19f) / GitHub Action 与独立仓库(19g) / CI(19h) / 作品集与 Demo(19i)
│   ├── ...
│   └── week20_career/             # 工作中的真实项目(细节在私有仓库)、求职材料与面试准备、20 周总结
├── .envrc                         # direnv 自动加载环境
└── .nvmrc                         # Node.js 版本锁定
```

## 快速开始

```bash
# 环境要求: Python 3.13+, Node.js 22+, Ollama

# 1. 克隆
git clone https://github.com/python-qiang/ai-engineer-journey.git
cd ai-engineer-journey

# 2. 配置环境变量 (direnv 自动加载 .env.dev)
cp .env.dev.example .env.dev
#    编辑 .env.dev, 至少填写:
#    API_HOST=你的百炼业务空间专属域名 (控制台 API Key 页面的 API Host, 如 https://llm-xxx.cn-beijing.maas.aliyuncs.com)
#    BEIJING_API_KEY=你的百炼 API Key
echo 'source_env .env.dev' > .envrc
direnv allow

# 3. Python 依赖 (pipenv, 虚拟环境建在项目内 .venv, 与 .env.dev 中的 VIRTUAL_ENV 一致)
PIPENV_VENV_IN_PROJECT=1 pipenv install

# 4. Ollama (本地免费模型)
ollama pull qwen3:4b
ollama pull qwen2.5:1.5b

# 5. 运行第一个脚本
python src/week01_api_basics/01a_http_call.py
```

## 学习理念

- **先手写底层，再用框架** — 理解本质后才引入 LangChain (第9周)
- **痛点驱动** — 先体验问题，再学解决方案
- **每个文件都有学习边界** — 明确"需要掌握"和"暂不关心"
- **大纲是活的** — 随学习深入持续更新优化

## 当前进度

- [x] Week 1 Section 1: HTTP API 调用 (Python + JS)
- [x] Week 1 Section 2: Token 计算与成本估算
- [x] Week 1 Section 3: SSE 流式传输
- [x] Week 1 Section 4: Ollama 本地部署
- [x] Week 1 Section 5: 参数调优实验 (temperature, top_p, penalty, stop)
- [x] Week 2 Section 1: 消息角色体系 (system prompt, few-shot, 越狱测试)
- [x] Week 2 Section 2: 多轮对话实现 (CLI, token追踪, session管理)
- [x] Week 2 Section 3: 上下文窗口管理策略 (滑动窗口, 摘要压缩, 动态prompt+token预算)
- [x] Week 2 Section 4: Prompt Behavior Control (04a 少样本, 04b 推理控制与路由, 04c 纯 prompt JSON, 04d Prompt Cache, 04e 实验 runner)
- [x] Week 2 Section 5: Prompt as Code (05a Jinja2 模板, 05b 模板库 + parity/snapshot 测试 + Micro-Eval)
- [x] Week 3: 结构化输出与数据校验 (01a Pydantic, 02a JSON Schema, 03a JSON Mode, 04a Structured Outputs, 05a 校验重试)
- [x] Week 4: 手写 Function Calling (01a 通信流程与 tool_choice, 02a 工具描述质量, 03a 注册表 + 调度器 + 错误分类, 04a Agent 循环, 05a 5 工具 Agent 评估)

> 2026-12 曾因团队 Month 1 学习任务临时转入 RAG（第 5-8 周），Week 2 后两节在那之后补完。详见 `docs/cross_week_deferrals.md` 的 D3。

- [x] Week 5: Embedding 与向量检索基础（05a 调用基础, 05b 余弦与内存搜索, 05c 模型选型, 05d 局限性）
- [x] Week 6: 文档解析与分块（06a 五种格式解析 + OCR, 06b 分块策略, 06c 分块评估, 06d 代码 AST 切分）
- [x] Week 7: 向量数据库集成（07a Chroma: 持久化、metadata 过滤、阈值、去重、增量更新、模型保护）
- [x] Week 8: 组装 Naive RAG（08a 全链路 + 来源引用, 08b 失败案例集, 08c 简单优化与评估报告, rag_demo.py 命令行 Demo）
- [x] Month 1 团队交付：Demo + 技术总结与分享材料（现在整理在 `docs/knowledge_system_handbook.md`）
- [x] Week 9: LangChain 1.x 与 LCEL (01a Runnable 协议, 02a 模板与结构化输出, 03a LCEL 版 RAG, 04a 对话历史, 05a 框架边界与 Workflow vs Agent, 05b DSPy 入门)
- [x] Week 10: Advanced RAG (10a 语料与评测集, 10b Hybrid BM25 + 融合, 10c Rerank, 10d Query Rewrite, 10e LCEL Pipeline + 端到端评估, 10f 调用图检索)
- [x] Week 11: 多模态 (11a 图片理解, 11b 语音识别, 11c 语音问答闭环, 11d 多模态 RAG)
- [x] Week 12: Agent 与 MCP (12a create_agent, 12b 手写 MCP 协议, 12c 代码库 MCP Server, 12d 两个 Server + 人工审批, 12e 投毒与注入, 12f Agent Skills, 12g 工具路由)
- [x] Week 13: LangGraph 状态机编排 (13a 状态图基础, 13b 分支与并行, 13c Checkpoint 与人工介入, 13d 记忆与上下文, 13e Plan-and-Execute vs ReAct, 13f Multi-Agent A/B/C, 13g 动态多 Agent 与 coder + reviewer)
- [x] Week 14: 可观测性 (14a 手写 tracer, 14b OpenTelemetry + Phoenix, 14c trace 定位问题, 14d 成本延迟与缓存, 14e 在线评估, 14f LangSmith)
- [x] Week 15: Agent Harness (15a Runtime 骨架, 15b 预算与死循环, 15c 隔离执行, 15d 护栏, 15e 自纠错, 15f 容错与降级)
- [x] Week 16: 自动化评估 (16a 产品评估集与评分器, 16b 统计, 16c LLM 裁判校准, 16d Ragas, 16e Agent 与安全评估, 16f 审核 Agent 评估, 16g 评估驱动迭代与 GEPA)
- [x] Week 17: FastAPI 产品后端 (17a 分层与事件循环, 17b 仓库导入与索引, 17c 长任务 + SSE, 17d WebSocket 与审批, 17e 鉴权限流与越权, 17f 恢复、关闭、压测与 Docker, 17g MCP 接口)
- [x] Week 18: 前端与产品抽取 (18-0 产品代码抽取到 apps/, 18a Next.js + BFF + 类型契约, 18b 事件流渲染, 18c 停止与版本, 18d 安全渲染, 18e 证据报告与审批, 18f diff 上传与反馈, 18g 端到端验收)
- [x] Week 19: 产品集成与作品集 (19a 登录, 19b CSP, 19c compose 部署与通用模型配置, 19d 性能与成本, 19e 产品验收与 OTel, 19f PR 影响报告, 19g GitHub Action, 19h CI, 19i 作品集) → 独立仓库 [changewitness](https://github.com/python-qiang/changewitness)
- [x] Week 20: 工作中的真实项目(文档助手, 私有) + 简历事实账本与数字核对 + 求职流水线 + 个人 LLM Wiki + 面试准备 + 20 周总结(还剩英文简历和模拟面试)
