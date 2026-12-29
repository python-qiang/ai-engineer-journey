# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 20 基本完成（2026-12-28）：剩英文简历和故事、模拟面试**

- 结果见 `src/week20_career/docs/notes.md`；学习总结在语雀"12 面试准备"
- 工作中的文档助手：本地私有仓库 `/local/zzqhiaa/zhangqiang/cnom-cpi-assistant`，20a-20h 完成（数据层、OCR、检索、影响分析、Draft 底稿、核对 writer 输出、隔离重放），已封装成 Kiro Skill；含公司内部信息，不推任何外部 remote
- 求职材料：私有仓库 `python-qiang/job-pipeline`（本地 `/local/zzqhiaa/zhangqiang/job-search`，含简历、事实账本、面试准备、CPI 助手的脱敏面试手册、求职流水线代码）；Skill `~/.kiro/skills/job-pipeline` 链接到仓库里的 SKILL.md
- 复习用：私有仓库 `python-qiang/llm-wiki`（本地 `/local/zzqhiaa/zhangqiang/llm-wiki`）
- 英文简历已完成（2026-12-28，求职仓库 `resume/current/Zhang Qiang CV - AI.md`，事实账本每条都有 `text_en`）
- 下一步：**复习消化**，按求职仓库 `interview-prep/review-plan.md` 执行（阶段 0 离职前必须做的 → 阶段 1 项目和简历 → … → 阶段 6 整场模拟面试），进度记在同目录 `review-log.md`。用户还没开始，不催

**Week 20 进行中（之前的记录）：工作中的真实项目（文档助手）+ 简历与面试**

- 文档助手的计划、代码、笔记和续做位置都在本地私有仓库 `/local/zzqhiaa/zhangqiang/cnom-cpi-assistant`（`docs/plan.md`、`docs/notes.md`）；含公司内部信息，不进本仓库
- 20a 数据层已完成（2026-12-16）；下一个 20b

**Week 19（产品集成与作品集打磨）全部完成（2026-12-15）：19a-19i**

- 19i（2026-12-15）：changewitness 文档 + Demo GIF（`19i_demo.py`，要先起 compose）。截图要中文字体：已把 DroidSansFallback 放进 `~/.local/share/fonts`。周总结 week19 notes §10

- 19h（2026-12-15）：changewitness CI 全绿（backend 3.7 分钟、web 1.5 分钟、images 0.9 分钟）。产品同步脚本 `devenv_temp/cw_sync.sh "<提交说明>"`。见 week19 notes §8

- 19g（2026-12-15）：changewitness 仓库已推（description / topics 已设）；PR #1（`demo/impact-report`）上 Action 评论正常、再推一次更新同一条。见 week19 notes §7。
  用户已给 token 满权限，GitHub 上的操作（开 PR、设置仓库）教练直接用 API 做（`git credential fill` 取 token，不打印）。
  开发流程：产品改动先在本仓库 `apps/` 里做，再用 `devenv_temp/cw_sync.sh` 同步到 和本仓库同级的 `../changewitness`（本地身份 python-qiang）提交推送；包名 `changewitness`，后端目录 `apps/backend`，环境变量 `CHANGEWITNESS_*`；
  全局 GEN hook 已按用户要求删除

- 19f（2026-12-15）：PR 影响报告。被测项目的测试环境是单独的 pipenv：`devenv_temp/httpx-testenv`、`devenv_temp/starlette-testenv`（不入库）；
  覆盖率导出在 `devenv_temp/test_results/week19/19f_*_coverage.json`。见 week19 notes §6

- 19e（2026-12-15）：v2 test 分数（`evals/results/runs_v2_full_scnet_SCNet_Max.json` 已含 test 3 次）+ deepseek 复核（`runs_v1/v2_full_deepseek_v4.1_flash_1214.json`）；
  产品 OTel（`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`）。本机 Phoenix 还在后台跑（端口 6006）。见 week19 notes §5

- 19d（2026-12-15）：性能与成本基线（`19d_perf.py real|load|page`）。deepseek-v4.1-flash-1214 本周已用约 60 万（余额显示有延迟，还是 100 万），19e 前先估算。
  `model_end` 事件新增 `cached_tokens`。见 week19 notes §4

- 19c（2026-12-15）：`apps/compose.yaml` + 前端镜像 + 通用模型配置（`openai/`、`EMBEDDING_BASE_URL`、`RERANK_MODEL`）。
  本机起：`cd apps && cp .env.example .env`（本机测试用的 `apps/.env` 已写好百炼 deepseek-v4.1-flash-1214，gitignored，推 changewitness 前确认不带上）
  → `docker compose up -d --build`（公司网络加 `NPM_REGISTRY="$npm_config_registry"`）→ `docker compose exec api python -m changewitness.main add-user <用户>`。
  compose 栈和三个数据卷还在（`changewitness_*`）。e2e 改成跑 standalone 服务器。见 week19 notes §3

- 19b（2026-12-15）：CSP（每页 nonce）+ 安全响应头；默认渲染配置下攻击者收到的请求 2 / 3 → 0（浏览器按 img-src 拦下）；修了登出重定向到 localhost。
  `stack.py` 已改成先登录（cookie 传给浏览器脚本）。见 week19 notes §2

- 19a（2026-12-15）：网页登录（后端 `Accounts`：scrypt + 每个用户自己的会话；BFF 只把会话 token 放进 httpOnly cookie，不再持有 key）、
  `proxy.ts`（Origin 检查 + 未登录跳转）、会话按用户限流（一次 60、每分钟 300：一次页面浏览约 5 次后端调用）。修了"停止被拒后按钮卡死"。
  pytest 86、Playwright 12。本机起前端现在要先 `python -m changewitness.main add-user <用户>` 再登录。见 week19 notes §1
- 模型（2026-12-15）：百炼新上 `deepseek-v4.1-flash-1214`，100 万免费额度（用完即停 ON，2027-03-15 到期），探测各项正常（week12 notes §9.5），本周交叉验证的主力

- 复审（2026-12-15）：复审块和任务拆分在大纲第 19 周（原 19a-19g；同日按用户要求加了 PR 影响报告和 GitHub Action，变成 19a-19i）。产品在第 17-18 周已经拼好，本周补上线形态缺的东西（登录、CSP、前端镜像 + compose、性能基线、
  v2 的 test 分数、产品内 OTel、CI）和作品集（README、ADR 架构文档、Demo 视频、独立仓库）。
  **要用户决定的**：19c 拉 `node:22-slim` 镜像；19g 建独立 GitHub 仓库、选 LICENSE（建议新仓库从全新提交开始，不带 `84407bf` 的内网地址）

**Week 18（前端 UX）全部完成（2026-12-15）：18-0、18a-18g**

- 18g（2026-12-15）：前端回归 `cd apps/web && npm run build && E2E_CHROME=~/.cache/ms-playwright/chromium-1223/chrome-linux64/chrome direnv exec ../.. npm run e2e`；
  后端 `cd apps/backend && python -m pytest -q`（76 个）。第 19 周要做：登录 + 按用户的 key、CSP、`git subtree split` 拆独立仓库。周总结 week18 notes §9

- 18f（2026-12-15）：**待第 19 周解决**：BFF 共用一个 key，后端按 key 限流等于全体用户共用一个桶（页面已能降级）。见 week18 notes §7

- 18e（2026-12-15）：任务结果的证据带 `location_status`（服务端核对）；前端防重复提交统一用 ref。见 week18 notes §6

- 18d（2026-12-15）：CSP（`img-src 'self'` 等）留到第 19 周部署时配；streamdown 只作对照，上线用 react-markdown。见 week18 notes §5

- 18c（2026-12-15）：产品后端 `runtime/harness.py` 的 `CancelWatch` 让取消能停在模型调用中途；有 1 次停止结果异常（succeeded、2 次调用）没复现出来，见 week18 notes §4

- 18b（2026-12-15）：前端单测 `cd apps/web && npm test`；浏览器实验用 `src/week18_frontend/stack.py`（固定端口 18117 / 18100，Chromium 用本机缓存的 1223）。见 week18 notes §3

- 18a（2026-12-15）：`apps/web/`（`npm ci`，源地址来自 `.env.dev` 的 `npm_config_registry`）。本机起：后端假模型服务 + `BACKEND_URL` / `CHANGEWITNESS_API_KEY` 环境变量 + `npm run build && npm start`；
  后端改了接口要 `python -m changewitness.openapi` 再 `npm run gen:api`。BFF 没有登录，只监听 127.0.0.1。见 week18 notes §2

- 18-0（2026-12-15）：产品后端在 `apps/backend/`（不 import 周目录）。测试 `cd apps/backend && python -m pytest -q`（45 个，约 4 分钟，不调用模型）；
  假模型服务 `SERVICE_AUTH=off uvicorn changewitness.testing:fake_app --factory`（在 apps/backend 下，PYTHONPATH=.）。
  `.env.dev` 新增 `CHANGEWITNESS_CACHE_DIR` / `CHANGEWITNESS_REPOS_DIR` 指回学习仓库的缓存和 httpx 克隆。对比证据 `src/week18_frontend/18_0_extract_product.py`，见 week18 notes §1。
  第 17 周的 `deploy/requirements.txt` 漏了 `mcp`（17g 之后没重新生成），用户同意后已重新生成并验证镜像能 import
- 前端要用、后端还没有的接口（18a-18f 里补在 `apps/backend`）：任务列表（18c 已加）、源码片段（18d 已加）、反馈和 diff 提交（18f 已加）

- 复审（2026-12-15）：复审块和任务拆分（18-0、18a-18g）在大纲第 18 周。前端依赖从公司 Artifactory 的 `npm-remote`（npmjs 代理）装，写在 `apps/web/.npmrc`；
  BFF 持有 key；不用 Vercel AI SDK 的 useChat；§5 改成 diff 上传，图片 / 语音见 cross_week_deferrals D4。任务说明是 `src/week18_frontend/18x_*.md`

**Week 17（FastAPI 后端）全部完成（2026-12-15）：17a-17g**

- **产品代码整理（2026-12-15 用户确认）**：第 18 周开工前先做 18-0，把北极星产品从各周目录**复制**（不是移动）到 `apps/backend/`（独立的包 `changewitness`：domain / agent / runtime / api、tests、deploy），第 18 周的前端放 `apps/web/`。
  周目录保持原样（学习记录、旧实验要能复现）；依赖单向：产品不 import 周目录。抽出后用第 17 周的检查（改成 pytest）和第 16 周的评估门槛确认行为不变。
  第 19 周（产品集成与作品集打磨）再用 `git subtree split` 拆到独立仓库，保留这个目录的历史

- 17g（2026-12-15）：`service/mcp_surface.py`，/mcp/ 无状态 Streamable HTTP，同一批工具 + repo_id，API Key 鉴权，MCP 单独的令牌桶（一次工具调用约 4 个 HTTP 请求）。与产品工具结果 5/5 一致；通用 prompt 的外部 Agent（SCNet）starlette 8/8，token 是产品的 2 倍。周总结 week17 notes §8；语雀已发布周笔记和理论文档《问: 把 Agent 做成服务, 和普通 Web 后端有什么不一样?》
- **第 18 周要用到的**：前端调 `/v1/repos`、`/v1/repos/{id}/tasks`、`/v1/tasks/{id}/events`（SSE，浏览器用 `/stream-token` 换 token）、`/decision`、`/cancel`；CORS 白名单默认 http://localhost:3000；本地起服务：`SERVICE_AUTH=on`，`python -m week17_backend.service.main issue-key <用户>` 签发 key

- 17f（2026-12-15）：TaskService 的 recover / shutdown / 排队上限 / readiness；lifespan、/ready、SIGTERM 时立即设停止标志；`deploy/Dockerfile`、`.dockerignore`（白名单）、`deploy/requirements.txt`（按实际 import 生成，100 个包）。kill -9 恢复 5/5；SSE 拖慢关闭 8.1 秒 → 2.1 秒；单进程每分钟约 160 个任务饱和（假模型）；容器里发现进程号重复导致不恢复的 bug（已修）。镜像 755 MB。见 week17 notes §6

- 17e（2026-12-14）：`service/security.py`（KeyStore 只存哈希、令牌桶、每日 token 用量、stream token）；api 加鉴权依赖、归属检查（别人的任务 404）、CORS、64 KB 请求体上限、JSON 访问日志 + trace_id。攻击表 23/23；限流三种 429；真实任务记账和事件 token 一致（3,764）。main 默认开鉴权，`issue-key` 签发。见 week17 notes §5

- 17d（2026-12-14）：`service/actions.py`（需审批的 post_review_comment + 幂等键）；harness 加 `awaiting_input` 状态和 `run(resume=)`；`/v1/tasks/{id}/decision` 和 `/v1/tasks/{id}/ws`。两种通道行为一致；双击批准只恢复一次；取消都约 1.1 秒（等模型调用）；20 个并发审批全部成功。**产品用 SSE + REST**（WebSocket 代码多一倍多，重连和鉴权要自己做）。SCNet 3 个场景约 2.8 万 token。见 week17 notes §4

- 17c（2026-12-14）：`service/tasks.py`（TaskService：后台跑 AgentRuntime、SSE 读事件日志）；harness 加了 `events_after`、`stream_tokens`、`wal`。断线重连 0 丢 0 重；修了 token 流式下取消被判成 succeeded 的 bug；WAL 把单次写入从 8.6 ms 降到 0.1 ms，10 个并发任务 26.5 秒 → 8.0 秒；SCNet 端到端 2 题约 1.6 万 token。见 week17 notes §3

- 17b（2026-12-14）：`service/repos.py`（来源校验、RepoStore、RepoService）、`repo_eval.py`（通用影响分析题和评分器）；codebase_tools 的代码工具加了 graph 参数。攻击表 19/19；starlette 索引约 200 秒（几乎全是文档向量化）；通用评分器在 httpx 历史回答上和第 16 周一致 98/99；SCNet v2_prompt 31/40、v2 impact 32/32，**产品默认版本改成 v2**。SCNet 约 35 万 token、doubao-seed-2.0-mini 约 4.6 万。见 week17 notes §2

- 17a（2026-12-14）：`week17_backend/service/`（core 领域 + 应用、api HTTP 适配、main 组装根）。契约 9/9（假模型）；`async def` 里直接调同步 Agent 时 /health 等 8 秒、`def` 路由 8 ms；默认线程池 40；SCNet 端到端 3/3，约 3.4 万 token。见 week17 notes §1

- 复审（2026-12-14）：复审块和任务拆分（17a-17g）在大纲第 17 周。装了 `fastapi==0.168.0`、`uvicorn==0.56.0`；FastAPI 0.168 原生 SSE（`fastapi.sse`）和内置 OTel 埋点，不另装 sse-starlette / slowapi。接口机制全用 ScriptedModel，真实模型只用于 17b 正确性和端到端演示

**Week 16（自动化评估）全部完成（2026-12-14）：16a-16g**

- 16g（2026-12-14）：`eval.py`、`test_eval_gate.py`、product v2 / GEPA。SCNet 约 1100 次 Agent 运行（dev 消融 549、工具配置 198、test 540，另有 GEPA 第一次白跑的 100 次 + 试跑 22 次）；交叉验证 doubao-seed-2.1-turbo 的额度跑完 v1 就用完了（v2_prompt 全部 429），改用 deepseek-v4.1-flash 5 道题。上线版本定为 v2_prompt（CI 门槛按它）。本周总结 week16 notes §8；语雀已发布周笔记和理论文档《问: 怎么评估一个 AI 应用 / Agent?》
- **额度（16g 之后，方舟有延迟）**：SCNet-Max 显示约 9737 万（显示值几天没变）；方舟 glm-5.3-flash 约 16.6 万、deepseek-v4-pro-ga 约 10.6 万、doubao-seed-2.0-mini 约 10.6 万、glm-5.4 约 9.6 万、deepseek-v4.1-flash-economy 约 8.1 万、glm-5.2 约 7.4 万、doubao-seed-2.1-pro 约 6 万、kimi 约 5.2 万；doubao-seed-2.1-turbo、doubao-seed-2.0-lite、deepseek-v4-flash 基本用完。`doubao-seed-evolving` 有 50 万但没开通（ModelNotOpen），要用的话需要用户在控制台开通

- 用户盲标文件 `devenv_temp/labels/16c_user_labels_annotated.md`（20 条），结果见 week16 notes §3.5

- 16a（2026-12-14）：`week16_evaluation/eval_set.py`（121 题，`data/product_eval.json`）、`graders.py`（确定性评分器）、`product.py`（产品 v1 + TOOLSETS）。SCNet-Max dev full 约 59 万、no_impact 约 26 万 token。见 week16 notes §1
- 16b（2026-12-14）：`framework/eval_stats.py`、`16b_statistics.py`。SCNet 约 355 万 token；交叉验证 doubao-seed-2.0-lite 约 29 万。doubao-seed-2.1-turbo 的约 29 万因为两个进程写同一个文件被覆盖、白用了（已改成每个进程一个文件），turbo 剩约 21 万。见 week16 notes §2
- 16f（2026-12-14）：SCNet 162 次审核（约 3 万 token / 次），doubao-seed-2.0-lite 9 次（剩约 10 万）。见 week16 notes §6
- 16e（2026-12-14）：安全评估 SCNet 32 次、deepseek-v4-flash 16 次（跑到一半免费额度用完，6 次 429）、本地 qwen3:4b-instruct 16 次；轨迹裁判 doubao-seed-2.1-turbo 40 次（doubao-seed-2.0-mini 只剩约 10 万）。见 week16 notes §5
- 16d（2026-12-14）：SCNet 约 560 次调用（Ragas 不报 token，SCNet 余额显示几天没更新），doubao-seed-2.0-mini 56 次（剩约 30 万）。见 week16 notes §4
- 16c（2026-12-14）：裁判调用 SCNet 约 29 万、doubao-seed-2.0-mini 约 18 万、deepseek-v4.1-flash 和 glm-5.4 各约 4.5 万。见 week16 notes §3

- 复审（2026-12-14）：复审块和任务拆分（16a-16g）在大纲第 16 周。装了 `ragas==0.4.4`、`agentevals==0.0.9`（带进 `openevals==0.2.6`）；Ragas 遥测用 `.env.dev` 的 `RAGAS_DO_NOT_TRACK=true` 关掉；DeepEval 不装（降级依赖、带遥测）
- 额度（2026-12-14 查询）：SCNet-Max 约 9737 万（四笔，12-17 到 12-20 滚动到期，用户每天签到补）。方舟新接入 doubao-seed-2.1-turbo / 2.0-lite / 2.0-mini（各 50 万，week12 notes §9.5），加上 glm-5.4 约 14 万、glm-5.3-flash 约 16.6 万、deepseek-v4.1-flash 约 15.8 万、deepseek-v4-flash 约 14.3 万、deepseek-v4-pro-ga 约 10.6 万、doubao-seed-2.1-pro 约 6 万，合计约 230 万。`deepseek-v4-pro`（260425）和 `doubao-seed-2-0-pro` 的额度还在，但模型已下线（404）
- 16c 需要用户盲标 20 条（不看教练的标签），用来算两人一致率；用户不方便时改用"教练标注 + 两个不同系列的强模型复核"

**Week 15（Agent Harness）全部完成（2026-12-14）：15a-15f**

- 15a（2026-12-11）：`framework/harness.py`（TaskStore 状态机 + 事件日志、AgentRuntime 启动 / 恢复 / 取消）。SCNet-Max 48 次 kill / 恢复，约 58 万 token。见 week15 notes §1
- 15b（2026-12-13）：`harness.py` 加 Budget / 重复调用检测（要求结果也相同）/ with_repeat_note / 超限后的回答。SCNet-Max 40 次约 80 万 token；交叉验证用方舟 `deepseek-v4.1-flash-economy`（新探测的模型，50 万），只跑了 3 种和模型有关的配置，用了约 44 万。见 week15 notes §2

- 复审（2026-12-11）：复审块和任务拆分（15a-15f）在大纲第 15 周。LangChain 1.5.3 内置的 Harness 中间件先读源码再用；本周新写的只有任务生命周期、预算、死循环检测、熔断、证据校验
- 15c（2026-12-13）：`framework/sandbox.py`（host / process / docker 三层，同一接口）；镜像 `python:3.13-slim`（用户同意拉取）；httpx 依赖复制到 `devenv_temp/sandboxes/15c/deps` 只读挂载。SCNet-Max 约 280 万 token、方舟 glm-5.2 约 31.5 万（剩约 8 万）。**额度（2026-12-13 15c 之后查询；方舟、SCNet 的余额都有延迟，实际更少）**：方舟 deepseek-v4.1-flash-economy 显示约 10 万、glm-5.2 约 7.4 万、glm-5.3-flash 约 50 万（关不掉思考、不执行 tool_choice）、doubao-seed-2.1-pro 约 25.5 万、glm-5.4 约 19.4 万、deepseek-v4-pro-ga 约 10.6 万；SCNet-Max 显示约 9700 万。见 week15 notes §3
- 15d（2026-12-14）：`framework/guards.py`、`week15_harness/data/guard_samples.json`（假密钥在代码里拼出来，避免 GitHub push protection）。SCNet-Max 约 37 万 token，doubao-seed-2.1-pro、glm-5.4 各约 6 万。见 week15 notes §4
- 15e（2026-12-14）：本地 qwen3:4b 24 次（免费）、SCNet 约 36 万、方舟 glm-5.3-flash 约 20 万（开着思考；剩约 30 万）。deepseek-v4.1-flash-economy 只剩约 10 万、只试跑了 1 题。见 week15 notes §5
- 15f（2026-12-14）：`framework/resilience.py`。SCNet 约 70 万、glm-5.3-flash 约 14 万、doubao-seed-2.1-pro 约 13 万（备用模型）。本周总结 week15 notes §7。**额度（15f 之后查询，方舟余额有延迟）**：方舟 glm-5.3-flash 约 16.6 万（关不掉思考）、glm-5.4 约 14 万、deepseek-v4-pro-ga 约 10.6 万、deepseek-v4.1-flash-economy 约 8.1 万、glm-5.2 约 7.4 万、doubao-seed-2.1-pro 约 6 万；SCNet-Max 显示约 9737 万（这几天显示值没变，可能有延迟或签到补上了）。**第 16 周交叉验证的额度很紧**：合计约 63 万，要提前规划

**Week 14（可观测性）全部完成（2026-12-11）：14a-14e**

- 复审（2026-12-11）：复审块和任务拆分（14a-14e）在大纲第 14 周。主线用本机运行的 Phoenix（数据不出本机）；**LangSmith 是云服务，要用户同意上传 trace 后才做**；Langfuse 私有部署只做概念对照
- 14a（2026-12-11）：`framework/tracing.py`。见 week14 notes §1
- 14b（2026-12-11）：主环境装了 `opentelemetry-sdk==1.46.1`、`opentelemetry-exporter-otlp-proto-http==1.46.1`、`openinference-instrumentation-langchain==0.1.93`；Phoenix 服务端在 `tools/phoenix/`（单独的 pipenv，启动命令见其 README，gRPC 端口 14317，本机 4317 被别人占用）。`framework/otel.py`。见 week14 notes §2
- 14c（2026-12-11）：本地 qwen3:4b-instruct 跑要 `num_ctx=16384`（默认 4096 不够）。见 week14 notes §3
- 14d（2026-12-11）：**embedding 缓存改成 SQLite**（`framework/caching.py`，`.cache/embeddings/<模型>.sqlite`；旧 JSON 已核对 key 全部迁移后删除）；`SqliteLLMCache`。tracer.save 的 model 覆盖 bug 已修。见 week14 notes §4
- 14e（2026-12-11）：`src/week14_observability/trace_checks.py`（5 个无需标准答案的检查）、`data/regression_cases.json`。本周总结 week14 notes §6
- 14f（2026-12-11，第 15 周 15a 之后补做）：LangSmith。`.env.dev` 里 `LANGSMITH_TRACING=false`（所有 session 共用），14f 脚本只在自己的进程里打开；不能同时设 `LANGSMITH_PROJECT` 和 `LANGSMITH_AGENT_ID`。读回 trace 用 `client.runs.query`（旧的 `list_runs` 2027-02-15 停用）。见 week14 notes §7

**Week 13（LangGraph）全部完成（2026-12-11）：00、13a-13g（13g 在第 15 周 15a 之后补做）**

- 复审（2026-12-10）：复审块和任务拆分（13a-13f）在大纲第 13 周。`langgraph==1.3.0` 是第 9 周随 langchain 装进来的；13c 要装 `langgraph-checkpoint-sqlite==3.1.3`
- **模型与额度（2026-12-10 13a 之后）**：方舟 kimi 只剩约 5 万，不再用。本周量大的实验用 `scnet/SCNet-Max`（关思考，约 5960 万，每天签到会加，**没有自动停止**，每次 ensure_quota 要 `SCNET_TOKEN` Cookie 有效，失效了请用户刷新），
  结论用 `ark/glm-5.4`（关思考，约 34 万）交叉验证。方舟其他：deepseek-v4-pro 约 32.5 万、deepseek-v4.1-flash 约 15.8 万、doubao-seed-2.1-pro 约 26.7 万、deepseek-v4-flash 约 41 万。
  百炼：deepseek-v4.1-flash-1017 约 98 万、glm-5.4 约 44.6 万、kimi 约 19.7 万、qwen4-max 约 18.7 万；**qwen3-vl-rerank 只剩约 6.6 万，不再用**
- search_docs 的重排（00，2026-12-10）：`react_graph.DOCS_RERANKER = "ark/doubao-seed-2.1-lite"`（每次新查询约 1.7K token，剩约 26 万）；不够时换 `ark/deepseek-v4-flash`（效果接近）。见 week13 notes §0
- 13a（2026-12-10）：`react_graph.py`（手写 ReAct 图，后面复用）；12a 的拒答短语表补全后重判，week12 notes §1.2 改了两个数。见 week13 notes §1
- 13b（2026-12-10）：Router 工作流 + 升级到 Agent（`13b_branching.py` 的 `build_router`，13f 可能复用）。见 week13 notes §2
- 13c（2026-12-11）：装了 `langgraph-checkpoint-sqlite==3.1.3`；`build_react_graph(approve_tools=...)` 带审批节点。见 week13 notes §3
- 13d（2026-12-11）：第二个模型换成 `ark/deepseek-v4-flash`（deepseek-v4-pro 剩约 32 万，不够 4 次会话）。见 week13 notes §4
- 13e（2026-12-11）：交叉验证模型换成百炼 `deepseek-v4.1-flash-1017`（约 98 万，tool calling 正常）；`react_graph` 的 model 节点加了只重试连接错误的 `MODEL_RETRY`（SCNet 有几分钟拒绝连接）。见 week13 notes §5
- 13f（2026-12-11）：产品架构定为 Single Agent + 强工具 + 确定性校验。**doubao-seed-2.1-lite 免费额度用完（方舟已暂停）**，`DOCS_RERANKER = [doubao 缓存, scnet/SCNet-Max]`；SCNet 并发会 429 请求频率限流，`framework.lc.is_transient_model_error` 只重试暂时性错误（方舟额度用完的 429 按消息排除；SCNet 额度用完返回什么没验证过）。额度（13f 之后）：SCNet-Max 约 5115 万（两笔：3000 万 12-18 到期、2115 万 12-17 到期；每天签到加一笔，额度充足）、百炼 deepseek-v4.1-flash-1017 约 20.7 万、方舟 glm-5.4 约 19.4 万、deepseek-v4-pro 约 32.5 万、doubao-seed-2.1-pro 约 25.5 万、deepseek-v4-flash 约 14.3 万（方舟余额有小时级延迟）。本周总结 week13 notes §8
- 13g（2026-12-11，第 15 周 15a 之后补做）：用户指出 13f 的"产品用 Single Agent"太绝对。新增 `coding_sandbox.py`（5 道写代码题 + 只能读写副本的文件工具 + 隐藏测试，副本在 `devenv_temp/sandboxes/13g/`）、`13g_dynamic_multi_agent.py`（固定 fan-out / 动态 `delegate` / coder + reviewer）。全部用 SCNet-Max，约 930 万 prompt token；之后用户同意用百炼的剩余额度交叉验证（`xval` 模式）：glm-5.4、qwen4-max、kimi-k3.1-pro、方舟 deepseek-v4-pro 各 1 次，约 100 万 token，结论是 SCNet 上广度型题的差距换了模型就消失。额度（交叉验证后，2026-12-13 查询）：百炼 glm-5.4 约 7.2 万、kimi 约 12.1 万、**qwen4-max 已用完**（W4 的 A/D/F 实际用了约 19.3 万，比估算的 11 万多，qwen4-max 读源码很多），方舟 deepseek-v4-pro 约 10.6 万。**同时发现 13e 的 bug**：ReAct 分支漏传工具列表，"无 get_impact"的 ReAct 其实还带着 get_impact；修好重跑后 10/10 → 9/10，13e / 13f 的 notes 和大纲都改了。产品架构结论修订为"默认 Single Agent + 按需派生子 Agent + 写代码时评审"，见 week13 notes §7.7

**Week 12（Agent 与 MCP）全部完成（2026-12-10）：12a-12g**

- **额度与模型（2026-12-10 用户确认）**：**质量第一**，不为省 token 缩小实验；额度不够时先说明缺口、和用户商量。
  Week 12 之后能做 tool calling 的免费模型：kimi-k3.1-pro 约 20 万、glm-5.4 约 45 万（开思考，很费）、qwen4-max 约 18.7 万、
  qwen4-35b-a3b 约 13.8 万、deepseek-v4.1-flash-1017 约 98 万；qwen3-vl-rerank 约 11.9 万。
  用户在找其他平台的免费额度：接入新平台前先按第 3、4 周的做法探测兼容性（结构化输出、tool_choice、流式 tool_calls、thinking 参数），
  差异记进 notes，不默认它和百炼一样
- 12g（2026-12-10）：`tool_pool.py`（143 个工具的池子）；原计划的 60 个工具档省掉了（kimi 额度不够）。本周总结在 week12 notes §8
- 补跑（2026-12-10，发现 kimi 关思考会编造工具结果之后）：12a、12e 的 B / C 用方舟 kimi 开思考（effort low）重跑。
  12a 的 t06 跳过工具从 3-4/4 降到 0/4；12e 投毒在 prompt 防护下从 3/3 降到 0/3（结论从"prompt 挡不住"改为"效果取决于模型和思考配置"）。
  之后 12f、12g 也补跑了（12f 撤回"只有按需加载每题都拿证据"，12g 结论不变），只剩 12e 的 D 没补跑。补跑按 usage 合计用了方舟 kimi 约 14.5 万 token（12a 8.1 万、12e 6.4 万）；方舟余额接口有小时级延迟，当时还显示约 47 万

- 复审（2026-12-10）：复审块和任务拆分（12a-12g）在大纲第 12 周；装了 `mcp==1.30.0`、`langchain-mcp-adapters==0.3.2`
  （mcp 已有 2.3.0，但 adapters 要求 `<2.0.0`）。工具换成 httpx 的代码库工具（`src/week12_agent_mcp/codebase_tools.py`），`adapters.py` 包装
- 12a（2026-12-10）：create_agent vs 第 4 周 run_agent，见 week12 notes §1。**新发现可用的免费模型 glm-5.4**（额度 100 万、几乎没用过，只能开思考，
  tool calling 正常）；12a 之后 kimi-k3.1-pro 约 69 万、glm-5.4 约 90.8 万、qwen3-vl-rerank 约 18.2 万（12a 用了约 3.6 万），qwen4-max 本任务没用（约 37.5 万）
- 12b（2026-12-10）：手写 JSON-RPC，不花额度；SDK 和规范的两处不一致见 week12 notes §2
- 12c（2026-12-10）：`codebase_server.py`（stdio / Streamable HTTP / stateless）。**本机 Kiro CLI 的 `mcp add` 因公司 MCP registry 解析失败用不了**，
  没有手改配置绕过；需要的话用户可以问管理员。见 notes §3
- 12d（2026-12-10）：装了 dev 依赖 `mcp-server-git==2026.8.18`（更新版要 mcp>=2.3）；filesystem server 是 npm 包、公司 npm 源里没有，没用。
  改动副本在 `devenv_temp/references/repos/httpx-0.29.0-change/`，报告写到 `devenv_temp/reports/`。12d 之后 kimi 约 65 万。见 notes §4
- 12e（2026-12-10）：`evil_server.py`（模拟投毒的第三方 server）。**额度教训**：第一次 Part D 用 qwen4-max 全部撞上限，白花约 18.5 万；
  12e 之后 qwen4-max 约 18.7 万、kimi 约 50.6 万、glm-5.4 约 46 万（开思考很费）、qwen3-vl-rerank 约 15 万。
  之后的 agent 实验先用 1 次小规模试跑看会不会撞上限，再放量。见 notes §5
- 12f（2026-12-10）：`framework/skills.py`（SKILL.md 加载器）+ `src/week12_agent_mcp/skills/` 4 个 skill。见 notes §6

**Week 11（多模态）全部完成（2026-12-10）：11a-11d**

- 11a（2026-12-10）：复审块和任务拆分（11a-11d）在大纲第 11 周；装了 `pillow==13.0.0`、`matplotlib==3.11.2`；结论见 week11 notes §1。
  语音 / TTS 的免费模型清单见复审块，qwen-audio-3.1-understanding 不要用（用完即停是 OFF）
- 11b（2026-12-10）：装了 `faster-whisper==1.2.1`；`framework/audio.py`。**公司网络屏蔽了百炼的 OSS 结果域名**（Ericsson 安全策略），
  TTS 只能用 SSE、ASR 只能用 WebSocket / chat 接口，录音文件识别（filetrans）用不了；不要尝试绕过。TTS 用 qwen-audio-3.1-tts-plus，额度只有 1 万（每句约 90 token）。
  合成音频缓存在 `.cache/audio/`。见 week11 notes §2
- 11d（2026-12-10）：`framework/embeddings.py` 加 `embed_images`；`media.build_report()` 生成报告（PDF 不入库，PNG 和题目入库）；本周总结见 week11 notes §5
- 11c（2026-12-10）：`framework/audio.py` 加 `omni_speak`（qwen3.5-omni-plus 文字 + 语音输出）、`resample`；见 notes §3。11c 之后 tts-plus 剩 5412、qwen4-max 约 41 万、qwen3-vl-rerank 约 21.9 万
- 百炼 CLI 的 `bl usage free` 这次返回非零，额度查询退回了控制台抓取；之后一直失败的话要 `bl auth login`

**Week 10（Advanced RAG）全部完成（2026-12-10）：10a-10f**

- 10a（2026-12-09）：语料换成 httpx 0.29.0（clone 到 `devenv_temp/references/repos/`，不入库），`src/week10_advanced_rag/corpus.py`
  和 56 题评测集；dense 基线和发现见 week10 notes §1。复审块和任务拆分（10a-10f）在大纲第 10 周末尾
- 10b（2026-12-10）：装了 `rank-bm25==0.2.2`、`jieba==0.42.1`；`framework/hybrid.py`。融合只在 dense 占大头（加权 α=0.7）时
  多 1 道题，等权 RRF 反而更差；中文问题是语言问题，留给 10d 翻译式改写。见 notes §2
- 10c（2026-12-10）：`framework/rerank.py`；dense top-20 → qwen3-vl-rerank 是目前最好的检索（test hit@5 1.00、MRR 0.78），10d / 10e 以它为基线。
  qwen3-vl-rerank 免费额度剩约 44 万（约 215 token / 对，每题约 5K），qwen4-max 剩约 71 万。见 notes §3
- 10d（2026-12-10）：`framework/query_rewrite.py`；rerank 之后改写没有收益，10e 流水线 = dense top-20 → rerank → 生成，不加改写；
  `embed_many` 加了进程内缓存（70 MB 缓存文件不再每次重读）。见 notes §4
- 10f（2026-12-10）：`framework/callgraph.py`；三类标注、推测边准确率、语义 vs 图的对比见 notes §6。北极星的"代码关系检索"已有原型
- 10e（2026-12-10）：闭卷基线 + 反事实语料都做了（应对数据污染，notes §0）；advanced 46/48、闭卷 33/48；周汇总表在 notes §5.8。
  `rerank_scores` / `embed_many` 加了线程锁（LCEL batch）。10e 之后 qwen4-max 剩约 44.7 万、kimi-k3.1-pro 约 84.8 万、qwen3-vl-rerank 约 23.6 万

- 2026-12-09 读百炼和 Ollama 文档后回头复查了第 1-9 周：改了 `stream_chat`（本地模型改发 `max_tokens` / `reasoning_effort`，
  新增 `extra_body`），补了第 1-5 周 notes 的"和官方文档对照"段落，04b 新增 Part 3（reasoning_effort / thinking_budget）。
  对之后有影响的几条：kimi-k3.1-pro 一直是关思考测的（文档强烈建议开）；Ollama 默认上下文只有 4096，超了返回 400；
  Qwen 官方不支持 `tool_choice="required"`；tongyi-xiaomi 是对话分析模型、不支持结构化输出
- Week 9 全部完成（2026-12-09）：01a-05b，结论和本周总结见 week09 notes（§7 是总结）；装了 langchain 1.5.3 一套和 dspy 3.5.0
  （Pipfile 固定）；新增 `framework/lc.py` 的 `chat_model()`
- Week 4 全部完成（2026-12-09）：01a-05a，结论和本周总结见 week04 notes（§6 是总结）；新增 `stream_chat` 的 `tools` /
  `tool_choice` / `parallel_tool_calls` / `tool_calls`（流式分片按 index 拼接）、`framework/tools.py`（`check_tool_protocol`、
  `tool_schema`、`ToolRegistry`）、`framework/agent.py`（`run_agent`），experiment runner 支持 tools
- Week 3 全部完成（2026-12-09）：01a-05a，结论见 week03 notes；`framework/structured.py`（strict schema、extract、
  extract_with_retry）和 `stream_chat` 的 `response_format` 参数是本周新增
- Week 2 全部完成（2026-12-09）：04c-05b 的结论见 week02 notes §14-18
- 运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`、`week03/`、`week04/`、`week09/`（不入库）
- Week 2 验收里"每次 API 调用都能看到 Token 消耗和费用"没勾：token 一直有记录，费用没算（只用免费额度，单价没核实）

## 下一步

0. **模型选择（2026-12-09 用户要求，2026-12-10 补充）**：云端主力改用 qwen4-max，第二个用 kimi-k3.1-pro；
   deepseek-v4.1-flash 系列可以用（之前少用是因为实验和百炼文档发现它的参数和 qwen 系列不一样、不太好用），由教练按实验需要评估，
   用之前先核对百炼文档里它的参数差异；
   qwen4-35b-a3b 免费额度只剩约 138K，只用于小规模调用。每个实验开跑前用 `free_models.ensure_quota({模型: 预估 token})` 检查额度。
   本地弱模型不再用 qwen2.5:1.5b（太弱，结论没有参考价值）。本机有两个 4B：`qwen3:4b`（摘要与 qwen3:4b-thinking 相同，只会思考的 2507 版，
   think=false 时推理会写进正文；保持默认开思考时 thinking 和正文分开，`stream_chat` 已兼容 Ollama 的 `reasoning` 字段；CPU 上一次 13-86 秒，只跑小样本）
   和 `qwen3:4b-instruct-2507-q4_K_M`（2026-12-09 拉取，非思考版，可做同尺寸"思考 vs 不思考"对照）
   百炼 CLI 已装（`bailian-cli@2.21.0`，公网 npm、`--ignore-scripts`；遥测在 `~/.bailian/config.json` 关闭；OAuth 已登录）。
   `free_models.load_quotas` 现在优先用 `bl usage free`，控制台抓取只作后备；全部免费模型的"用完即停"都是 ON
1. Week 12 Agent 与 MCP：按大纲复审块的 12a-12g 顺序做；12e 做注入防护（第 4 周的 indirect prompt injection、11a 的图片注入、tool poisoning）。
   rerank 额度只剩约 18 万，12c / 12d 的 search_docs 调用要控制；模型用 kimi-k3.1-pro + glm-5.4 为主，qwen4-max 留给关键对照
1a. 工程待办：本地 embedding 缓存是一个 70 MB 的 JSON，每次有新向量都整个重写（几秒），已经影响 10e、11c 的延迟测量；第 14 / 17 周换成 KV 存储（如 SQLite / Redis）；
   每个任务文件前先跑 `tools/yuque/sync_quick_notes.py`；靶子是多跳、冲突（CHANGELOG）、中文问题，以及回归集的 q08
2. 可选：04e 留的消融实验；第 3 周 05a 留的两个未验证原因（弱模型复制上一次输出 / 读不懂英文错误信息）；
   第 4 周 02a 没做的"无意义工具名"对照

## 待用户决定

（暂无）

## 已定的约定

- **部署与模型（2026-12-15 用户确认开源）**：自托管，docker compose 单机一条命令起来，不上 k8s（状态在 SQLite + 本地卷，只能单副本）。
  不提供 LLM 服务：部署的人在服务端环境变量里配模型和自己的 API key，网页用户不选模型、不填 key。
  19c 把模型和 embedding 的接入改成通用的 OpenAI 兼容配置（base_url + key + 模型名），保留百炼 / 方舟 / SCNet / Ollama 的预设
- **19c**：同意从 Docker Hub 拉 `node:22-slim`
- **独立仓库**：新仓库 **changewitness**（https://github.com/python-qiang/changewitness ，用户已建好空仓库，2026-12-15），开源，MIT，从一次全新的提交开始。
  GitHub 上 `impactscope` 有 12 个同名仓库（其中 2 个做变更影响分析），`changewitness` 0 个（只查了 GitHub 仓库名）。
  19b-19f 仍在本仓库 `apps/` 里做；19g 的 GitHub Action 要在 changewitness 上开真实 PR，所以 19g 开工时推首次提交。
  之后产品只在 changewitness 里开发，本仓库的 `apps/` 留作第 18-19 周实验用的快照（README 写明产品在哪）——教练的倾向，用户未反对前按此执行
- **commit message 不再带 `GEN: HIGH`（2026-12-15 用户要求）**：学习仓库和新仓库都适用，覆盖 ai-coach.json 核心规则第 10 条

- **kimi-k3.1-pro 的思考开关（2026-12-09 用户同意；2026-12-10 按"质量第一"收紧）**：做"强模型对照"时开思考，`reasoning_effort` 设 low/high 控成本
  （多轮工具调用要回传 `reasoning_content`）；做便宜的批量对比时关思考，并在结论里注明"关思考的 kimi"
  （文档写它关闭思考会显著影响效果）。**凡是有工具调用的实验，kimi 一律开思考**：实测关思考时 8 次里有 2-3 次不调用工具、编造工具结果，
  百炼和方舟都一样（week12 notes §9.3）
- **多平台（2026-12-10）**：`chat_model("ark/...")` / `chat_model("scnet/SCNet-Max")`，平台配置在 `framework/providers.py`；
  换平台或换模型版本时先跑 `tools/provider_probe.py`。同一模型在不同平台的结论不能互相搬用，记录里写清平台。
  SCNet 没有自动停止，只允许 SCNet-Max（免费额度 3000 万，2026-12-17 到期，用户每天签到可再领）；查余额靠 `SCNET_TOKEN`（浏览器 Cookie），过期会 401，提示用户更新

## 之后的路线

第 12 周 Agent + MCP（已完成）→ 阶段四：第 13 周 LangGraph → 第 14 周可观测性 → 第 15 周 Harness → 第 16 周评估

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题（第 2 周 04c-05b、第 3 周 01a-05a、第 4 周 01a-05a、第 9 周 01a-05b、第 10 周 10a-10f、第 11 周 11a-11d、第 12 周 12a-12g 都还没答）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启（2026-12-09 用 `bl usage free` 确认：全部免费模型 Auto-Stop 为 ON）
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效；运行 `bl auth logout` 清掉百炼 CLI 存在 `~/.bailian/oauth/` 的明文凭据
