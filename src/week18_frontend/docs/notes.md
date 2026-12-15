# 第 18 周笔记：前端 UX 与状态管理

> 复审块和任务拆分在大纲第 18 周。每个任务一个说明文件 `src/week18_frontend/18x_*.md`，前端代码在 `apps/web/`，
> 产品后端在 `apps/codebase-intel/`（18-0 抽出来的）。

## 1. 18-0 产品代码抽取

**做了什么**：产品后端从 7 个周目录复制到 `apps/codebase-intel/`（包 `codebase_intel`，四层：domain / agent / runtime / api），
周目录一行没改。`import codebase_intel.main` 之后 `sys.modules` 里没有任何 `framework` / `week*` 模块。

| 部分 | 行数 | 内容 |
|---|---|---|
| domain | 673 | 调用图、Markdown 解析与切分、内置 httpx 语料、回答与证据表（Answer / EvidenceRow / 解析） |
| agent | 1045 | 模型工厂与平台、embedding + SQLite 缓存、LLM listwise rerank、代码工具、ReAct 图、产品 prompt（v1 / v2） |
| runtime | 1546 | 任务运行时（状态机、事件日志、checkpoint 恢复、取消、预算）、仓库导入与索引、要审批的评论工具 |
| api | 1111 | FastAPI（REST + SSE + WebSocket）、鉴权与限流、MCP 接口 |
| main / config / testing | 391 | 组装根、路径配置、假模型版的整个服务 |
| evals | 792 | 评估集、评分器、runner、门槛测试 |
| tests | 1052 | 第 17 周的检查改成的 pytest |

**原来的问题**：第 17 周服务的 import 链拉进 41 个本项目模块，其中 5 个是实验脚本（12a、13e、13f、13g、coding_sandbox，共 3555 行），
产品从里面只拿了 system prompt、拒答短语表和几个评分函数。

**删掉的（产品不走的路径）**：PDF / Word / Excel / HTML 解析和 OCR、BM25、专用 rerank 模型那条路（第 13 周起就只用 LLM 排序）、
"auto" 免费额度选模型、图片 embedding、旧 JSON 缓存导入、GEPA 版本。

**行为没变的证据**（`18_0_extract_product.py`，不调用模型）：

| 对比项 | 结果 |
|---|---|
| 三个版本的 system prompt + 工具名 / 描述 / 参数 schema，内置 httpx 和另一个仓库 | 9/9 相同 |
| 8 个代码工具调用 × v1 / v2 的返回 | 16/16 相同 |
| search_docs（第 16 周用过的 30 个查询，排序都在缓存里） | 30/30 相同 |
| 第 16 周全部评估记录的评分器输出 | 1828/1828 相同 |
| 评估门槛的数字（dev 3 次 / test 1 次 × v1 / v2_prompt / v2） | 6/6 相同（dev：v1 86.3%、v2_prompt 97.8%、v2 97.3%；test：v1 88.3%、v2_prompt 96.7%；v2 没有 test 记录） |
| 评估集文件 | 121 题相同 |

**pytest**：45 个测试，约 3 分 45 秒，不调用模型：契约 9、仓库导入 3（攻击表 18 种来源全部 422，GitHub 不连）、SSE 任务 4、审批 5、
安全 10、进程生命周期 6（kill -9 三个时间点、批准后 kill -9 评论只发一次、SIGTERM 时有 SSE 连接也在 5 秒内退出、排队满了 503）、
MCP 5、评估门槛 3。门槛测试占了约 100 秒（纯 Python 的 bootstrap 每个区间重抽 1 万次）。

**有意改动的地方**（和第 17 周的服务比）：
- `main.app` 第一次访问时才创建（模块级 `__getattr__`），import main 不再打开真实数据目录；`build_app` 可以传入假模型的 agent 构建函数
- `codebase_intel/testing.py`：整个服务跑在脚本化的假模型上，按问题选剧本（带"评论"走审批、否则走影响分析），
  会按 checkpoint 里已有的 AI 消息数接着演，所以 kill -9 恢复的任务能接着做。pytest 和接下来的前端开发都用它
- 本机目录导入的白名单：从写死的 `<仓库>/src` 改成 `CODEBASE_INTEL_REPOS_DIR` + 环境变量 `SERVICE_ALLOWED_ROOTS`
- 产品的 CI 门槛检查上线版本 v2（第 17 周起默认 v2）；第 16 周的门槛（v2_prompt）原样不动
- 评估记录压缩后进仓库（`evals/results/`，2.5 MB，只留回答、工具调用次数和 token），独立仓库里的门槛也能跑；完整轨迹仍在 `devenv_temp/`

**发现的问题**：第 17 周的 `deploy/requirements.txt` 漏了 `mcp`。它是 17f 生成的，17g 才加 MCP 接口，之后没有重新生成；
现在用它重新构建第 17 周的镜像，`api.py` 一 import `mcp_surface` 就会失败。产品的依赖清单重新生成后有 `mcp`，少了
pymupdf、python-docx、openpyxl、bs4、jieba、rank-bm25、onnxruntime 等（94 个包，原来 100 个）。镜像 465 MB（第 17 周 755 MB），
只读根文件系统、uid 10001 下冒烟通过：/health、/ready 200，不带 key 401，仓库列表和仓库地图 200，镜像里没有 `.env*` 文件。

**没放进 pytest 的**（要花 token 或要联网）：17b 克隆 starlette、17e 的真实任务记账、各任务的真实模型端到端、17f 的压测。

**讲给我听的参考答案**：
1. 周目录是学习记录，旧实验要能原样复现，所以不能改；复制出来的产品可以按产品的需要删改。产品反过来 import 周目录，
   改一个实验脚本就可能改了产品行为（拒答短语表就是例子），第 19 周也拆不成独立仓库
2. 评分器决定"产品好不好"的数字。prompt 和工具相同只说明产品没变，评分器搬错了，同样的回答会得到不同的分数，
   门槛就会悄悄失效；所以第 16 周全部 1828 条记录都重判一遍，再对比门槛数字
3. 让产品读学习仓库已有的 embedding 和排序缓存、已经克隆好的 httpx，对比时不花 token，向量也逐位相同。
   Docker 的 `--env-file` 不做 shell 展开，`$PWD/.cache` 会原样变成一个不存在的路径，而且那是宿主机路径；
   而 `--env-file` 又会覆盖镜像里的 ENV，所以只能传 API key
4. 漏了 `mcp`：清单是 17f 按"当时实际 import 到的模块"生成的，17g 加了 MCP 接口后没有重新生成，17g 的测试都在 venv 里跑，
   没有重新构建镜像
5. 没有改门槛本身（回归题每次都要过、比 v1 不能低 5 个点），只是被检查的版本换成了现在上线的 v2；第 16 周的那份门槛测试没动

## 2. 18a Next.js 骨架 + BFF + 类型契约

**做了什么**：`apps/web/`，Next.js 16.5.1 + React 19.3.1 + TypeScript 5.9.3（TS 7.0.2 装不上：openapi-typescript 7.13.0 要求 `typescript@^5`），
手写配置（不用 create-next-app），依赖从公司的 npmjs 代理装，`ignore-scripts`，遥测关闭。首页（Server Component）列仓库，
提问表单（Client Component）提交任务；`app/api/[...path]/route.ts` 是 BFF。后端加了 `python -m codebase_intel.openapi`（写 `openapi.json`）
和一个检查它是否最新的 pytest。实验都在生产构建（`next build` + `next start`）上做，后端是假模型服务（auth 打开）。

**key 在哪里**（Part A）：

| 检查 | 结果 |
|---|---|
| 构建产物 `.next/` 里有没有 key | 没有（key 是运行时的服务端环境变量，构建时根本不存在） |
| 首页 HTML、浏览器能下载的 8 个 JS 文件 | 都没有 |
| 经过 BFF 的仓库列表 | 200，响应里没有 key；直接调后端不带 key 是 401 |
| 对照 1：客户端组件 import 读 key 的模块 | 构建失败（`server-only`："You're importing a module that depends on "server-only" into a React Client Component"） |
| 对照 2：同一个值用 `NEXT_PUBLIC_DEMO_KEY` | 构建成功，值被写进 `.next/static/chunks/` 的一个 JS 文件——任何访问者都能下载 |

**BFF**（Part B）：白名单外的 7 种请求（`/api/mcp/`、同步 `/v1/ask`、导入仓库、stream-token、`/health`、编码过的 `..`、错误的方法）全部 404；
70 KB 请求体 413（BFF 和后端各查一次）。SSE 经过 BFF 是边收边转发：第一个事件 0.04 秒到，303 个事件到 7.17 秒结束（假模型一次调用 0.4 秒）；
`Last-Event-ID: 5` 转发后从 id 6 续传。

**类型契约**（Part C）：把 `RepoOut.label` 改名为 `name` 重新生成类型，`typecheck` 报 2 处错误（首页和表单用到 label 的地方），恢复后 0。

**顺带的发现**：
- 仓库根目录有第 1 周的 `package-lock.json`，Next 会把它当工作区根目录（构建时有警告），已在 `next.config.ts` 固定 `turbopack.root`
- 第一次装依赖时 `package-lock.json` 的 104 个下载地址都是公司内网的 Artifactory。仓库是公开的，改成：源地址放 `.env.dev` 的
  `npm_config_registry`，提交的 lockfile 用 npmjs 的地址（npm 默认会把 npmjs 地址换成配置的源，`npm ci` 验证可装）

**安全前提**：BFF 本身没有登录，谁能访问 Next 的端口谁就能用这个 key。现在 `next start` 只监听 127.0.0.1，适合本机单用户；
多人使用要加登录，每个用户用自己的 key（第 19 周）。

**讲给我听的参考答案**：
1. 在服务端调后端，key 留在服务端，浏览器拿到的是渲染好的 HTML；少一次"浏览器 → BFF → 后端"的往返，首屏就有数据
2. BFF 带着 key，浏览器就能借它调任何接口：`/mcp/` 的全部代码工具（MCP 有自己的令牌桶，但 key 是同一个）、
   `POST /v1/repos`（如果 BFF 的 key 是 admin，还能导入本机目录）、`/v1/ask`（同步花模型额度）
3. `NEXT_PUBLIC_` 是 Next 约定的"给浏览器用"的前缀，构建时把 `process.env.NEXT_PUBLIC_X` 替换成字面量写进 JS；
   `server-only` 包在被客户端组件的依赖图引用时让构建报错，问题在构建时就暴露
4. 还在跑。断开连接只是不再接收事件；任务在后端的线程池里，要停必须调 `/cancel`（18c 实测）
5. 前提是只有自己能访问 Next 的端口（监听 127.0.0.1）。部署到别人能访问的地方，就等于把 key 公开了；要加登录和按用户的 key
