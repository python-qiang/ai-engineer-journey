# 19c 部署：前端镜像 + docker compose + 通用的模型配置

> 代码：`apps/compose.yaml`、`apps/.env.example`、`apps/web/Dockerfile`（Next standalone）、`apps/web/.dockerignore`；
> 后端 `agent/providers.py`（`openai/` 通用平台）、`agent/embeddings.py`（`EMBEDDING_BASE_URL`）、`agent/code_tools.py`（`RERANK_MODEL`）。
> 测试：`tests/test_providers.py`。实验脚本：`19c_compose.py`（compose 形态验收）、`19c_generic_endpoint.py`（只用本机 Ollama 跑产品）。结果见 `docs/notes.md` §3。

## 需要掌握的

- **自托管 + 自带 key**：产品不提供模型服务。部署的人在服务端配模型和 key，网页用户只登录、提问。
  所以"能接哪些模型"必须是配置：任何 OpenAI 兼容的服务（OpenAI、DeepSeek、本机 Ollama、vLLM）= base_url + key + 模型名
- **"兼容"只到骨架**（第 12 周 §9）：思考开关每家写法不同，通用平台不猜，留一个 `OPENAI_EXTRA_BODY` 让部署的人自己加
- **为什么不上 k8s**：任务、会话、限流桶在 SQLite 和进程内存里，只能单副本；多副本的好处用不上，先要把状态搬到共享存储
- **compose 里的几件事**：只发布前端端口（后端只在内部网络）；数据放命名卷（容器删了数据还在）；健康检查 + `depends_on: service_healthy`；
  `restart: unless-stopped`（进程崩溃自动拉起，`docker stop` / `kill` 不算）；只读根文件系统、去掉所有 capability、`no-new-privileges`、`init`
- **镜像里不放密钥**：key 只在运行时从 `.env` 进来；npm 镜像源用构建参数，多阶段构建的最终镜像里没有它
- **环境变量的空字符串**：compose 的 `${X:-}` 没设置时传的是空字符串，不是"没有这个变量"；JS 的 `??` 只认 null / undefined，空字符串会被当成有效值

## 不需要关心的

- k8s、Helm、多副本、云厂商部署、域名和 TLS 证书（前面放一个做 https 的反向代理即可）
- 镜像签名、SBOM（软件物料清单）

## 练习

1. 后端：加通用的 `openai/` 平台；embedding 和重排模型可以配置；pytest 覆盖"带前缀的 `name:tag` 不是 Ollama"和 embedding 地址的选择
2. 只用本机 Ollama（不用任何云平台的 key）跑一道影响分析题和一道文档题
3. 前端 Dockerfile（standalone 输出、非 root、健康检查）；compose 起两个服务，`.env.example` 写清楚每个变量
4. 在 compose 里验收：加用户 → 浏览器登录 → 真实模型任务；任务中途 kill -9 容器里的 uvicorn，看恢复和事件有没有丢；`down` 再 `up`，数据还在

## 提示

- 容器里 PID 1 是 `tini`（`init: true`），从容器内部发 SIGKILL 给 PID 1 会被内核忽略；要杀它的子进程 uvicorn，它一退出容器就退出，restart 策略才会生效
- 本机的 Ollama 默认只听 127.0.0.1，容器通过 `host.docker.internal` 访问不到，要让它听 0.0.0.0

## 讲给我听（检查题）

1. 为什么产品不提供模型服务、也不让网页用户填自己的 key？
2. 现在这套为什么只能跑一个副本？要跑多个副本，哪几样东西必须先搬走？
3. 在容器里怎么模拟"进程崩溃"？为什么 `docker kill` 不行？
4. 第一次在 compose 里登录被 403，原因是什么？为什么本机 `next start` 时没出现？
5. `OPENAI_EXTRA_BODY` 解决什么问题？为什么不按模型名自动判断思考开关的写法？
