# 第 19 周 产品集成与作品集打磨

复审块和任务拆分在大纲第 19 周。产品代码在 `apps/codebase-intel`（后端）和 `apps/web`（前端）。

## 1. 19a 登录与按用户的身份（2026-12-15）

开工前已同步语雀小记: 0 篇新的。

### 1.1 做了什么

- 后端 `Accounts`：用户表（scrypt 哈希，n=2^14、r=8、p=1，16 MB 内存，本机一次约 48 ms）+ 会话表（`cis_<id>_<secret>`，只存 SHA-256，8 小时过期，登出即作废）。
  `/v1/auth/login` 不需要凭证，按用户名限流（一次最多 5 次，每分钟补 10 次）；`/v1/auth/logout`、`/v1/auth/me`
- 会话和 API Key 走同一个鉴权依赖：`cis_` 开头查会话表，`cik_` 开头查 key 表；限流桶 API Key 每个 key 一个，会话每个**用户**一个（同一用户开两个浏览器共用）
- 用户只能用命令行添加：`add-user`，密码从不回显的终端或 stdin 读，不经过命令行参数（`ps` 能看到别人进程的参数）
- BFF 不再持有任何 key：登录路由把后端签发的 token 放进 `ci_session`（HttpOnly、SameSite=Lax、Secure），页面拿不到 token；
  每个请求从 cookie 里取出来转发。后端返回 401 时 BFF 删掉 cookie，服务端组件跳登录页
- `proxy.ts`：非 GET 请求的 `Origin` 必须是本站，否则 403（没有 Origin 也拒）；没有 cookie 时页面跳 `/login?next=...`、API 返回 401
- 访问日志加了 `ts` 字段（原来没有时间，量不了请求频率）

### 1.2 结果

| 检查 | 结果 |
|---|---|
| pytest（新增 10 个，`test_accounts.py`） | 全部 86 个通过 |
| Playwright（新增 auth 3 个 + 1 个回归，原 7 个改为登录后跑） | 12 个通过 |
| 数据库里有没有明文密码 / 会话 secret | 都没有 |
| 不存在的用户 vs 密码错误 | 状态码和提示完全相同 |
| 登出后把旧 cookie 塞回浏览器 | 401 |
| 页面 JS `document.cookie` | 读不到 `ci_session` |
| 跨站 Origin / 没有 Origin 的 POST | 都是 403 |
| 一个用户把限流桶用光 | 同一用户的第二个会话也 429，另一个用户 200（第 18 周共用 key 时是所有人 429） |

### 1.3 发现

1. **`request.nextUrl.origin` 不是浏览器看到的来源。** `next start -H 127.0.0.1 -p 18299` 下，Host 头是 `127.0.0.1:18299`，
   `nextUrl.origin` 却是 `http://localhost:18299`。第一版拿它比 Origin，所有同站 POST（包括登录）都被判成跨站。
   改成用 Host 头拼出本站来源，反向代理改写 Host 时用 `APP_ORIGIN` 显式配置
2. **按用户限流后，原来的端到端测试撞上了 429。** 第 18 周的 e2e 是关着鉴权跑的。打开后量了 7 个流程的后端请求（假模型、自动化操作，比真人快）：
   22 秒 68 次（每分钟约 183 次），任意 10 秒最多 38 次；一次页面浏览约 5 次后端调用（任务详情、事件流、反馈、任务列表、`/auth/me`）。
   给 API 客户端定的桶（一次 20、每分钟 60）大约只够 4 次快速的页面浏览。会话单独一个桶：一次 60、每分钟 300（环境变量可调）
3. **停止按钮的 bug：** 撞上 429 时"停止"请求失败，按钮一直停在"正在停止..."、不能再按，任务照样跑完（e2e 里看到的是 succeeded 而不是 cancelled）。
   改成失败时恢复按钮并提示可以再试；回归测试用 `page.route` 让第一次 cancel 返回 429，改之前失败、改之后通过
4. **Secure cookie 在 http://127.0.0.1 上可以用。** 设了 Secure 的会话 cookie 在 Chrome 148 里照常保存和发送（127.0.0.1 / localhost 算安全来源），
   所以 e2e 和生产一样带 Secure。别的主机名走 http 时按规则会被丢掉，没有实测

### 1.4 没做的 / 局限

- 第 18 周的实验脚本（`src/week18_frontend/stack.py` 等）是按"BFF 持有 key"写的，现在的前端不再读 `CODEBASE_INTEL_API_KEY`，
  直接重跑会被重定向到登录页。19d 要用 Stack 时再改成先登录
- 浏览器直连后端的 EventSource（18b 的对照方案）仍要用 stream token；BFF 路径不受影响
- 按用户名限流可以被用来锁定别人（一分钟）；按 IP 限流在 BFF 后面没有意义（所有请求都来自 BFF），要可信的 `X-Forwarded-For` 才行
- 会话是绝对过期（8 小时），没有"活跃就续期"
