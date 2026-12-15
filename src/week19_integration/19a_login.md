# 19a 登录与按用户的身份

> 后端：`apps/codebase-intel/codebase_intel/api/security.py` 的 `Accounts`（用户 + 会话）、`/v1/auth/login|logout|me`、
> `python -m codebase_intel.main add-user <用户名> [admin]`。前端：`apps/web/proxy.ts`（CSRF + 未登录跳转）、
> `app/api/auth/{login,logout}`、`app/login`、`components/{LoginForm,UserBar}.tsx`、`lib/{session,backend}.ts`。
> 测试：`tests/test_accounts.py`（pytest）、`e2e/auth.spec.ts` + `e2e/auth.setup.ts`（Playwright）。结果见 `docs/notes.md` §1。

## 需要掌握的

- **第 18 周的问题**：BFF 持有一个 key，所有用户的请求在后端看来都是同一个人。按 key 限流 = 全体用户共用一个桶，
  记账、任务归属也分不开
- **两种做法**：① BFF 持服务 key，转发时带上"我代表谁"——后端必须信任 BFF，BFF 被攻破等于所有用户被攻破；
  ② 登录后由后端给**每个用户**签发会话 token，BFF 只把它放进 cookie 转发——后端照常校验每个请求。本项目用 ②
- **会话 cookie 的三个属性**：`HttpOnly`（页面 JS 读不到，XSS（跨站脚本）拿不走 token，但仍能以用户身份发请求）、
  `SameSite=Lax`（跨站的 POST 不带 cookie）、`Secure`（只走 https；Chrome 把 127.0.0.1 / localhost 当作安全来源，本机 http 也能用）
- **CSRF（跨站请求伪造）**：别的网站让用户的浏览器向本站发改动类请求。SameSite 已经挡住大部分；再在 proxy 里检查 `Origin`，不依赖浏览器的 cookie 规则
- **密码和 API Key 的哈希不一样**：API Key 是 32 字节随机数，SHA-256 足够；密码是人选的、可以被字典猜，要用慢哈希（scrypt，加盐）
- **登录接口要防猜**：用户不存在和密码错误返回同一句话、花同样的时间；按用户名限流（代价是别人可以故意输错，把某个用户锁一分钟）
- **登出要作废服务端的会话**：只删 cookie 的话，被复制走的 token 在过期前还能用
- **限流的粒度要按实际请求量定**：浏览器里看一个页面要调好几次后端，给 API 客户端定的桶对网页用户太小

## 不需要关心的

- OAuth / OIDC（外部身份提供方）、注册、找回密码、多因素认证
- 多实例部署时共享会话和限流（要 Redis 一类的共享存储，见 security.py 开头）

## 练习

1. 后端：`Accounts`（scrypt 密码哈希、会话签发 / 校验 / 过期 / 登出）、三个接口、按用户名的登录限流、会话按用户限流；pytest
2. 前端：登录页、登录 / 登出路由（token 只进 httpOnly cookie）、proxy 里的 CSRF 和未登录跳转、`next` 参数防开放跳转、页头显示用户和登出
3. Playwright：未登录跳转、输错密码、cookie 属性、页面 JS 读不到 cookie、登出后旧 cookie 失效、跨站 POST 被拒；原来的 7 个流程改成登录后跑
4. 量一下真实流程里一个用户每分钟调后端多少次，定会话的限流

## 提示

- Next 16 里 middleware 改名 proxy（文件 `proxy.ts`，导出 `proxy` 函数）；装好的 next 自带文档：`node_modules/next/dist/docs/`
- 测"跨站"不用起第二个网站：Playwright 的 `page.request.post` 可以手动带 `Origin` 头（会带上页面的 cookie）

## 讲给我听（检查题）

1. 为什么选"后端给每个用户签发会话"，而不是"BFF 用一个服务 key 代表用户"？两种做法各自信任了谁？
2. cookie 设了 HttpOnly，XSS 还能做什么？哪些事做不了？
3. 已经有 SameSite=Lax 了，为什么还要检查 Origin？为什么不能用 `request.nextUrl.origin` 当本站的来源？
4. 为什么密码用 scrypt，API Key 用 SHA-256 就够？
5. 登录页的 `next` 参数为什么不能直接跳？`//evil.example` 是怎么绕过"以 / 开头"这个检查的？
