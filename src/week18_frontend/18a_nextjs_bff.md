# 18a Next.js 骨架 + BFF + 类型契约

> 前端代码：`apps/web/`。实验脚本：`18a_nextjs_bff.py`（不调用模型）。结果见 `docs/notes.md` §2。
> 基于 18-0 抽出的产品后端（`apps/codebase-intel`）和它的假模型服务 `codebase_intel.testing:fake_app`。

## 需要掌握的

- **Next.js App Router 的两种组件**：Server Component（默认，在服务端渲染，可以直接读环境变量、调后端）和
  Client Component（文件头写 `"use client"`，代码会被打包发到浏览器，有状态、能响应点击）。首页的仓库列表是 Server Component，
  提问表单是 Client Component
- **BFF**（Backend for Frontend，为前端服务的后端）：浏览器只和同源的 Next 通信（`/api/v1/...`），Next 的服务端加上 API key
  再转发给后端。key 只在 Next 的服务端进程里，浏览器看不到；同源也就不需要 CORS
- **BFF 不是开放代理**：只转发界面用到的路由（白名单），否则浏览器可以借 BFF 的 key 调 `/mcp`、导入本机目录等任何接口
- **key 泄露的两种常见方式**：客户端组件 import 了读 key 的模块（用 `server-only` 包让构建直接失败）；
  变量名用了 `NEXT_PUBLIC_` 前缀（构建时会把值写进浏览器 JS）
- **SSE 穿过 BFF**：Route Handler 直接把后端响应的 body（一个流）返回，边收边发；`request.signal` 传给上游，
  浏览器断开时上游连接也断开（但这**不是**取消任务，18c 讲）
- **类型契约**：后端 FastAPI 生成 OpenAPI，`openapi-typescript` 生成 TS 类型；后端改了字段名，前端 `typecheck` 当场报错，
  而不是上线后页面显示 undefined。产品里有一个 pytest 检查提交的 `openapi.json` 和代码一致

## 不需要关心的

- 样式和组件库（Tailwind、shadcn/ui）：这周只用一份普通 CSS，重点在数据流
- 登录和多用户：现在 BFF 用一个固定的 key，只适合本机单用户；多用户要登录 + 每个用户自己的 key（第 19 周再定）
- SSE 事件的类型：OpenAPI 只描述了 HTTP 接口，事件流里每种事件的结构要在 18b 手写类型

## 练习

1. 不用 `create-next-app`（它会联网下载模板）：手写 `package.json`（固定版本）、`tsconfig.json`、`next.config.ts`；
   依赖从公司的 npmjs 代理装，`ignore-scripts`，关掉 Next 的遥测（`NEXT_TELEMETRY_DISABLED=1`）
2. 首页（Server Component）列出仓库，提问表单（Client Component）提交任务后跳到任务页
3. 写 BFF 的 Route Handler：路由白名单、请求体上限、转发 Last-Event-ID、SSE 原样流过去
4. 生产构建后实测：构建产物、页面 HTML、浏览器能下载的全部 JS 里都没有 key；再做两个对照组故意泄露
5. 后端改一个字段名，重新生成类型，看 `typecheck` 报出哪几处

## 提示

- `next build` + `next start` 才是生产形态；`next dev` 的行为（按需编译、热更新）和生产不同，安全检查要在生产构建上做
- 仓库根目录有一个第 1 周的 `package-lock.json`，Next 会误认它为工作区根目录，在 `next.config.ts` 里固定 `turbopack.root`
- npm 源地址放在 `.env.dev` 的 `npm_config_registry`，不写进提交的 `.npmrc` 和 `package-lock.json`（公开仓库里不放公司内网地址）

## 讲给我听（检查题）

1. 首页的仓库列表为什么在 Server Component 里直接调后端，而不是在浏览器里调 `/api/v1/repos`？
2. 如果 BFF 不做白名单，直接把 `/api/*` 全部转发，会出什么问题？举一个具体的接口
3. `NEXT_PUBLIC_` 前缀的变量为什么会出现在浏览器 JS 里？`server-only` 又是怎么拦住泄露的？
4. 浏览器关掉任务页时，BFF 把上游连接也关了。后端的任务还在跑吗？
5. 现在的 BFF 有什么安全前提？什么情况下不能这样部署？
