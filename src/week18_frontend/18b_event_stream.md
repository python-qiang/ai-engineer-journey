# 18b 事件流渲染

> 前端代码：`apps/web/lib/{events,sse,taskReducer,useTaskStream}.ts`、`components/TaskView.tsx`。实验脚本：`18b_event_stream.py`
> （真浏览器：Playwright + 本机缓存的 Chromium），共用的启动代码在 `stack.py`。结果见 `docs/notes.md` §3。基于 18a 的 BFF 扩展。

## 需要掌握的

- **事件不是一串文字**：后端推的是 status / model_start / tool_start / step / token / interrupt / result / end 等十几种事件。
  界面状态 = 把事件按顺序"折叠"成一个对象，所以用 **reducer**（纯函数：旧状态 + 一批事件 → 新状态），可以脱离浏览器单测
- **事件类型要手写**：OpenAPI 只描述请求和响应，SSE 里每种事件的结构不在里面；类型对着后端代码写，再用一次真实运行核对
  （核对时发现后端的 `tool_start.args` 是 Python 的 repr 字符串，不是 JSON 对象，已在产品后端修掉）
- **两种接收方式**：`fetch` + `ReadableStream` 自己解析 SSE（能带请求头、能自己决定怎么重连）vs 浏览器的 `EventSource`
  （自动重连、自动带 Last-Event-ID，但不能带请求头，**收到非 200 就永久关闭**）
- **重连不丢不重**：记住最后一个事件 id，断开后带 `Last-Event-ID` 重连；reducer 丢掉 id 不大于已处理的事件（重放的）
- **按帧合并**（requestAnimationFrame）：一秒几百个 token，每个都触发一次 React 渲染没必要，攒到下一帧一起更新
- **HTTP/1.1 每个域名最多约 6 个连接**：每个 SSE 占一个，开多个任务页就会把同源的其他请求（包括页面本身）卡住
- **无障碍**：回答区域不要逐 token 朗读；用一个 `role="status"`（`aria-live="polite"`）的一句话说明"现在在做什么"，
  回答区域流式期间 `aria-busy`

## 不需要关心的

- Markdown 渲染（18d）、证据表组件（18e）：本节回答先按纯文本显示
- HTTP/2：要 TLS，本机开发不配；只需要知道它没有 6 个连接的限制

## 练习

1. 手写事件类型和 SSE 解析器（chunk 在行中间断开、`\r\n`、多行 data、注释），用 vitest 测"无论怎么切分结果都一样"
2. 写 reducer：时间线（模型调用 / 工具调用和结果）、流式文字只显示"正在作答的那次模型调用"、审批请求、失败、结束；
   测"逐个应用和一批应用结果相同""重放的事件被忽略""不修改旧状态"
3. 写 hook：fetch 流 + 手写重连（退避）；EventSource 经 BFF；EventSource 直连后端（stream token）
4. 在真浏览器里比：按帧合并 vs 每个事件一次更新；后端 kill -9 再重启时三种方式各自能不能接上；开 4-7 个任务页后再开一个页面

## 提示

- `?transport=fetch|eventsource|direct`、`?render=frame|each` 切换实现，默认值就是上线的实现
- 直连后端要 CORS 白名单（`SERVICE_CORS_ORIGINS`）和 `NEXT_PUBLIC_BACKEND_URL`（构建时写进浏览器 JS——后端地址不是秘密）
- 本机缓存的 Chromium 148 比 Playwright 1.66 默认的 160 旧，用 `executablePath` 指过去；没有从外网下载浏览器

## 讲给我听（检查题）

1. 为什么界面状态用 reducer，而不是收到每个事件就直接改 DOM 或各自 `setState`？
2. 后端重启时，fetch 方式接上了，EventSource 经 BFF 却没接上。具体卡在哪一步？
3. 直连后端时，后端重启后为什么 token 失效？固定签名密钥之后还会在什么情况下失效？
4. "每个事件一次更新"在这次实验里没有造成卡顿，那按帧合并还有必要吗？
5. 用户开了 7 个任务页，第 7 个打不开。有哪些办法？
