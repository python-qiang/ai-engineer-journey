# 推测边(inferred)的常见误配

调用图按方法名或类型注解推测接收者类型, 下面几类在 httpx 里经常是误配, 写"推测影响"时逐条核对:

| 模式 | 例子 | 实际调用的是 |
|---|---|---|
| 生成器的 `.send()` | `flow.send(response)`、`auth_flow.send(...)` | Python 生成器协议, 不是 `Client.send` |
| 字符串 / 字节的 `.join()` | `", ".join(...)`、`b"".join(...)` | `str.join` / `bytes.join`, 不是 `URL.join` |
| `.read()` / `.close()` | `response.read()`(接收者类型未知) | 可能是 `Request.read` 或 `Response.read`, 要看上下文变量来自哪里 |

核对方法: 用 `read_source` 读调用方, 看接收者变量是怎么来的(参数注解、赋值语句)。确认是误配的边从影响范围里排除, 并在报告里写明排除理由。
