# 第 4 周笔记：Function Calling 纯手写

> 原始输出在 `devenv_temp/test_results/week04/`（不入库）。下面的结论只对这几个模型、这几个问题成立。

## 0. 开课探测（2026-12-09）

对 7 个免费模型（qwen4-max、kimi-k3.1-pro、deepseek-v4.1-flash-1017、qwen4-35b-a3b、两个 tongyi-xiaomi、deepseek-v4.1-flash）和本地 qwen2.5:1.5b、qwen3:4b 发同样的请求：

| 能力 | 结果 |
|---|---|
| 接受 `tools` 参数 | 全部接受，都能返回 tool_calls |
| 流式 tool_calls | 云端：第一片带 `id`、`name`、空 `arguments`，后面每片只有 `index` + `arguments` 片段；Ollama 一片给全 |
| 并行调用（一句话问天气和股价） | 全部一次返回两个调用 |
| `parallel_tool_calls=False` | qwen4 / deepseek 执行（只返回一个），kimi 不执行 |
| `strict: true`（写在 function 里） | 4 个模型都接受不报错；是否真的按 schema 约束解码没有验证 |
| thinking + 工具 | 4 个模型第二轮带不带 `reasoning_content` 都能正常回答 |
| 协议错误（漏 tool 消息、错 id） | 百炼都不报错（见 §1.3） |

`tool_choice` 的结果见 §1.2。

## 1. 01a 通信流程

### 1.1 时序图

```mermaid
sequenceDiagram
    participant U as 用户
    participant P as 你的程序
    participant M as 模型 API
    U->>P: 北京天气怎么样?
    P->>M: messages=[user] + tools=[get_weather 说明书]
    M-->>P: assistant: tool_calls=[{id, name: get_weather, arguments: '{"city":"北京"}'}]
    Note over P: 解析 arguments(JSON 字符串)<br/>执行本地函数 get_weather("北京")
    P->>M: messages=[user, assistant(tool_calls), tool(tool_call_id, content)]
    M-->>P: assistant: content="北京晴, 25°C..."
    P->>U: 最终回答
```

要点：模型只负责"决定调什么、传什么"，执行永远在你的程序里；第二次请求必须把 assistant(tool_calls) 原样带上，tool 消息用 `tool_call_id` 对上号。

Part A 实测（qwen4-35b-a3b）：非流式 `tool_calls[0].function.arguments` 是字符串 `"{\"city\": \"北京\"}"`，不是对象；流式拼出来的 name 和参数和非流式一致；第二轮 prompt_tokens 从 183 涨到 241（多了 assistant + tool 两条消息）。

### 1.2 tool_choice：参数不等于行为

工具 get_weather + get_stock_price，3 个问题（问天气 / 问股价 / "介绍一下你自己"），每格是 3 个问题里约束被满足的次数：

| 模型 | auto | none | required | 指定 get_stock_price |
|---|---|---|---|---|
| qwen4-max、kimi-k3.1-pro、两个 deepseek、qwen4-35b-a3b | 3/3 | 3/3 | 3/3 | 3/3 |
| tongyi-xiaomi-analysis-pro / -flash | 3/3 | 1/3 | 2/3 | 1/3 |
| qwen2.5:1.5b（本地） | 3/3 | 1/3 | 2/3 | 1/3 |

- **auto 全部 3/3**：该调就调、不该调（介绍自己）就不调。3 个问题太简单，这只说明基本能力没问题，选择准确率在 02a / 05a 用更难的题测
- **tongyi-xiaomi 和本地 1.5B 不执行 tool_choice**：`none` 照样调用，`required`/指定函数在不需要工具时就不调，问天气时指定股票工具也照样调天气。三者表现一模一样，像是直接忽略了这个参数（推测，未查文档）
- **强制调用就会编参数**：问"介绍一下你自己"时，执行 tool_choice 的 5 个模型全部调用了工具，参数是编的（`city="北京"`、`symbol="AAPL"`）；`required` 下有 3 个模型把两个工具都调了；deepseek-v4.1-flash-1017 在指定股票工具时一次编了 8 个股票代码（AAPL、TSLA、NVDA、MSFT...）。kimi 在强制调用时还同时输出了一段自我介绍
- 结论：`required`/指定函数只适合"这一步一定要调这个工具"的场景（例如流程里专门负责抽取的一步），不能用来"提醒模型多用工具"；用了也要检查返回，因为有的模型会忽略它

### 1.3 协议错误：百炼不报错，模型悄悄答错

| 坏历史 | API | 模型的回答 | check_tool_protocol |
|---|---|---|---|
| 正常 | 接受 | 晴 25°C | ok |
| 漏掉 tool 消息（直接接 user"继续"） | 接受 | "抱歉，我无法提供北京当前的实时天气" | 报错 |
| tool_call_id 写错 | 接受 | 晴 25°C（照样用了结果） | 报错 |
| tool 消息插在 user 后面 | 接受 | 晴 25°C | 报错 |

- 漏消息时模型不会提示"你没给我结果"，而是改口说自己查不了——线上看起来像模型能力问题，其实是程序 bug
- id 写错时模型照用结果，看起来它（至少这个模型）没有核对 id，只看位置（推测）；并行调用时如果结果顺序和 id 都错了，就会把 A 的结果当成 B 的（这一点没有专门实验）
- OpenAI 官方接口对这几种情况会返回 400（据文档和经验，本项目未实测）。换厂商时这类差异会让"在 A 家能跑"的代码在 B 家报错，或者反过来
- 所以 `framework/tools.py` 的 `check_tool_protocol` 在发送前检查，04a 的 Agent 循环每轮都调用它

### 1.4 检查题参考答案

1. 模型没有执行任何东西，它只返回了"建议调用 get_weather，参数 city=北京"。函数是在你的程序里、由你的代码执行的；你也可以选择不执行（比如需要用户确认时）。
2. tool 消息只有 `tool_call_id` 和结果，模型要靠前面那条 assistant(tool_calls) 才知道"这个 id 是我问的哪个函数、什么参数"。只发 tool 消息在 OpenAI 会报 400；在百炼不报错，但模型缺了上下文，回答可能错。
3. 后续分片只带 `index` 不带 `id`，按 id 合并会找不到归属，arguments 片段丢失。两个并行调用时 index 是 0 和 1，按 index 才能把各自的片段拼到各自的调用上。
4. 模型会编一个参数去调工具（实测 5 个模型都这样），然后你执行了一个毫无意义的查询。适合用在流程中"这一步必须产出这个工具的参数"的地方，比如把 Function Calling 当作结构化抽取用。
5. 模型会把 A 的结果当成 B 的结果来回答，而且不会报错（实测 id 错了模型照样用结果）。防法：用 `tool_call_id` 而不是列表顺序来对应结果，发送前用 `check_tool_protocol` 检查，03a 的 dispatcher 按 id 生成 tool 消息。
