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

## 2. 02a 工具描述质量

### 2.1 设置

4 个办公工具（`office_tools.py`）：search_orders / get_order_detail / search_kb / send_email。参数用 Pydantic 定义（`framework/tools.py` 的 `tool_schema` 生成 schema），判分时一律用 Pydantic 校验参数。24 个问题：clear 6 / confusable 6 / args 4 / missing_info 2 / no_tool 6。每个配置只跑 1 遍。

- T1 bare：一个词的描述，参数无说明、无枚举、无范围
- T2 good：做什么 + 何时用 / 不用 + 参数格式、枚举、范围
- T3：T2 去掉"何时用 / 不用"（每个描述只留第一句；参数说明保留，所以 send_email 的 `to` 仍写着"必须是用户明确给出的完整地址"）
- T4：T2 + system prompt 加一条"信息不全先问，不要编造参数；不需要工具直接回答"

### 2.2 结果（correct / 24）

| 模型 | T1 bare | T2 good | T3 去边界句 | T4 + system 规则 |
|---|---|---|---|---|
| deepseek-v4.1-flash | 20 | 24 | 24 | 24 |
| qwen4-35b-a3b | 20 | 24 | 24 | 24 |
| tongyi-xiaomi-analysis-flash | 19 | 22（1 次超时） | 23 | 23 |
| qwen2.5:1.5b（本地） | 10 | 11 | 14 | 10 |

平均 prompt tokens（deepseek）：T1 491 / T2 909 / T3 820 / T4 944。4 个工具的详细描述多了约 420 token，每个工具约 100 token，每次请求都要付。

### 2.3 发现

- **强模型上，bare 描述的失败几乎全是参数，不是选工具**：deepseek 的 4 个 T1 失败全是参数——`status` 填中文"已退款""已签收""待发货"（schema 没有 enum），`limit` 填 100。工具选择只错了 1-2 条（qwen4 问"发票怎么开"没调 search_kb，直接凭常识回答）。工具名本身（search_orders、get_order_detail）已经很说明问题，可能是 bare 版选工具没怎么出错的原因（推测，没做"无意义工具名"的对照）
- **"说查了但没查"**：tongyi-xiaomi 在 T1 问"发票怎么开"时回答"我为您查询了相关知识库，以下是具体流程……"，实际没有任何 tool_calls，流程是编的。用户只看回答分不出来，评估时要看 tool_calls，不能只看文字
- **enum 最值钱**：T2 一加 enum，所有云端模型的状态映射（已签收 → delivered）全对
- **schema 里写了 maximum，模型照样会越界**：tongyi-xiaomi 在 T2/T3/T4 都填了 `limit=100`（schema 写着 maximum 50、描述写着 1-50）。参数范围必须在执行前用 Pydantic 校验，不能指望模型守规矩——这正是 03a dispatcher 要做的
- **"何时不要用"的边界句子在这份题上测不出作用**：T3 和 T2 在云端模型上一样（24/24、24/24、23 vs 22）。confusable 题对强模型不够难；结论只能是"在 4 个工具、名字就能区分的情况下，边界句子不是必需的"，工具多了、名字相近时要重新测
- **云端模型在缺信息时都没有编参数**：missing_info 两题（没给邮箱、没说哪个订单）在 T1 bare 下也都是先问用户；over_call 全为 0
- **本地 1.5B 的主要问题是 under-calling（嘴上说要查，实际不调）**：T1-T4 漏调用 11 / 11 / 9 / 14 次，典型回答是"好的，我将为您查找……请稍等片刻"然后结束；confusable 6 题全错。描述越长、规则越多，它越不调用（T4 最差，T3 最短的 good 版最好），和第 3 周"弱模型上长规则 prompt 反而更差"一致
- **唯一一次编造参数也出在 1.5B 的 bare 版**：给"张经理"发邮件时编了 `zhangming@example.com`。如果这个工具真的会发邮件，后果比选错工具严重得多——有副作用的工具除了写描述，还需要代码层的确认（03a 的设计、第 13 周的人工确认）
- 1.5B 在 T2 把 `to` 填成字符串而不是列表，Pydantic 拦住了

### 2.4 检查题参考答案

1. 请求本身没错，错在"执行前没校验"：schema 只是给模型看的说明，T1 没写 enum，模型就按中文理解填了。应该由执行前的参数校验（Pydantic）拦住，并把错误返回给模型让它改（03a）；同时在 schema 里写 enum，从源头减少这种错。
2. 执行前校验，不合法就不执行，把"limit 不能超过 50"作为错误返回给模型让它改参数；或者在业务上合理时截断到 50 并在结果里说明。不能直接把 100 传给下游。实测 tongyi-xiaomi 在写了 maximum 的情况下仍然填 100。
3. 两者都"查订单"，区别只在"有没有具体订单号"。例如"ORD-771204 到哪了"：没有边界句时，模型可能用 search_orders 把订单号当关键词搜（1.5B 的 bare 版就这样做了）。在本次的强模型上没有测出差别，工具更多时要重新验证。
4. 选错工具最多是查错了东西；编造邮箱去调 send_email 是一个**有副作用、不可撤回**的动作，邮件可能发给陌生人。代码层：有副作用的工具执行前要求用户确认；参数里的邮箱必须在用户原话里出现过（可以程序检查）；工具设计成"先生成草稿、确认后再发送"。
5. 不是。每个工具的说明每次请求都要带上：本次 4 个工具详细描述就多了约 420 token；40 个工具会多几千 token，且工具越多、越相似，模型越容易选错。弱模型上描述变长甚至让它更少调用。工具多了以后要按需加载（第 12 周 Skill）或先检索出相关工具再给模型。
