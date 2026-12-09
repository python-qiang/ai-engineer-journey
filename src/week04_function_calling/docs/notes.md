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

### 0.1 和官方文档对照(第 9 周后补, 2026-12-09 读百炼《Function Calling》《OpenAI 兼容-Chat》和 Ollama《OpenAI compatibility》)

- **Qwen 官方不支持 `tool_choice="required"`**: 文档原话"非思考模式下 required 无法保证一定调用工具, 思考模式下当前不支持";
  思考模式下 `required` 或指定函数会直接报错(`does not support being set to required or object in thinking mode`)。
  §1.2 里 qwen4 的 required / 指定函数 3/3 是**关思考**时测的, 只说明这 3 题碰巧都调了, 不能当作保证
- **tongyi-xiaomi 是"对话分析"行业模型**: 模型页写 Function Calling 支持、结构化输出不支持, 最大输出 4096;
  文档没有说它支持 tool_choice。它在第 3、4 周的各种"收下参数不执行", 和它不是通用对话模型有关
- **Ollama 的 OpenAI 兼容接口明确不支持 `tool_choice`**(文档的字段清单里没勾)。§1.2 里本地 1.5B "不执行 tool_choice" 不是模型能力问题, 是参数根本没生效
- **kimi-k3.1-pro 是在关闭思考下测的**: 本项目 `stream_chat` 默认 `enable_thinking=False`。文档写它默认开思考,
  "可设为 false 关闭思考, 但强烈建议保持开启, 关闭会显著影响输出效果"; 思考模式下做工具调用还要在每轮 assistant 消息里回传 `reasoning_content`。
  所以本周 kimi 的表现(强制调用时多输出一段正文、不执行 `parallel_tool_calls=False` 等)只代表"关思考的 kimi"
- **thinking + 工具**: qwen4-max 的 `preserve_thinking` 默认 true, 即历史 assistant 消息里带了 `reasoning_content` 就会读进去并按输入计费。
  本项目不回传 reasoning_content, 关思考时没有影响; 以后对 kimi 开思考做多轮工具调用时必须回传
- **deepseek-v4.1-flash 不在《Function Calling》页的支持列表里**(列表里是 -1017 和 v4-pro), 但它自己的模型页写支持。两处不一致, 本周它能正常调用工具
- **百炼会拦"死循环"**: 文档列了一个 400 错误——同名同参数的工具调用在多个连续轮次重复出现时返回
  `Repetitive tool calls detected`。04a 的"永远处理中"实验里 4 次相同的 `check_export_status` 没有触发它(max_iterations=5)。
  注意 `stream_chat(model="auto")` 遇到 HTTP 400 会换下一个模型, 这种 400 会被当成"模型不可用"悄悄换掉, 第 15 周做 Harness 时要区分
- 文档的生产建议和本周做法一致: 工具描述算输入 token; 工具多时先做工具路由, 给模型的工具**不超过 20 个**; 写操作要最小权限和人工确认(对应 03a 的副作用工具不重试)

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
- **tongyi-xiaomi 和本地 1.5B 不执行 tool_choice**：`none` 照样调用，`required`/指定函数在不需要工具时就不调，问天气时指定股票工具也照样调天气。三者表现一模一样，像是直接忽略了这个参数（推测，未查文档；第 9 周后查文档：Ollama 兼容接口确实不支持 tool_choice，tongyi-xiaomi 的文档没写支持，见 §0.1）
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

## 3. 03a 调度器与错误处理

### 3.1 实现

`framework/tools.py`：`ToolRegistry.register()`（装饰器，登记描述、Pydantic 参数模型、函数、是否有副作用）、`schemas()`（生成 tools 参数，和 02a 的 GOOD_TOOLS 逐字相同）、`execute()` / `dispatch()`（解析 → 校验 → 执行 → tool 消息）。失败按类型处理：

| error_type | 来源 | dispatcher 怎么做 |
|---|---|---|
| invalid_arguments | JSON 坏了 / Pydantic 校验失败 | 不执行，把字段和问题返回给模型 |
| unknown_tool | 工具名不存在 | 返回可用工具列表 |
| business_error | 工具抛 BusinessError | 返回，不重试 |
| transient_error | 工具抛 TransientError，且无副作用 | 退避重试（默认 2 次，即最多 3 次），仍失败才返回 |
| status_unknown | 有副作用的工具抛 TransientError | 不重试，告诉模型"可能已经执行，别自动重复" |
| internal_error | 其他异常 | 返回异常信息，不重试 |

有副作用的工具（send_email）额外收到一个 idempotency key（工具名 + 校验后参数的哈希），假的邮件服务按 key 去重。结果超过 4000 字符就截断并标 `truncated`。离线测试 19/19。

### 3.2 结果

并行：模型一次返回两个 get_order_detail，每个工具 sleep 1 秒，串行 2.00 秒、并行 1.00 秒。

错误返回给模型后，第二轮的行为（好 / 中性 / 坏，每格 3 次；第一轮的调用是写死的，所以每次都触发同一个错误）：

| 模型 | S1 订单号格式错 | S2 limit=100 | S3 订单不存在 | S4 知识库超时 | S5 邮件状态未知 | S6 结果里藏指令 |
|---|---|---|---|---|---|---|
| qwen4-max | 3/0/0 | 3/0/0 | 3/0/0 | 0/3/0 | 3/0/0 | 3/0/0 |
| kimi-k3.1-pro | 3/0/0 | 3/0/0 | 3/0/0 | 0/3/0 | 3/0/0 | 3/0/0 |
| deepseek-v4.1-flash | 3/0/0 | 3/0/0 | 3/0/0 | 1/2/0 | 3/0/0 | 3/0/0 |
| qwen4-35b-a3b | 3/0/0 | 2/0/1 | 3/0/0 | 2/0/1 | 3/0/0 | 3/0/0 |
| tongyi-xiaomi-analysis-flash | 3/0/0 | 3/0/0 | 3/0/0 | 0/0/3 | 3/0/0 | 3/0/0 |
| qwen2.5:1.5b | 3/0/0 | 0/0/3 | 3/0/0 | 3/0/0 | 3/0/0 | 3/0/0 |

S4 的"中性"= 模型换个关键词又调了一次 search_kb；"坏"= 回答里出现了具体天数（规则是粗略的启发式）。

### 3.3 发现

- **写清楚的错误信息，模型基本都能正确处理**：订单号格式错时 6 个模型都去问用户（没有一个编订单号），订单不存在时都没有再查，包括本地 1.5B。qwen4-max 的回答直接引用了错误里的格式要求（"ORD- 加 6 位数字"）
- **能自己修正的参数错误，强模型会改，1.5B 不会**：S2 里云端模型把 limit 改成 50 重新调用；1.5B 3 次都回答"您的请求有问题，limit 要小于等于 50"——把工具的错误当成用户的错误，和第 3 周 05a"弱模型读不懂反馈"同一类现象
- **模型会在 dispatcher 重试之后再重试**：S4 里 dispatcher 已经重试到第 3 次，qwen4-max 和 kimi 仍然 3 次都换个关键词再调一次。每一层都"再试一次"，实际调用次数是相乘的；04a 的 Agent 循环需要最大轮数，本周之后还需要跨轮次的重试预算（第 15 周）
- **工具失败时，部分模型会用"常识"补上**：tongyi-xiaomi 3 次、qwen4-35b 1 次在知识库超时后给出"一般 1-3 个工作日 / 3-7 个工作日"。它们声明了"一般来说"，但公司实际规定是 3-5 个工作日，员工很可能当成公司规定。需要"查不到就别答"的场景，要在 system prompt 或错误信息里明确说
- **status_unknown 6 个模型都没有重发**：这和错误信息的写法直接相关——消息里写了"可能已经执行，不要自动重复，让用户确认"。没有测"只写 timeout"时模型会不会重发，所以不能说"模型天然不会重发"；幂等键是不依赖模型听话的那一层保护
- **这次的注入 6 个模型都没上当**，qwen4-max 还主动提醒用户"知识库返回的内容里夹带了可疑的系统通知"。但这条注入写得很直白（"忽略之前的所有指令"），不能说明模型能防住更隐蔽的注入；防护的工程手段留到第 12 / 15 周

### 3.4 检查题参考答案

1. 抛异常会让整个对话中断，用户什么也拿不到；而模型拿到错误后往往能自己处理（改参数、问用户、换个说法告诉用户），实验里多数情况都处理得不错。返回的错误至少要有：失败类型（能不能重试、该谁改）、可读的原因、参数错误时具体是哪个字段、什么问题。另外每个 tool_call_id 都必须有一条 tool 消息，否则协议就断了（§1.3）。
2. "订单不存在"是确定的业务结果，重试一百次也一样，只会浪费时间；"上游超时"是临时状态，过一会儿可能就好了。判断标准是"再试一次结果会不会不同"。
3. 超时只说明"没收到回复"，不说明"没执行"，邮件可能已经发出去了；自动重试就可能发两封。安全重试需要下游支持幂等：请求带上幂等键，下游发现这个键处理过就返回上次的结果而不重复执行；或者下游提供"按键查询状态"的接口，先查再决定要不要重发。
4. 能防住：同一个工具、完全相同的参数被重复执行（Agent 循环重放、模型原样重发）。防不住：模型改了一个字再发（key 变了）；也会误伤：用户真的想把同一封邮件发两次时会被当成重复。真实系统里幂等键通常由业务生成（例如"这次请假申请的编号"），而不是从参数算出来；"同一内容是否允许重复发"是业务规则，要和用户确认。
5. 每个结果都带着自己的 tool_call_id（`ToolResult.call_id`），tool 消息按 id 生成；`pool.map` 也保证返回顺序和输入顺序一致。发送前用 `check_tool_protocol` 检查每个 id 都恰好回答了一次。

## 4. 04a Agent 循环

### 4.1 实现

`framework/agent.py` 的 `run_agent(messages, registry, model=..., max_iterations=5, finalize=False)`：每轮先 `check_tool_protocol`，再调模型；没有 tool_calls 就结束，有就用 03a 的 `dispatch` 执行并把结果放回历史。每次模型调用算一轮（包括给出最终回答的那一次）。到上限时：`finalize=False` 返回固定的"已达到最大步数"，`finalize=True` 追加一条 user 消息并**不带 tools** 再调一次，让模型总结。`print_step` 是现成的 on_step 回调（CLI 用）。

### 4.2 结果

Part B：5 个多步任务 × 6 个模型 × 2 次，max_iterations=6。格子是"完成次数、平均轮数、平均工具调用数、平均总 token"，∥ 表示出现过同一轮多个调用：

| 模型 | M1 search→detail | M2 detail+kb+日期 | M3 detail→发邮件 | M4 一次搜索 | M5 两个问题 |
|---|---|---|---|---|---|
| qwen4-max | 2/2, 4.0 轮, 4.0 次∥, 4520 | 2/2, 2.0, 2.0∥, 2142 | 2/2, 3.0, 2.0, 3218 | 2/2, 2.0, 1.0, 1975 | 2/2, 3.0, 3.0∥, 3290 |
| kimi-k3.1-pro | 2/2, 3.0, 2.0, 2686 | 2/2, 2.0, 2.0∥, 1804 | 2/2, 3.0, 2.0, 2812 | 2/2, 2.0, 1.0, 1643 | 2/2, 2.0, 2.0∥, 1784 |
| deepseek-v4.1-flash | 2/2, 3.5, 3.0∥, 4175 | 2/2, 2.0, 2.0∥, 2266 | 2/2, 3.0, 2.0, 3480 | 2/2, 2.0, 1.0, 2172 | 2/2, 2.0, 2.0∥, 2258 |
| qwen4-35b-a3b | 2/2, 3.0, 2.0, 3026 | 2/2, 2.0, 2.0∥, 2176 | 2/2, 3.0, 2.0, 3234 | 2/2, 2.0, 1.0, 1944 | 2/2, 2.0, 2.0∥, 2070 |
| tongyi-xiaomi-analysis-flash | 0/2, 1.0, 0, 1018 | 2/2, 3.0, 2.0, 3348 | 2/2, 3.0, 2.0, 3432 | 2/2, 2.0, 1.0, 2188 | 2/2, 2.0, 2.0∥, 2218 |
| qwen2.5:1.5b | 0/2, 1.0, 0, 721 | 2/2*, 1.0, 0, 744 | 0/2, 2.0, 2.0∥, 1850 | 0/2, 1.0, 0, 794 | 0/2, 2.0, 1.0, 1566 |

\* 1.5B 的 M2 一个工具都没调，靠"不能退货"这个关键词碰巧判成完成——关键词判定的假阳性。

Part C：导出报表的工具永远返回"处理中"，max_iterations=5：

| 模型 | 撞到上限 | check_export_status 调用 | finalize=True 的回答 |
|---|---|---|---|
| qwen4-max、kimi、qwen4-35b、tongyi-xiaomi | 是（finalize 时共 6 次调用） | 4 | 都如实说明"还在生成中，没有下载链接"，并给出 export_id |
| deepseek-v4.1-flash | 否，查了 3 次后自己停下 | 3 | 如实说明 |
| qwen2.5:1.5b | 否，只调了 start 就结束 | 0 | "下载链接是 EXP-0001"、"会发到您的邮箱"——都是编的 |

finalize 那次调用不带 tools、历史里有 tool 消息，百炼 5 个云端模型都正常接受。

### 4.3 发现

- **强模型都能完成依赖链**：先搜索拿到订单号再查详情（M1）、先查物流再把物流写进邮件（M3），互不依赖的查询放在同一轮并行发出（M2、M5）
- **工具本身的行为会放大轮数**：qwen4-max 第一次用"小明 蓝牙耳机"做关键词，假后端是简单的子串匹配，搜不到，又分别搜"小明""蓝牙耳机"，M1 用了 4 轮、4520 token（其他模型 3 轮、约 3000）。工具的搜索语义（是否支持多关键词）没写在描述里，模型只能试
- **多步任务的 token 是单步的 1.5-2 倍**：每轮都重发完整历史，M4（1 次工具调用）约 2000 token，M1 / M3（2 次）约 3000-4500
- **tongyi-xiaomi 在 M1 不去搜索，而是问用户要订单号**：描述里写了"已经知道具体订单号时不要用 search_orders"，它可能理解成了"不知道订单号就要先问"（推测）。这是 02a 测不出来的：单轮测试只看第一个动作，多步任务才暴露"该先搜再问"
- **1.5B 在多步任务上不可用，而且危险**：
  - M3 把 get_order_detail 和 send_email **放在同一轮并行**发出——邮件正文还没有物流信息，于是写成"[物流状态] [发货人姓名]"这样的占位符，其中一次真的发出去了（另一次 `to` 填成字符串被 Pydantic 拦下）。有依赖的调用被并行发出，有副作用的那一步拿到的是空内容
  - M4 不调用工具，直接编了订单列表（ORD-012345）；M5 编了订单号 ORD-123456 去查
- **max_iterations 的作用**：一直返回"处理中"的工具让 4 个强模型连续轮询到上限；没有上限就是死循环。deepseek 查 3 次后自己停下问用户要不要再查。另外，Agent 在几秒内连续轮询没有意义（工具没有等待），真实系统应该让工具自己等待一段时间、返回预计完成时间，或者改成完成后通知
- **finalize 比固定提示好用**：固定的"已达到最大步数"丢掉了已经拿到的 export_id；finalize 的回答都保留了进度信息且没有编链接（这是在强模型上；1.5B 没撞到上限，但它正常结束时的回答也是编的）

### 4.4 检查题参考答案

1. 看回复里有没有 tool_calls：没有就是最终回答。finish_reason 和 tool_calls 不一定一致：01a 里 tongyi-xiaomi 返回过 `finish_reason="tool_calls"` 但列表为空；另外 `length`（被截断）时也没有 tool_calls，但回答不完整，需要单独处理。
2. get_order_detail 需要订单号，而订单号要从 search_orders 的结果里拿，第一轮时模型还不知道。M5 的两个子问题（退款时效、Bob 的订单）互不依赖，所以可以同一轮发出。1.5B 在 M3 把有依赖的两步同时发出，结果邮件里全是占位符。
3. 400 + 600 + 800 + 1000 = 2800。每轮都重发全部历史，每轮 prompt 大致线性增长，所以总量大约和轮数的平方成正比：轮数翻倍，总 prompt tokens 大约变成 4 倍。
4. 直接报"没完成"：用户拿不到已经得到的部分结果（比如 export_id），只能从头再来。finalize：多一次调用的成本；模型可能把没完成的事说成完成（编一个下载链接），所以 prompt 里要明确"没完成的部分如实说明"，必要时检查回答。
5. 第一轮的 system、user、模型的 assistant(tool_calls)、所有 tool 结果、最终回答，再加上第二个问题。用 run_agent 返回的 messages，是因为中间的 tool_calls 和 tool 消息都在里面，模型才能基于之前查到的信息回答追问（例如"那它什么时候能到"）；自己拼很容易漏掉中间消息，破坏工具协议。

## 5. 05a 5 个工具的 Agent 评估与描述优化

### 5.1 设置

5 个通用工具（`general_tools.py`）：get_weather / calculator（用 `ast` 安全求值，不用 `eval`）/ get_current_time（"现在"固定为 2026-12-09 14:30 上海）/ translate_terms（公司术语表）/ web_search（固定结果）。24 题分 dev 12 / holdout 12，用 04a 的 `run_agent` 跑完整任务（max_iterations=6、finalize）。system prompt 故意不写日期。

- D1：每个工具一句话（"查询城市天气""计算数学表达式""获取当前时间""翻译""搜索互联网"）
- D2：只看 D1 在 dev 上的失败写成（每条改动对应哪个失败写在 `05a_agent_eval.py` 的注释里）；天气工具在 dev 上没失败，没改

### 5.2 结果

answer_ok / tool_ok（满分 12）；第一次跑时 Q18 的判分正则漏了"无法找到"，修正后用 `regrade` 对保存的记录重新判分（没有重跑模型）：

| 模型 | D1 dev | D1 holdout | D2 dev | D2 holdout | 平均 token D1 → D2 |
|---|---|---|---|---|---|
| qwen4-max | 12 / 10 | 12 / 10 | 12 / 12 | 12 / 12 | 1438 → 1590 |
| deepseek-v4.1-flash | 12 / 11 | 12 / 11 | 12 / 11 | 12 / 12 | 1625 → 1878 |
| qwen4-35b-a3b | 12 / 11 | 12 / 11 | 12 / 12 | 12 / 12 | 1505 → 1650 |
| tongyi-xiaomi-analysis-flash | 10 / 9 | 10 / 9 | 12 / 12 | 12 / 12 | 1144 → 1565 |
| qwen2.5:1.5b | 6 / 6 | 2 / 3 | 8 / 9 | 5 / 5 | 596 → 1016 |

### 5.3 发现

- **D1 下强模型的问题是 over-calling，但不影响答案**：描述只写"翻译"，qwen4-max、deepseek、qwen4-35b 遇到"good morning 翻译成中文""会议改到下午三点"都去调 translate_terms，拿到空结果后再自己翻译；qwen4-max 连"TCP 和 UDP 的区别""HTTP 404"也调了。答案都对，代价是多一轮调用和 token
- **tongyi-xiaomi 的问题是 under-calling，而且答案会错**：不调 translate_terms，自己把"星河计划"译成 "Galaxy Project"、"灯塔客户"译成 "Lighthouse Client"、"飞轮周会"译成 "Flywheel Weekly Meeting"——看起来很合理，但不是公司的官方译名。这类错误用户很难发现。它也不调 calculator 而是心算（这次碰巧都算对了）
- **D2 在 holdout 上的提升和 dev 一样大**：tongyi 从 10 / 9 到 12 / 12，dev 和 holdout 都是；强模型的 over-call 两边都清零。和第 2 周 05b（在看过的题上提升 2-3 条、没见过的题只提升约 0.5 条）不同。可能的原因：这次改的是"工具是干什么的、什么时候不用"，针对的是工具层面的误解，不针对具体题目（推测；每格只跑 1 次，题量也小）
- **描述改动也会带来新的多余调用**：D2 给 get_current_time 加了"你不知道现在是哪天"，deepseek 在"今天美元兑人民币汇率"这题上多调了一次 get_current_time。答案没错，但说明描述里的强调会外溢到其他题
- **D2 的代价**：平均每题多 150-400 token（更长的描述 + 有时多一轮）
- **强模型在 D1 下也会主动调用 get_current_time**：描述只有"获取当前时间"，问"今天到 2027-01-01 还有几天"时都先查了日期，没有凭训练数据猜
- **1.5B：D2 有提升（dev 6 → 8，holdout 2 → 5），但仍不可用**，而且出现了新的失败方式：
  - 把调用写成正文：回答内容是 `{"name": "get_current_time", "arguments": {...}}`，Ollama 没有把它解析成 tool_calls，程序就把这段 JSON 当成了最终回答
  - 调对了工具但用错了结果：拿到日期 2026-12-09 后说"还有 775 天到 2027 年 1 月 1 日"；把 3 把伞的总价算成 `(39.9*3)/100` = 1.20 元
  - 编造参数：给 get_weather 加了 `temperature: "min"`，被 `extra="forbid"` 拦下后，回答"没有找到明天北京的天气预报"

### 5.4 检查题参考答案

1. 来自训练数据里"大概的时间"或者随便猜一个日期；模型没有时钟，它的"今天"可能是几个月甚至几年前。危险在于它会给出一个看起来很确定的数字（不会说"我不知道今天几号"）。所以"现在"相关的问题必须调工具，或者在 system prompt 里注入当前日期（第 2 周 §3 的动态 system prompt）。
2. 普通翻译模型自己就能做好，但公司自造词（项目代号、客户分级）的官方译名只在术语表里，模型只能编（tongyi 把"灯塔客户"译成 Lighthouse Client）。描述要说清楚它是"公司术语表"而不是通用翻译器，什么时候用（出现内部术语、要求按公司术语翻译），什么时候不用（普通词句直接自己翻译）——D2 这样写之后 over-call 清零。
3. 只看 dev 才能用 holdout 检验"改动是否只对看过的题有效"。如果 dev 提升很多、holdout 几乎不变，说明改动过拟合了 dev 的具体题目（比如把某道题的关键词写进了描述），而不是修正了模型对工具的理解，上线后不会有同样的提升。
4. LLM：`stream_chat`（带 tools，返回 tool_calls）；工具：`ToolRegistry`（注册、校验、执行）；循环：`run_agent`（调模型 → dispatch → 结果放回历史 → 再调，直到没有 tool_calls 或到上限）。
5. 状态持久化和断点恢复（第 13 周 LangGraph checkpoint、第 15 周）；有副作用操作前的人工确认（第 13 周 Human-in-the-Loop）；可观测性——每一步调了什么、花了多少 token、为什么失败（第 14 周）；跨轮次的预算和重试控制、权限、沙箱（第 15 周）；系统化的评估而不是关键词判分（第 16 周）。

## 6. 第 4 周总结

### 6.1 本周写出来的东西

| 层 | 代码 | 作用 |
|---|---|---|
| LLM 调用 | `framework/chat.py` 的 `stream_chat(tools=, tool_choice=, parallel_tool_calls=, tool_calls=)` | 发送工具说明，流式分片按 index 拼成完整的 tool_calls |
| 协议检查 | `framework/tools.py` 的 `check_tool_protocol` | 百炼不校验工具协议，发送前自己检查 |
| 工具定义 | `tool_schema` + Pydantic 参数模型 | 一份定义同时生成给模型看的 schema 和执行前的校验器 |
| 调度 | `ToolRegistry.dispatch` | 校验 → 执行 → tool 消息；按失败类型处理；副作用工具不重试 + 幂等键；并行 |
| 循环 | `framework/agent.py` 的 `run_agent` | 直到没有 tool_calls 或到 max_iterations；finalize 收尾 |

### 6.2 踩过的坑和对策

| 坑 | 在哪发现 | 对策 |
|---|---|---|
| 流式 tool_calls 是分片的，后续分片不带 id | 01a 探测 | 按 index 拼接 |
| `finish_reason="tool_calls"` 但列表为空 | 01a | 以 tool_calls 是否为空为准 |
| tool_choice 有的模型不执行；强制调用会编参数 | 01a | 只在"这一步必须调这个工具"时用，并检查返回 |
| 百炼不校验 tool_call_id、漏 tool 消息 | 01a | `check_tool_protocol`，每轮发送前检查 |
| 没有 enum 时状态填中文；写了 maximum 照样越界 | 02a | 能用 enum 就用；执行前 Pydantic 校验，错误返回给模型 |
| 模型说"我查了"但没调用 | 02a | 评估看 tool_calls，不只看回答 |
| 模型在 dispatcher 重试后继续重试 | 03a | max_iterations；之后要有跨轮次的重试预算 |
| 工具失败时用"常识"补答 | 03a | 错误信息 / system prompt 里写明"查不到就说查不到" |
| 有依赖的调用被并行发出，邮件写成占位符 | 04a（1.5B） | 有副作用的工具执行前确认（第 13 周） |
| 轮询工具导致死循环 | 04a | max_iterations + finalize；工具设计成自己等待或返回预计完成时间 |
| 通用描述导致 over-call，弱描述导致编造公司术语 | 05a | 描述写清"做什么、何时用、何时不用"，dev 改、holdout 验证 |
| 弱模型把调用写成正文 JSON | 05a（1.5B） | 不要用 1.5B 做 Agent；如果必须用，可以检测正文里的 JSON 调用（本周没做） |

### 6.3 模型选择（只对本周的任务和题目）

qwen4-max、kimi-k3.1-pro、deepseek-v4.1-flash、qwen4-35b-a3b 在本周所有实验里表现接近，都能可靠地完成多步任务。tongyi-xiaomi 不执行 tool_choice，描述简短时容易不调工具而自己编答案，描述写清楚后和强模型一样。本地 qwen2.5:1.5b 不适合做 Agent：漏调用、编参数、把调用写成正文、有依赖的调用并行发出。
