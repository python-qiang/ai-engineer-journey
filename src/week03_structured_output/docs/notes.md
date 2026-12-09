# 第 3 周笔记: 结构化输出与数据校验

> 承接 04c(第 2 周 notes §14): 04c 只用 prompt 约束 JSON, 本周用 Pydantic、JSON Schema、JSON Mode、
> Structured Outputs 和校验重试, 让"模型不听话时系统也不崩"。

## 0. 开课探测(2026-12-09): response_format 在各模型上的实际表现

同一条评论, 分别加 `{"type": "json_object"}` 和 `{"type": "json_schema", strict: true}`(schema: sentiment 枚举 + score 整数),
prompt 里写 / 不写 "JSON" 字样, 7 个免费模型 + 本地 qwen2.5:1.5b 各调用一次:

| 模型 | json_object, prompt 没写 JSON | json_object 输出 | json_schema 输出 |
|---|---|---|---|
| qwen4-max | HTTP 400 | 顶层是数组 `[{...}]`, 中文字段名 | 符合 schema |
| kimi-k3.1-pro | 正常 | 自定义字段 | 符合 schema |
| deepseek-v4.1-flash(及 -1017) | HTTP 400 | 自定义字段 | 符合 schema |
| qwen4-35b-a3b | HTTP 400 | 自定义字段 | 符合 schema |
| tongyi-xiaomi-analysis-pro / flash | 不报错 | 代码围栏或大段文字 | **代码围栏或大段文字, 约束被忽略** |
| qwen2.5:1.5b(Ollama) | 不报错 | 自定义字段 | 符合 schema |

1. 百炼上的 qwen / deepseek 系列: JSON Mode 要求 messages 里出现 "json" 字样, 否则直接 400。
2. JSON Mode 只保证语法: qwen4-max 返回了顶层数组, 字段名也是自己起的。
3. **接受参数不等于执行约束**: 两个 tongyi-xiaomi 模型不报错, 但输出完全不受约束。只看"调用成功"会误以为约束生效。
4. **schema 管类型, 不管含义**: `score` 只声明了整数, 四个模型给了 5、1、0、95。

(单次调用, 只说明"这些模型在这一天的这个接口上"的表现; 厂商随时可能改。)

## 1. 01a Pydantic 数据模型

### 1.1 做了什么

- `review_models.py`: `ReviewAnalysis`(和 04c 的 JSON 同形: sentiment 枚举、reason ≤30 字、keywords 1-3 个且不重复)、
  `Aspect`、`ProductReview`(嵌套 aspects + "评分和情感不能矛盾"的跨字段校验)
- 依赖: `pydantic==2.14.4` 原来是 chromadb 间接装进来的, 现在在 Pipfile 里固定版本

### 1.2 Pydantic 报错长什么样

| 输入 | loc | type |
|---|---|---|
| rating=10 | ('rating',) | less_than_equal |
| sentiment="积极" | ('sentiment',) | enum |
| 多一个 price 字段 | ('price',) | extra_forbidden |
| 5 星 + 负面 | () | value_error(model_validator) |
| aspects[0].name 为空 | ('aspects', 0, 'name') | string_too_short |

lax 模式下 `rating="5"` 被转成整数 5; strict 模式报 `int_type`。

### 1.3 用 Pydantic 重判 04c 的原始输出

对 04c 里能解析出 JSON 的 213 条记录, Pydantic 和手写 `check_schema()` 的结论 212 条一致。
唯一的分歧: qwen2.5:1.5b C3 R17 输出 `"keywords": ["漏水", "漏水"]`, 手写检查只看了个数, 没查重复;
`ReviewAnalysis` 的 field_validator 抓住了。手写校验漏掉规则很正常, 这正是用声明式模型的理由:
规则集中写在一处, 加一条规则所有调用方都生效。

### 1.4 检查题参考答案(01a 文末)

1. 默认 `extra="ignore"` 会把 `情感` 这个多余字段悄悄丢掉, 再因为缺少 sentiment 等字段报 missing;
   更危险的情况是必填字段都在、又多了模型自己编的字段, 默认行为会通过校验, 你不会知道模型输出偏离了约定。
2. JSON Schema 描述的是单个字段的类型和取值, 不擅长表达"字段 A 的值决定字段 B 能取什么"这类业务规则;
   这类规则在 Python 里写最直接, 而且即使 API 保证了 schema, 也不会替你检查它。
3. 一般用 lax: 模型偶尔把数字写成字符串, lax 能直接转好。代价是它在替你"改数据", 比如 "1" 转成 True 这种转换你未必想要;
   对关键字段可以单独设 strict。
4. loc 告诉你是哪个字段(嵌套时是完整路径), type 是机器可读的错误类别, 便于统计和分支处理。
   反馈给模型时发 loc + msg(人能看懂的说明), 必要时附上它的原始输出, 让它知道改哪里、怎么改。
5. 差别在手写检查没有"关键词不能重复"这条规则(见 1.3)。Pydantic 版更可信, 因为规则写在模型里, 不依赖每个调用方记得检查。

## 2. 02a JSON Schema

### 2.1 做了什么

- 手写 `WEATHER_SCHEMA`(含枚举和 0-100 范围)和 `ORDER_SCHEMA`(含商品数组、可空的 coupon), 再写对应的 Pydantic 模型
- 用 `jsonschema==4.26.0`(原来是间接依赖, 现在固定版本)和 Pydantic 分别校验 5 条订单数据
- `framework/structured.py` 的 `to_strict_json_schema()`: 所有 object 的字段都进 required、加 `additionalProperties: false`、去掉 default

### 2.2 发现

1. **两份 schema 写法不同, 约束相同。** Pydantic 多了 title, 把枚举和嵌套对象放进 `$defs` 用 `$ref` 引用,
   可选字段写成 `anyOf [string, null]` 加 `default: null`。4 条只涉及类型、范围、长度、多余字段的数据, 两边结论完全一致。
2. **跨字段规则只有 Pydantic 能查。** "总价 20 但 3 件 × 10 元 = 30"这条, schema 校验通过, Pydantic 的 model_validator 报错。
   API 即使保证了 schema, 业务上错的数据照样能通过。
3. **strict 转换后可选字段必须显式写 null。** coupon 进了 required, 但类型仍允许 null —— 模型不能省略这个字段,
   没有优惠券时要输出 `"coupon": null`。

### 2.3 检查题参考答案(02a 文末)

1. 发给 API 的是 JSON Schema(一段 JSON)。Pydantic 负责两头: 发请求前用 `model_json_schema()` 生成 schema,
   收到回答后用 `model_validate` 校验并转成 Python 对象。
2. 在 description 里写清楚取值范围和含义("1-5 的整数, 5 表示最满意"), 再加 minimum / maximum。
   仍然要校验: 有的模型会忽略约束(开课探测里的 tongyi-xiaomi), 而且范围对了不代表含义对了。
3. 不会。两份 schema 描述的约束相同时, 校验结果相同(本次 4 条数据两边结论一致); 写法差异不影响含义。
4. strict 模式下, 模型按 schema 逐个 token 生成(constrained decoding, 约束解码), 字段必须都确定存在, 才能保证输出的结构固定;
   可选字段改成"必填但可以为 null", coupon 变成 `anyOf [string, null]` 并进了 required, 模型没有优惠券时要输出 `"coupon": null`。
5. 说明 schema 只能检查形状, 检查不了业务规则。要。schema 保证"能解析、字段齐", Pydantic 保证"数据在业务上说得通"。
