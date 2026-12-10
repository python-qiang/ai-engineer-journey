# 问: 各平台都说兼容 OpenAI 接口, 为什么参数和行为还不一样?

## 一句话

"OpenAI 兼容"只是兼容 Chat Completions 的骨架(路径、messages、tools、SSE 格式), 没有标准组织, 也没有一致性测试;
骨架之外的能力(深度思考、额度、版本)各家自己发明字段, 而且"接受这个参数"不等于"执行这个参数"。
同一个模型换一个平台, 等于换了一套模型服务, 实验结论不能直接搬过去。

(OpenAI API 是 OpenAI 的接口格式; OpenAPI 是描述 REST 接口的规范, 也就是以前的 Swagger, 两者不是一回事。)

## 为什么会不一样

1. **兼容的只是骨架**: 平台照着 OpenAI 的公共部分做, OpenAI 的 SDK 改一下 `base_url` 就能连上, 就叫"兼容"。OpenAI 自己也一直在变(Responses API、`reasoning_effort`、`json_schema` 都是后来加的), 各平台抄的是不同时间的版本
2. **新能力没有统一的位置**: 深度思考出现时 OpenAI 的格式里没有"开关思考"这个字段, 于是百炼用 `enable_thinking`, 火山方舟用 `thinking.type` + `reasoning_effort`, Ollama 用 `think`; 返回的思考内容和要不要回传也各不相同。用 OpenAI SDK 时这些都只能塞进 `extra_body`
3. **语法兼容 ≠ 语义兼容**: 常见的是参数收下了、不报错, 但不执行(json_schema 的 strict、`tool_choice`、`parallel_tool_calls`)
4. **同一个模型, 不同的模型服务**: 权重可能一样, 但开放哪些能力、默认值、版本、把模型输出解析成 tool_calls 的代码、量化、上下文上限、限流, 都由平台决定

## 工程上怎么应对

- 业务代码只调一个统一接口, 平台差异集中在一层适配里(LangChain、LiteLLM 也是这个思路, 但会漏掉平台特有的字段)
- 按"平台 x 模型"做能力探测, 不要假设; 换平台、换模型版本时重跑一遍
- 实验记录写清: 平台 + 带版本的模型 ID + 思考配置
- 额度保护按平台查清楚: 有的平台用完自动停, 有的直接扣余额

## 本项目实测(百炼 / 火山方舟 / 超算互联网, 每项一次, 调用工具那项 4-8 次)

- 结构性部分基本兼容: JSON Mode、工具调用格式、流式 tool_calls 分片(第一片带 id 和函数名, 后面按 index 拼参数)、工具结果回传
- 控制参数各不相同: 同一个 glm-5.4, 在百炼遵守 `tool_choice=none` 和 `parallel_tool_calls=false`, 在方舟都不遵守; 同一个 kimi, 指定函数在百炼可以, 在方舟返回 400; SCNet-Max 收下 json_schema 但返回普通文本
- `tool_choice=required` 加一个无关问题, 8 个配置里 6 个调用了工具并编造参数
- 文档和实际不一致: 方舟文档说 kimi 不接受 thinking 参数, 实测关思考生效; SCNet 的 Chat API 文档没写 tools, 实测支持
- 三个平台都不校验工具协议: 漏掉 tool 消息照样返回 200
- 接入方式: 方舟必须写带版本的模型 ID(裸名 404); 方舟要先开"安心体验模式"再开通模型; SCNet 免费额度用完会直接扣现金余额
- 思考开关影响比平台更大: kimi 关思考时, 8 次里有 2-3 次不调用工具、直接编出天气数字, 两个平台都这样; 开思考 8/8 都调用

只代表这些模型版本和这几项探测。数据见 GitHub 仓库 `src/week12_agent_mcp/docs/notes.md` §9, 探测脚本 `tools/provider_probe.py`。
