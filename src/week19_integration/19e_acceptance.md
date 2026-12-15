# 19e 产品验收：当前版本的分数、可追踪、逐条给证据

> 代码：`apps/codebase-intel/codebase_intel/runtime/otel.py`（任务的 OpenTelemetry span，设了 OTLP 地址才开）、`tests/test_otel.py`。
> 评估：`python -m evals.run --version v2 --split test --reps 3 --run`（第 16 周的评估集和评分器）。
> 实验脚本：`19e_trace.py`（span 发到本机 Phoenix，故障注入）。结果见 `docs/notes.md` §5。

## 需要掌握的

- **验收要拿证据，不是"感觉能用"**：大纲第 19 周的每一条"核心必做"，都要对应到一个测试、一份记录或一次实测
- **上线版本换了，分数也要重跑**：第 17 周把默认版本从 v2_prompt 改成 v2，但 test 上只有 v1 和 v2_prompt 的分数。
  test 题在 dev 阶段不碰（第 10 周的规则），现在版本定了，跑一次 test 才算"当前版本的分数"
- **重复运行 + 交叉验证**：主模型每题 3 次（看稳定性 pass^k），再用另一个系列的模型复核关键结论（v2 比 v1 好）
- **两种"可追踪"**：任务事件日志（产品自己的，前端时间线就是它）和 OpenTelemetry trace（标准格式，发给任何 OTLP 后端）。
  事件日志回答"这个任务发生了什么"，trace 还能和 HTTP 请求、其他服务放在一起看
- **GenAI 语义约定**：span 名 `chat <模型>`、`execute_tool <工具>`、`invoke_agent`，属性 `gen_ai.usage.input_tokens` 等。用标准名字，换后端不用改代码
- **故障注入**：故意让第 N 次模型调用失败，看 trace 里红的是不是那一次、任务的失败事件说的是不是同一件事

## 不需要关心的

- 采样（sampling）、trace 的保留期、告警规则（第 14d 做过）
- 把 HTTP 请求的 trace 和后台任务的 trace 连起来（span link）

## 练习

1. v2 在 test 上每题 3 次，按题型出 pass@1、区间、pass^k；和 v1 配对比较
2. 另一个模型（百炼 deepseek-v4.1-flash-1214）在 test 的影响分析题上跑 v1 和 v2 各一次，看方向是否一致
3. 写 `AgentSpans` 回调：一个任务一个 trace，模型调用、工具调用各一个 span；pytest 用内存导出器检查结构和故障
4. 真的 uvicorn 进程把 span 发到 Phoenix：一次故障注入、一次真实模型；从 Phoenix 的接口读回来
5. 把大纲第 19 周的"核心必做"逐条写上证据

## 提示

- `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` 和 `OTEL_RESOURCE_ATTRIBUTES` 是 OpenTelemetry 的标准环境变量，导出器自己会读
- Phoenix 的 REST 接口：`GET /v1/projects/<项目名>/spans`

## 讲给我听（检查题）

1. 为什么第 17 周换了上线版本以后，test 上的分数必须重跑？之前为什么不跑？
2. 事件日志已经能看到每一步了，为什么还要 OpenTelemetry？
3. 故障注入证明了什么？只看"任务 failed"为什么不够？
4. 第一次跑 trace，Phoenix 里一个 span 都没有，原因是什么？
