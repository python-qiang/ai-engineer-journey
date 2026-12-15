# 19f PR 影响报告（产品核心业务逻辑）

> 代码：`apps/codebase-intel/codebase_intel/domain/pr_report.py`（报告：改动 → 调用者 → 测试 → 风险 → 清单）、`domain/testmap.py`（测试映射）、
> `domain/callgraph.py`（新增：解析 `from x import *`、测试代码里"构造函数赋值一次的局部变量"的类型）、`pr_report.py`（命令行）、
> `export_coverage.py`（把 coverage 数据导出成报告要的格式）、`POST /v1/repos/{id}/pr-report`。测试：`tests/test_pr_report.py`。
> 实验脚本：`19f_dump_coverage.py`、`19f_testmap_eval.py`、`19f_mutation.py`。结果见 `docs/notes.md` §6。

## 需要掌握的

- **产品的业务逻辑要能被别人复核**：报告每一部分都由确定性代码算出来（不经过模型），同样的输入得到同样的结果；模型只负责"解释"
- **"哪些测试会跑到这段代码"有两种得到方式**：
  - 静态：沿调用图从测试函数往下走，走得到就算。不用跑任何东西，但动态调用（回调、依赖注入、`self._transport.handle_request`）走不通
  - 动态：跑一遍测试，用 coverage 的按测试记录（`dynamic_context = test_function`）看每个测试执行了哪些行。准确，但要 CI 跑一次测试
- **用真实覆盖率当 ground truth 量静态方法**：precision（列出来的测试里真的跑到它的比例）、recall（真的跑到它的测试里被列出来的比例）
- **能说"没有测试"的只有覆盖率**：静态方法找不到路径，不代表没有测试跑到——报告里措辞要不同（"没找到测试路径" vs "没有测试执行到"）
- **变异测试（mutation testing）验证测试列表够不够用**：故意往函数里放一个 bug，只跑报告列出的测试，看能不能抓住；和跑全部测试比
- **改调用图要防回归**：产品的影响分析结果是被评估集卡着的，新增的推断只用在测试代码上，并确认包本身的调用边一条没变
- **风险分级按改动内容，不按是不是 AI 写的**（小记 945920）：删除函数、公开 API 签名变了、安全相关 → 高；改公开 API 的实现、影响面大、没有测试 → 中

## 不需要关心的

- 增量覆盖率、分支覆盖率；多语言
- 风险规则的权重学习（规则是写死的，可以解释）

## 练习

1. 在 httpx 和 starlette 上各跑一遍测试 + 按测试的 coverage，导出"哪个测试执行了哪些行"
2. 静态测试映射：调用图加上测试目录，从测试函数往下走；按函数名哈希分 dev / test 两半，改进只看 dev；starlette 设计时不看，最后做交叉验证
3. 报告：改动的函数、确认 / 推测的调用者、测试（有覆盖率用覆盖率，没有用静态）、风险和理由、检查清单、"只跑这些测试"的 pytest 命令；Markdown 和 JSON
4. 变异测试：20 个函数，每个插一句 `raise`，分别跑覆盖率列表、静态列表、全部测试
5. 命令行、导出脚本、API 接口；pytest 覆盖每条风险规则

## 提示

- coverage 配置：`[run] dynamic_context = test_function`；读取用 `CoverageData(...).contexts_by_lineno(path)`
- `coverage json --show-contexts` 在 httpx 上有 560 MB，所以自己导出一个只保留"被测试执行过的行"的小文件
- 测试要在被测项目自己的环境里跑（这里单独建了 pipenv：`devenv_temp/httpx-testenv`、`devenv_temp/starlette-testenv`）；变异测试在副本里做，不动原来的 clone

## 讲给我听（检查题）

1. 静态方法列出来的测试 7-8 成是对的，为什么还不能用它说"这个函数没有测试"？
2. 为什么要用 starlette 做交叉验证，而且设计时不看它？
3. 变异测试里，"只跑覆盖率列出的测试"和"跑全部测试"抓到的失败完全一样，这说明了什么？还有什么情况它会漏？
4. 改调用图时为什么只对测试代码做局部变量的类型推断？
5. 报告为什么不让模型来写？模型在这个流程里该做什么？
