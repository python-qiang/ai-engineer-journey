# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 9（LangChain 核心抽象与 LCEL），未开始**

- Week 4 全部完成（2026-12-09）：01a-05a，结论和本周总结见 week04 notes（§6 是总结）；新增 `stream_chat` 的 `tools` /
  `tool_choice` / `parallel_tool_calls` / `tool_calls`（流式分片按 index 拼接）、`framework/tools.py`（`check_tool_protocol`、
  `tool_schema`、`ToolRegistry`）、`framework/agent.py`（`run_agent`），experiment runner 支持 tools
- **本会话 `git push` 被权限规则拒绝**，Week 4 的提交（`0f90796` 起）只在本地，需要用户自己 push
- Week 3 全部完成（2026-12-09）：01a-05a，结论见 week03 notes；`framework/structured.py`（strict schema、extract、
  extract_with_retry）和 `stream_chat` 的 `response_format` 参数是本周新增
- Week 2 全部完成（2026-12-09）：04c-05b 的结论见 week02 notes §14-18
- 运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`、`week03/`、`week04/`（不入库）
- Week 2 验收里"每次 API 调用都能看到 Token 消耗和费用"没勾：token 一直有记录，费用没算（只用免费额度，单价没核实）

## 下一步

1. 开第 9 周前按 coaching-rules 做 review：LangChain 当前版本的 API（核实后再写，不凭印象）；
   `cross_week_deferrals.md` 里第 9 周要引入 DSPy 思想；Memory 一节对照第 2 周 §3 的手写实现
2. 用 pipenv 装 LangChain（固定版本），先确认它能接百炼的 OpenAI 兼容接口和本地 Ollama
3. 可选：04e 留的消融实验；第 3 周 05a 留的两个未验证原因（弱模型复制上一次输出 / 读不懂英文错误信息）；
   第 4 周 02a 没做的"无意义工具名"对照

## 待用户决定

（暂无）

## 之后的路线

第 9 周起引入框架（第 5-8 周已在 Month 1 完成）→ 第 10-12 周 → 阶段四

## 用户自己的待办（不阻塞教练推进）

- `git push`：本会话 push 被权限规则拒绝，Week 4 的提交在本地
- 回答各任务文件末尾的"讲给我听"检查题（第 2 周 04c-05b、第 3 周 01a-05a、第 4 周 01a-05a 都还没答）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
