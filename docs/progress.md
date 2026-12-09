# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 4 Section 3（手写工具调度器），未开始**

- Week 4 进行中：开课复审写进大纲（7 个免费模型 + 本地的工具调用探测）；`stream_chat` 新增 `tools` / `tool_choice` /
  `parallel_tool_calls` / `tool_calls`（流式分片按 index 拼接）；`framework/tools.py` 的 `check_tool_protocol`、`tool_schema`；
  experiment runner 支持 tools；01a、02a 完成，结论见 week04 notes §0-2
- **本会话 `git push` 被权限规则拒绝**，01a 起的提交只在本地，需要用户自己 push
- Week 3 全部完成（2026-12-09）：01a-05a，结论见 week03 notes；`framework/structured.py`（strict schema、extract、
  extract_with_retry）和 `stream_chat` 的 `response_format` 参数是本周新增
- Week 2 全部完成（2026-12-09）：04c-05b 的结论见 week02 notes §14-18
- 运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`、`week03/`（不入库）
- Week 2 验收里"每次 API 调用都能看到 Token 消耗和费用"没勾：token 一直有记录，费用没算（只用免费额度，单价没核实）

## 下一步

1. 03a 注册表 + dispatcher：按失败类型处理错误（参数 / 业务 / 临时 / 有副作用），工具参数校验复用 `framework/structured.py`
3. 04a Agent 循环；05a 5 个工具的选择准确率与描述优化
4. 可选：04e 留的消融实验；05a 留的两个未验证原因（弱模型复制上一次输出 / 读不懂英文错误信息）

## 待用户决定

（暂无）

## 之后的路线

第 4 周 → 第 9 周起引入框架（第 5-8 周已在 Month 1 完成）

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题（第 2 周 04c-05b、第 3 周 01a-05a 都还没答）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
