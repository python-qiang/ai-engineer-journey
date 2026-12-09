# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 4 Section 1（Function Calling 通信流程），未开始**

- Week 3 全部完成（2026-12-09）：01a-05a，结论见 week03 notes；`framework/structured.py`（strict schema、extract、
  extract_with_retry）和 `stream_chat` 的 `response_format` 参数是本周新增
- Week 2 全部完成（2026-12-09）：04c-05b 的结论见 week02 notes §14-18
- 运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`、`week03/`（不入库）
- Week 2 验收里"每次 API 调用都能看到 Token 消耗和费用"没勾：token 一直有记录，费用没算（只用免费额度，单价没核实）

## 下一步

1. 开第 4 周前按 coaching-rules 做 review；查 `devenv_temp/references/INDEX.md` 里归到"第4周前"的
   《Agent工具调用失败处理指南》（编号 863680），读完更新状态
2. 按 `cross_week_deferrals.md` 衔接清单确认第 4 周覆盖 tool prompting（工具描述质量、tool_choice、何时调用）
3. `stream_chat` 目前不支持 `tools` 参数和流式 `tool_calls` 的拼接，第 4 周要先补
4. 工具参数校验复用 `framework/structured.py`（Pydantic → JSON Schema → 校验 → 反馈）
5. 可选：04e 留的消融实验；05a 留的两个未验证原因（弱模型复制上一次输出 / 读不懂英文错误信息）

## 待用户决定

（暂无）

## 之后的路线

第 4 周 → 第 9 周起引入框架（第 5-8 周已在 Month 1 完成）

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题（第 2 周 04c-05b、第 3 周 01a-05a 都还没答）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
