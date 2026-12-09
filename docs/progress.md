# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 3 Section 1（Pydantic 数据模型），未开始**

- Week 2 全部完成（2026-12-09）。最近几个任务：
  - 05a/05b（Prompt as Code）：`framework/prompts.py` + `src/prompts/` 7 个模板 + parity/snapshot 测试 + Micro-Eval，结论见 week02 notes §17-18
  - 04e：`framework/experiment.py`（实验 runner），结论见 §16
  - 04d：Prompt Cache 排版，结论见 §15；`stream_chat` 新增 `timing` 参数（TTFT）
  - 04c：纯 prompt JSON，结论见 §14
- 04b-05b 的运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`（不入库）
- Week 2 验收里"每次 API 调用都能看到 Token 消耗和费用"没勾：token 一直有记录，费用没算（只用免费额度，单价没核实）

## 下一步

1. 开第 3 周前按 coaching-rules 做 review；按 `cross_week_deferrals.md` 的衔接清单，第 3 周要呼应 04c，
   用 JSON Mode / Structured Outputs + Pydantic 校验重试解决 04c 里纯 prompt 的不确定性
2. 可以直接复用 04c 的评论数据集和分层判分（strict / schema / accuracy），对比"纯 prompt"和"API 约束"
3. 先探测免费模型是否支持 `response_format`（json_object / json_schema），不支持的模型要记下来
4. 可选：04e 留的消融实验（把 C2s 的规则从 system 挪进 user）

## 待用户决定

（暂无）

## 之后的路线

第 3 周 → 第 4 周 → 第 9 周起引入框架（第 5-8 周已在 Month 1 完成）

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题（04c、04d、04e、05a、05b 都还没答）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
