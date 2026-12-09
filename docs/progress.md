# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 2 Section 4 / 04b Part 2，第 5.5 步（自动判分 + 结构化记录）**

- 已完成（未提交，等 Part 2 跑完一起提交）：
  - `src/framework/judging.py`：`judge(pred, gt)` 返回 True / False / None(无效)
  - `src/week02_prompt/tests/04b_test_judge.py`：50 个纯 Python 用例，全部通过
  - 用旧的 M1–M4 输出试跑：M1 21 对 4 错；M2 25 对；M3 21 对 4 无效；M4 22 对 3 错

## 下一步

1. `run_config` 改成结构化记录：model / gt / pred / correct / prompt_tokens / completion_tokens /
   latency / finish_reason / error；usage 缺失记 None；API 异常记 error 不中断
2. 每轮开始解析一次免费模型，M1 和 M2 用同一个；先测该模型是否支持 `enable_thinking`
3. 重跑 M1/M2（旧结果因 Monty Hall 题改了措辞而作废）
4. 算 empirical oracle：M1 对 → NO_THINK；M1 错 M2 对 → THINK；都错 → UNRESOLVED；
   判分无效或 API 失败 → **INVALID**（单独标签，不与 UNRESOLVED 混用）
5. 造 holdout 题（10–15 道，实跑 M1/M2 得 oracle）→ 规则 router、本地小模型 router → 两张表

## 重跑后要同步修改的地方

- notes 12.3：M3 写成 100%，严格判分下是 21 对 + 4 无效
- notes 12.4："M4 错同样 4 题"不准确，M1 与 M4 的错题只有 3 题重合
- 04b docstring 5.5/6：判分无效或 API 失败的题改标 INVALID

## 待用户决定

- 题目要求"最简分数"时，`6/15` 对 `2/5` 算对还是算错（目前按数值相等算对）

## 之后的路线

04c → 04d → 04e → Section 5（Prompt as Code）→ 第 3 周 → 第 4 周 → 第 9 周起引入框架

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
