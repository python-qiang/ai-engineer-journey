# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 2 Section 4 / 04e（Mini Experiment Runner），未开始**

- 04d 已完成（2026-12-09）：4 个缓存实验 × 2 模型，结论见 week02 notes §15；`stream_chat` 新增 `timing` 参数（TTFT）
- 04c 已完成（2026-12-09）：4 档约束 × 3 模型，结论见 week02 notes §14
- 04b 已完成（2026-12-09）：Part 1 在 3 个免费模型上重跑，Part 2 路由实验跑完，结论见 week02 notes §12.7-12.9
- 04b-04d 的运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`（不入库）

## 下一步

1. 开 04e 前按 coaching-rules 做 review
2. 04a-04d 里重复的逻辑：单次调用 → 结构化记录（`ask`）、错误不中断、usage 缺失记 None、按配置汇总、
   结果追加到 md + 原始 JSON。04e 把这些抽成 runner，再用它重跑 04c 验证（不改结论）

## 待用户决定

（暂无）

## 之后的路线

04e → Section 5（Prompt as Code）→ 第 3 周 → 第 4 周 → 第 9 周起引入框架

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题（最新：04d 文末 5 题）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
