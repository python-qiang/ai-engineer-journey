# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 2 Section 4 / 04c（Prompt 约束与纯 prompt JSON），未开始**

- 04b 已完成（2026-12-09）：Part 1 在 3 个免费模型上重跑，Part 2 路由实验跑完，结论见 week02 notes §12.7-12.9
- 04b 的运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`（不入库）

## 下一步

1. 开 04c 前按 coaching-rules 做 review：技术点是否过时、任务是否覆盖、查 `cross_week_deferrals.md` 和
   `devenv_temp/references/INDEX.md`
2. 04c 可直接复用 `framework/judging.py` 的思路做 JSON 判分；04b 里 qwen4 模型"关 thinking 时把推理写进正文"
   正好是 04c 要研究的"纯 prompt 控制格式不可靠"的现成案例

## 待用户决定

- 题目要求"最简分数"时，`6/15` 对 `2/5` 算对还是算错（目前按数值相等算对；04b 重跑中没有出现这种回答）

## 之后的路线

04c → 04d → 04e → Section 5（Prompt as Code）→ 第 3 周 → 第 4 周 → 第 9 周起引入框架

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题（最新：04b 文末 5 题）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
