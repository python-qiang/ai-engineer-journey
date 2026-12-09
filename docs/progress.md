# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 2 Section 5（Prompt as Code），未开始**

- Section 4 全部完成（2026-12-09）：04e 抽出 `framework/experiment.py`，结论见 week02 notes §16
- 04d 已完成（2026-12-09）：4 个缓存实验 × 2 模型，结论见 week02 notes §15；`stream_chat` 新增 `timing` 参数（TTFT）
- 04c 已完成（2026-12-09）：4 档约束 × 3 模型，结论见 week02 notes §14
- 04b 已完成（2026-12-09）：Part 1 在 3 个免费模型上重跑，Part 2 路由实验跑完，结论见 week02 notes §12.7-12.9
- 04b-04e 的运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`（不入库）

## 下一步

1. 开 Section 5 前按 coaching-rules 做 review（大纲第 2 周 §5，技术点 21-25）
2. Section 5 的 Micro-Eval 直接用 `framework/experiment.py`；Jinja2 需要先 `pipenv install jinja2==<版本>`（固定版本）
3. 04e 留了一个可选的消融实验：把 C2s 的规则从 system 挪进 user，看是不是"有 system prompt"导致弱模型变差

## 待用户决定

（暂无）

## 之后的路线

Section 5（Prompt as Code）→ 第 3 周 → 第 4 周 → 第 9 周起引入框架

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题（最新：04e 文末 5 题；04c、04d 的也还没答）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
