# 19h CI：每次推送跑全部不花钱的检查

> 代码：`apps/.github/workflows/ci.yml`、`apps/ruff.toml`、`apps/backend/deploy/requirements-dev.txt`。
> 运行记录：https://github.com/python-qiang/changewitness/actions 。结果见 `docs/notes.md` §8。

## 需要掌握的

- **CI 只放确定、免费、可重复的检查**：lint、单元测试、契约（OpenAPI 是否最新）、评估门槛（读仓库里存好的运行记录）、前端类型检查和构建、端到端（假模型）、镜像构建。
  真实模型的评估不进 CI：要 key、要钱、结果有随机性
- **评估门槛也能免费跑**：评估记录存在仓库里，CI 只重新评分、算区间、比门槛；"重新跑模型"是人决定什么时候做的事
- **端到端在 CI 里也用真进程**：Playwright 起真的 uvicorn 和 standalone 前端，和本机一样
- **镜像的检查**：构建成功，镜像里没有 `.env`、没有测试工具、不是 root
- **固定版本**：Python、Node、第三方 action（SHA）、依赖（requirements 固定版本）
- **`concurrency` + `cancel-in-progress`**：同一个分支连续推送时取消旧的运行，省 runner 时间

## 不需要关心的

- 发布镜像到镜像仓库、自动部署
- 矩阵测试（多个 Python / Node 版本）

## 练习

1. 写 `ci.yml`：backend / web / images 三个 job，失败时上传 Playwright 的结果
2. 推到 changewitness 的 main，看第一次运行；有失败就修
3. README 加 CI 徽章

## 讲给我听（检查题）

1. 为什么真实模型的评估不放进 CI？那 CI 里的"评估门槛"检查的是什么？
2. 为什么"报告只用标准库"要单独有一个 CI 步骤？
3. 小记 945920 说"测试要展示命令和结果，只回复'测试通过'无效"，CI 在这里起什么作用？
