# 19g GitHub Action：PR 上的影响报告

> 代码：`apps/action.yml`（composite action）、`apps/backend/changewitness/github_comment.py`（评论的创建 / 更新）、`export_coverage.py`、
> `apps/.github/workflows/changewitness.yml`（在 changewitness 自己的 PR 上跑）。测试：`tests/test_github_comment.py`（假的 GitHub 接口）。
> 验收：https://github.com/python-qiang/changewitness/pull/1 。结果见 `docs/notes.md` §7。

## 需要掌握的

- **composite action**：`action.yml` 里写几个 shell 步骤，别人在自己的 workflow 里 `uses: 仓库@版本` 就能用；步骤里用 `github.action_path` 找到 action 自己的代码
- **不装依赖**：报告只用标准库，runner 自带的 python3 就能跑；读覆盖率要 `coverage` 包，所以那一步用调用方指定的 Python（他们的测试环境）
- **拿到 PR 的 diff**：`actions/checkout` 要 `fetch-depth: 0`，再和目标分支的合并基点比：`git diff origin/<base>...HEAD`（三个点）
- **一条评论、反复更新**：评论里放一个看不见的标记（HTML 注释），下次先找有这个标记的评论，找到就改，找不到才新建；不然每推一次就多一条
- **权限和 fork**：`permissions: pull-requests: write`；来自 fork 的 PR 拿到的是只读 token，评论会失败——这时报告写进 job summary，只警告、不让 job 失败。
  **不用 `pull_request_target`**：它会用有写权限的 token 跑 fork 里的代码（"pwn request"）
- **第三方 action 按 commit SHA 固定**：tag 可以被移动，SHA 不能（后面注释写上版本号方便人看）
- **测试失败不挡报告**：跑覆盖率那一步 `continue-on-error`，测试红了照样出报告（报告本来就是给评审人看"该跑哪些测试"的）

## 不需要关心的

- 发布到 GitHub Marketplace
- 在 PR 的具体代码行上发评论（review comments）

## 练习

1. `action.yml`：取 diff → （可选）导出覆盖率 → 生成报告 → 输出风险等级 → 发 / 更新评论；`github_comment.py` 用假的 GitHub 接口测：新建、更新同一条、403 只警告、超长截断
2. changewitness 自己的 workflow：装依赖、按测试记录覆盖率跑后端测试、调用本仓库的 action
3. 在 changewitness 上开一个真实 PR，看评论；再推一个提交，确认是同一条评论被更新

## 讲给我听（检查题）

1. 为什么用 `git diff origin/main...HEAD`（三个点）而不是两个点？
2. 评论里的 `<!-- changewitness-report -->` 是干什么的？
3. 为什么不用 `pull_request_target`？fork 的 PR 上这个 action 会怎样？
4. 为什么第三方 action 要写 commit SHA 而不是 `@v7`？
5. 测试失败时为什么还要出报告？
