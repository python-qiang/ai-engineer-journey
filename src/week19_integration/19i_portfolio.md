# 19i 作品集：README、架构文档、Demo、独立仓库

> 产物都在 changewitness 仓库：`README.md` / `README.zh-CN.md`、`docs/architecture.md`、`docs/evaluation.md`、`SECURITY.md`、`CONTRIBUTING.md`、
> `docs/demo.gif`、`docs/images/`。脚本：`19i_demo.py`（Playwright 走一遍真实流程，截图并拼成 GIF）。结果见 `docs/notes.md` §9。

## 需要掌握的

- **README 先回答"为什么值得看"**：一句话定位 → 和现有工具（编码 Agent）比差在哪 → 怎么用（复制就能跑的代码块）→ 数字 → 局限。数字比形容词有说服力，局限写清楚比藏起来可信
- **架构文档用 ADR（Architecture Decision Record，架构决策记录）**：每条写"选了什么、量到了什么、什么情况下要改"。面试被问"为什么这样设计"时，答案就在这里（小记 94364312 的六关追问）
- **Demo 要可重录**：用脚本驱动真浏览器走一遍，界面改了重新跑一次；GitHub README 里 GIF 能直接播放，视频文件不能
- **公开仓库的卫生**：全新的提交历史、扫内网地址和密钥、许可证、安全说明（数据会发到哪里）、贡献指南（怎么在没有模型的情况下开发和测试）

## 不需要关心的

- 网站、域名、录真人讲解的视频
- Marketplace 发布、版本号和 release notes

## 练习

1. README（中英文）、架构决策、评估、安全、贡献指南；数字逐条对回实验记录
2. 用 Playwright 在 compose 部署上录一遍真实流程，截 README 用的图
3. 仓库的 description、topics，README 的 CI 徽章
4. 周总结，发布语雀

## 讲给我听（检查题）

1. README 第一屏为什么先写"能核对"而不是功能列表？
2. 架构文档里为什么每条决策都写"什么情况下要改"？
3. 截图里的中文第一次全是方框，原因是什么？为什么用户那边不会这样？
