---
name: release-history
description: 用户问 httpx 某个参数 / 功能是哪个版本加入、废弃(deprecated)或删除的, 或者升级后旧写法为什么不能用了时使用。依据 CHANGELOG 给出版本时间线和迁移写法。
---

# 版本历史与迁移

## 步骤

1. 用 `search_docs` 查 CHANGELOG，查询词用英文，带上参数名和 deprecated / removed / added 这类词；加入、废弃、删除通常在不同版本，要分别查
2. 每个版本号都要在检索结果里找到原文依据；找不到的版本标"（需要验证）"
3. 需要确认当前代码里的签名时，用 `find_symbol` + `read_source`

## 回答格式

先用一张表列时间线，再给迁移写法：

```markdown
| 版本 | 变化 | 依据 |
|---|---|---|
| 0.xx | 加入 / 废弃 / 删除 ... | CHANGELOG 原文的关键短语 |

迁移写法:
（旧写法和新写法各一个代码块）
```
