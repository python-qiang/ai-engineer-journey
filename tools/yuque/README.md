# tools/yuque: 用脚本维护语雀个人知识库

整理"AI Agent"知识库(https://www.yuque.com/u26340578/lvgyg9)用的脚本: 备份、重排目录、中文化、截图转文字、写入实战笔记。

## 认证

语雀公开 OpenAPI(/api/v2)要个人 Token, 用网页 cookie 调不通(401)。这里用浏览器登录后的两个 cookie 调网页自己用的 /api 接口:
`.env.dev` 里设置 `YQ_CTOKEN`(cookie `yuque_ctoken`)和 `YQ_SESSION`(cookie `_yuque_session`)。cookie 会过期, 过期后重新从浏览器复制。
请求头要带 `x-csrf-token: <yuque_ctoken>`。

## 接口(2026-12-08 在测试文档上验证过, 没有官方文档, 语雀改版可能失效)

| 用途 | 请求 |
|---|---|
| 目录 | `GET /api/catalog_nodes?book_id=` |
| 读文档(lake) | `GET /api/docs/{id}?book_id=` -> `content`、`format`、`draft_version` |
| 读文档(Markdown) | `GET /api/docs/{id}?book_id=&mode=markdown` -> `sourcecode` |
| Markdown 转 lake | `POST /api/docs/convert {from: "markdown", to: "lake", content}` |
| 新建文档 | `POST /api/docs {book_id, type: "Doc", format: "lake", title, slug, status: 0, body_draft_asl, insert_to_catalog: true}`(插在目录最前面) |
| 改正文 | `PUT /api/docs/{id}/content {format: "lake", body_asl, save_type: "user", draft_version}`(只支持 lake 格式文档) |
| 发布 | `PUT /api/docs/{id}/publish {}` |
| 改标题 | `PUT /api/docs/{id} {title}` |
| 小记列表 / 单条 | `GET /api/modules/note/notes/NoteController/index`、`.../show?id=` |
| 删除小记 | `DELETE /api/modules/note/notes/NoteOperateController/batchDelete`, JSON body `{"ids": [...]}`(移到回收站; 2026-12-09 从网页前端代码找到) |
| 目录操作 | `PUT /api/catalog_nodes {book_id, action, ...}`: `insert`(type, title; 插在最前面)、`edit`(node_uuid, title)、`appendChild`(node_uuid, target_uuid; 移到 target 子节点末尾, 子树一起移动)、`moveAfter`(node_uuid, target_uuid)、`remove`(node_uuid)、`destroy` / `destroyWithChildren`(连同文档删除) |

**教训**: 用"缺参数的请求"试探接口名时, `insert` / `insertAfter` / `append` / `prependChild` / `insertSibling` 不报错, 而是真的插入了"无标题"节点。
写接口只能在测试文档上试, 试完立刻检查目录并清理。

## 脚本

| 脚本 | 作用 |
|---|---|
| `yuque.py` | 最小客户端(上面的接口) |
| `show_tree.py` | 打印当前目录树(只读) |
| `reorganize.py` | 阶段 A: 重排目录(只动目录, 不改正文; 副本移到 99 归档) |
| `localize.py` | 阶段 B/C: 截图生成"图片要点"、英文为主的文档改写成中文、标题中文化; 结果缓存, 可断点续跑 |
| `publish_notes.py` | 写入"13 AI Engineer 实战笔记"、理论文档(`theory`)、各理论文档末尾的"实战补充"、生成导航页。默认只创建还没有的文档; 改已有的一篇用 `update-note` / `update-theory` 加标题片段 |
| `gloss_docs.py` | 给库里每篇文档的 AI 术语补中文注解(第一次出现时), 写之前把原文存到 `devenv_temp/yuque_backup/before_gloss/`; 术语表在 `tools/gloss.py` |
| `llm.py` | 模型池: 从 `framework/free_models.py` 动态读取免费额度模型(文本 + 能看图的 omni), 403 / 400 时自动换下一个 |
| `sync_quick_notes.py` | 每开一个任务文件前跑: 下载全部语雀小记到 `devenv_temp/references/quick_notes/`, 核对后移到语雀回收站(`--dry-run` 只下载) |
| `content/` | 实战笔记的 Markdown 源文件 |

## 回滚

阶段 A 之前的完整备份在 `devenv_temp/yuque_backup/ai_agent/`(每篇文档的 Markdown + lake 原文 + 目录 JSON, 不入库)。
回滚单篇文档: 用 `Yuque.set_content(doc_id, <备份的 .lake.html 内容>)`; 语雀网页上每篇文档也有历史版本。
