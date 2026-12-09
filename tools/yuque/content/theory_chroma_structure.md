# 问: Chroma 的 tenant / database / collection 是什么? chroma.sqlite3 的 21 张表和它们是什么关系?

> **原问题**(2026-12 学习第 7 周时提出): chroma 有三层抽象结构, tenant, databases, collection。我们现在创建的都是 collection 对吧? 那 sqlite 的 21 张表到底是什么? 和这三个抽象概念的关系是什么?
>
> 下面的结构是 chromadb 1.5.9 本地嵌入式模式下, 只读打开 `chroma.sqlite3` 实际看到的; 不同版本可能不同。

## 1. 三层抽象: "房东 -> 楼 -> 房间"

| 层 | 是什么 | 什么时候用得上 |
|---|---|---|
| tenant(租户) | 最外层, 一个组织 / 客户 | 多租户 SaaS(一套服务给很多客户用): 每个客户一整套隔离的数据 |
| database(数据库) | 租户下的一组 collection | 同一客户下再分环境或项目(如 dev(开发集: 用来看失败案例、做决策的那部分测试题) / prod) |
| collection(集合) | 真正存数据的地方, 相当于一张表, 每条记录是一个切片 | 平时用的就是这一层 |

不指定时, 客户端自动连到 `default_tenant / default_database`。REST 地址 `/api/v2/tenants/default_tenant/databases/default_database/collections` 就是把三层路径写全了。单人本地使用只会用到 collection 这一层。

## 2. 再往下一层: segment(分段)

每个 collection 内部拆成 2 个 segment, 分开存:

| segment | 存什么 | 存在哪 |
|---|---|---|
| METADATA 分段 | 原文、metadata(元数据: 每段内容附带的出处信息, 如文件名、页码、章节)、记录 id、全文检索索引 | `chroma.sqlite3` 里的表 |
| VECTOR 分段 | 向量和 HNSW(一种向量索引: 把向量连成多层的图, 先在上层粗跳再到下层细找) 索引 | `<数据目录>/<分段 UUID>/` 下的 `data_level0.bin`、`header.bin`、`length.bin`、`link_lists.bin` |

## 3. 21 张表按层归类

| 归属 | 表 | 说明 |
|---|---|---|
| tenant 层 | `tenants` | 租户 |
| database 层 | `databases` | 数据库, 指向所属租户 |
| collection 层 | `collections`、`collection_metadata` | 名字、维度、配置; 自己写进去的 collection metadata |
| segment 层 | `segments`、`segment_metadata`、`max_seq_id` | 每个 collection 两个分段; `max_seq_id` 记录分段已处理到写入日志的第几条 |
| 记录层 | `embeddings`、`embedding_metadata`、`embedding_metadata_array` | 每条记录一行 id; metadata 一个字段占一行(原文的 key 是 `chroma:document`); 数组类型的 metadata 单独存 |
| 全文检索 | `embedding_fulltext_search` 及 `_config` / `_content` / `_data` / `_docsize` / `_idx` | SQLite 全文检索(FTS)自动建的一组表, 支持按原文关键词过滤 |
| 写入日志 | `embeddings_queue`、`embeddings_queue_config` | 每次写入先记日志(含二进制向量), 再由各分段消费 |
| 内部管理 | `acquire_write`、`migrations`、`maintenance_log` | 写锁、版本升级记录、维护记录 |

**一条记录的拼法**: `collections` -> `segments`(METADATA 那个) -> `embeddings`(拿到 id) -> `embedding_metadata`(拿到原文和字段); 向量在 VECTOR 分段的文件夹里。所以直接看 sqlite 很难读, 用 API(`collection.get(...)`)或项目里的 `tools/chroma_peek.py` 看更直观。
