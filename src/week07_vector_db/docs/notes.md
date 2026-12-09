# Week 7 学习笔记: 向量数据库

代码: `framework/vector_store.py`(VectorStore 接口 + ChromaVectorStore)、`framework/indexing.py`(入库流水线)、`07a_chroma_vector_store.py`(实验)。
环境: chromadb 1.5.9, 云端 qwen3.7-text-embedding-flash, 第 6 周的 6 个样例文档。单次运行。

## 1. 结果(2026-12-07)

- **入库**: 6 个文件 -> 23 个 chunk(按章节递归切分 240 字, overlap(重叠: 相邻两个切片共享的一段内容, 防止关键句被切断) 20%, 带 contextual header(上下文标题: 在切片开头加上"文件 | 章节", 让它脱离原文也知道在讲什么); 扫描件做了 OCR(光学字符识别: 把图片里的字识别成文字))。
  每个 chunk 的 metadata(元数据: 每段内容附带的出处信息, 如文件名、页码、章节): source、format、page、section、kind、chunk_index、year(从文件名推断)、source_hash(文件内容哈希, 用于增量更新)
- **持久化**: 新建客户端重新打开 `.cache/chroma/`, 仍然是 23 条, 查询正常
- **metadata 过滤**: "出差住宿每晚能报多少"
  - 不过滤: 第 1 名是 2024 版 Word(500 元, 0.715), 第 2 名才是 2025 版 Excel(600 元, 0.656)——**过时的文档排在新文档前面**
  - `year >= 2025`: 只剩 Excel。说明 metadata(生效年份)能解决一部分版本冲突, 但前提是入库时把年份提取出来; 第 8 周用它处理冲突问题
- **top-k**(23 个可回答问题):

| k | 命中率 | 平均每次返回的无关 chunk 数 |
|---|---|---|
| 1 | 0.91 | 0.09 |
| 3 | 1.00 | 2.00 |
| 5 | 1.00 | 4.00 |
| 10 | 1.00 | 9.00 |

- **相似度阈值**: 可回答问题的 top-1 分数在 0.419~0.830(中位 0.663); 5 个无关问题是 0.35、0.267、0.277、0.247、0.406

| 阈值 | 保留的可回答问题 | 放过的无关问题 |
|---|---|---|
| 0.4 | 23 / 23 | 1 / 5("公司股票期权怎么行权" 0.406) |
| 0.5 | 20 / 23 | 0 / 5 |
| 0.6 | 18 / 23 | 0 / 5 |

  没有一个阈值能完美分开两组: 0.4 会放过"股票期权", 0.5 会误杀 3 个真问题。
- **去重**: 用重叠很大的切分(固定 40 字, overlap 30)入库, "迟到几次会被谈话"的前 5 名全是同一句话的不同片段; 3-gram Jaccard > 0.5 去重后只剩 2 条
- **增量更新**: 第二次同步全部 unchanged; 修改 FAQ、删除通知后, 只有 FAQ 被重新入库(updated), 通知的 chunk 被删除(removed), 新加的"打印机"一节可以搜到
- **模型保护**: 用 nomic 打开 flash 建的库 -> 报错并提示重建
- **HNSW(一种向量索引: 把向量连成多层的图, 先在上层粗跳再到下层细找) vs 暴力搜索**: 24 个问题的 top-1 和 top-5 顺序全部一致(数据只有 23 条, ANN(近似最近邻: 牺牲极少的准确度换取快得多的向量搜索) 的近似误差体现不出来)

## 2. 检查题参考答案

1. **为什么指定 cosine?** embedding(向量嵌入: 把一段文本变成一串数字, 意思相近的文本数字也相近) 是按余弦相似度训练和评测的; Chroma 默认是 L2(欧氏距离)。对已经归一化的向量, L2 和 cosine 的排序一样(05b: 距离² = 2 - 2cos), 但 distance 的数值含义不同, 阈值就没法用 "1 - distance = 余弦"来理解;
   向量没归一化时(某些本地模型)排序也会不同。所以要显式指定, 和 embedding 模型的用法保持一致
2. **k 从 3 到 10?** 这份语料上命中率在 k=3 就到 1.00, 再增大 k 只增加噪声(每次多带回 7 条无关 chunk)。交给 LLM(大语言模型) 时噪声会干扰回答、浪费 token(模型计数和计费的最小文本单位, 中文约 0.6 个 / 字)。
   选 k 的办法: 在自己的问题集上找"命中率不再上升"的最小 k, 再留一点余量; 第 8 周用 k=3~5 对比
3. **阈值能完美分开吗?** 不能(0.4 放过 1 个, 0.5 误杀 3 个)。"股票期权"分数高, 是因为样例文档里大量"公司、员工、报销、审批"之类的词, 和"公司股票期权"在话题上接近。
   结论: 阈值只能过滤明显无关的问题, "文档里没有答案"最终要靠 LLM 根据内容判断并回答"不知道"(第 8 周 prompt(提示词: 发给模型的完整输入) 约束)
4. **增量更新怎么判断?** 比较文件内容的哈希(source_hash)。只改切分参数时文件没变, 哈希不变, 机制发现不了。
   办法: 把切分配置(方法、size、overlap、parser 版本)也算进哈希, 或者配置变化时整库重建。同理, 换 embedding 模型也要重建
5. **为什么存模型名和维度?** 不同模型的向量不在同一个空间(05c e5: 混用等于随机猜), 维度不同会直接报错。存起来并在打开时检查, 就能防止"用新模型查旧索引"这种不报错却全错的情况
6. **换成 MongoDB 要改什么?** 新写一个 `MongoVectorStore(VectorStore)`, 实现 add_chunks / search / delete_source / count / sync_files(search 用 `$vectorSearch` 聚合, where 过滤换成它的 filter 语法)。
   不用改的: 解析、切分、embedding、入库流水线(indexing.py 只依赖 VectorStore 接口)、第 8 周的 RAG(检索增强生成: 先从资料库找到相关内容, 再让大模型依据这些内容回答) 逻辑

## 3. MongoDB Vector Search(组长方案, 只记要点, **未实测**)

以下来自我对官方文档的印象, 没有在本机验证, 用之前要查最新文档:
- Atlas(云托管)提供 Vector Search: 先在 collection 上建 vector 类型的搜索索引(指定字段路径、维度、相似度 cosine/euclidean/dotProduct), 查询用聚合管道的 `$vectorSearch` 阶段(queryVector、limit、numCandidates、filter)
- 好处: 业务数据和向量放在同一个库里, 不用额外维护向量库; metadata 过滤直接用 MongoDB 的查询能力
- 自建(非 Atlas)的 MongoDB 是否支持向量检索、需要什么版本和组件, 我不确定, 需要确认
- 对我们的代码: 只需要实现一个新的 VectorStore 子类(见上面第 6 题)

## 4. 怎么查看本地的 Chroma 库(2026-12-08)

- **安装方式**: `pipenv install chromadb==1.5.9`, 装在项目 `.venv/` 里; **嵌入式**(embedded: 数据库跟着 Python 程序一起运行, 不需要启动服务, 类似 SQLite)。为什么不用 Docker 起服务、还有哪些部署模式、怎么选: 见语雀"04 RAG > 向量数据库 > 问: 向量数据库有哪些部署模式?"
- **数据位置**: `.cache/chroma/`(git 忽略, 可删, 会自动重建)。`chroma.sqlite3` 存文本和 metadata(元数据: 出处信息); 每个 collection 一个 UUID 文件夹, 存 HNSW 向量索引
- **collection 命名**: 默认模型改成 qwen3-vl-embedding 后, collection 名会带上模型名(`sample_docs__qwen3-vl-embedding`); 不带后缀的 `sample_docs` / `sample_docs_120` / `sample_docs_480` / `naive_pipeline` 是第 7-8 周用收费模型 qwen3.7-text-embedding-flash 建的, 删掉后重跑老实验会再花钱

**终端**(进入项目目录, direnv 自动激活 .venv):

```bash
# 1. Python 直接看(已验证)
python -c "
import chromadb
c = chromadb.PersistentClient(path='.cache/chroma')
for col in c.list_collections():
    print(col.name, col.count(), col.metadata)
col = c.get_collection('sample_docs__qwen3-vl-embedding')
print(col.peek(2)['documents'])
print(col.get(where={'format': 'xlsx'})['documents'])
"
# 相似度查询用项目封装(会自动用同一个模型算查询向量)
python -c "
from framework.vector_store import ChromaVectorStore
for r in ChromaVectorStore('sample_docs').search('婚假有几天', k=3):
    print(round(r.score, 3), r.chunk.metadata['source'], r.chunk.text[:40])
"
# 2. 自带的终端浏览界面(命令和参数已确认存在, 界面未实际打开过)
chroma browse sample_docs__qwen3-vl-embedding --path .cache/chroma
# 3. 启动成服务器(别的程序要通过网络访问时才用); 默认只监听 localhost、没有认证, 不要改成 0.0.0.0
chroma run --path .cache/chroma --port 8000
```

服务器开着时, 不要再用 `PersistentClient` 同时写同一个目录(两个进程同时写有损坏风险)。

**VS Code**: 没有找到能确认可用的官方 Chroma 插件。做法: 把上面的 Python 代码放进 `.py` 或 Jupyter Notebook(`.ipynb`), 解释器选 `.venv/bin/python`; 或者用 SQLite 查看插件**只读**打开 `chroma.sqlite3` 看文本和 metadata(看不到向量, 不要改这个文件)。

### 4.1 `chroma run` 之后浏览器打开 localhost:8000 显示 404

不是端口转发失败: 404 是 Chroma 服务自己返回的(能拿到 HTTP 状态码, 说明请求已经到了服务端)。Chroma 服务**只提供 REST API, 没有网页界面**, 根路径 `/` 本来就没有内容。能打开的地址(本机 curl 实测):

| 地址 | 内容 |
|---|---|
| `http://localhost:8000/docs/` | Swagger UI(接口文档页面: 可以在网页上直接点按钮调用接口) |
| `http://localhost:8000/api/v2/heartbeat` | 心跳, 返回一个时间戳, 用来确认服务活着 |
| `http://localhost:8000/api/v2/tenants/default_tenant/databases/default_database/collections` | 所有 collection 的 JSON |

### 4.2 chroma.sqlite3 里的 21 张表

只读查看结果(2026-12-09): 有用的只有下面几张, 其余是锁、迁移记录、全文检索的内部结构。

| 表 | 存什么 | 行数 |
|---|---|---|
| `collections` | 每个 collection 的名字、维度、配置 | 5 |
| `collection_metadata` | collection 的 metadata(我们写的 embedding_model 等) | 10 |
| `segments` | 每个 collection 的存储分段(一个存 metadata, 一个存向量) | 10 |
| `embeddings` | 每条记录一行: 记录 id(`embedding_id` 就是我们的 chunk id)和所属分段 | 123 |
| `embedding_metadata` | 每条记录的 metadata, **一个字段一行**(键值表); 原文也在这里, key 是 `chroma:document` | 1347 |
| `embeddings_queue` | 写入日志, `vector` 列是二进制的 float32 向量 | 123 |
| `embedding_fulltext_search*` | 原文的全文检索索引(SQLite FTS) | - |

向量本身主要在每个 collection 的 UUID 文件夹里(HNSW 索引的二进制文件), 用表格工具看不了。
所以直接看 sqlite 很难读——一条记录被拆散在好几张表里。想看"一条记录长什么样", 用 `tools/chroma_peek.py`:

```bash
python tools/chroma_peek.py                                     # 列出所有 collection
python tools/chroma_peek.py sample_docs__qwen3-vl-embedding 3   # 前 3 条: id、原文、metadata、向量维度和前 8 个数
```

服务开着时它通过 HTTP 读, 没开时直接读文件, 都是只读。

### 4.3 tenant / database / collection / segment 在本项目里的实际值(2026-12-09)

概念解释(三层抽象、segment、21 张表怎么归类)见语雀"04 RAG > 向量数据库 > Chroma > 问: Chroma 的 tenant / database / collection 是什么?"。本项目实际情况:

- tenant 只有 `default_tenant`, database 只有 `default_database`(没指定时自动用默认值); 我们建的 5 个都是 collection
- 维度: 4 个旧 collection 是 1024 维(qwen3.7-text-embedding-flash), `sample_docs__qwen3-vl-embedding` 是 2560 维
- 5 个 collection × 2 个 segment = `segments` 表的 10 行; 例如 `sample_docs__qwen3-vl-embedding` 的向量分段 UUID 是 `8b562ae6-…`, 磁盘上就是这个文件夹
- **孤儿文件夹**: 磁盘上有 3 个 UUID 文件夹(`6e3f…`、`792f…`、`7f27…`)在 sqlite 里没有对应的 segment。推测是 07a 里建了又删的临时 collection(overlap_demo、incremental_demo)留下的向量文件, 删 collection 时没清掉(未核实)。不影响使用, 想清理可以直接删这 3 个文件夹
