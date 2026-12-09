# 第 7 周 向量数据库(Chroma)

> 实战笔记: 理论见"04 RAG 检索增强生成 > 向量数据库"。代码: [framework/vector_store.py](https://github.com/python-qiang/ai-engineer-journey/blob/main/src/framework/vector_store.py)、[week07_vector_db](https://github.com/python-qiang/ai-engineer-journey/tree/main/src/week07_vector_db)。

## 1. 设计: 一层薄接口

`VectorStore` 接口只有 add_chunks / search / delete_source / count / sync_files 几个方法, Chroma 是其中一个实现。
换成 MongoDB Vector Search(或 Qdrant、pgvector)只需要再写一个实现类, 解析、切分、RAG 逻辑都不用改。

## 2. 概念

- 为什么需要向量库: list 不持久、数据大了暴力搜索慢、没有过滤和增删改
- ANN(Approximate Nearest Neighbor, 近似最近邻): 用"可能漏掉极少数结果"换"快很多"; HNSW(分层可导航小世界图)是 Chroma 的默认索引, IVF(倒排文件)先聚类再只搜近的簇
- 选型: Chroma(轻量、学习和原型)、Qdrant / Milvus(生产级)、pgvector(PostgreSQL 插件)、MongoDB Atlas Vector Search(`$vectorSearch` 聚合阶段)、Pinecone(托管)

## 3. 实测(23 个 chunk 的小库)

- 建 collection 时指定 `{"hnsw": {"space": "cosine"}}`; Chroma 返回 distance = 1 - cos, 换算成相似度再用阈值
- metadata(元数据: 每段内容附带的出处信息, 如文件名、页码、章节) 值不能是 None(会报 `Cannot convert Python object to MetadataValue`); collection 名至少 3 个字符
- **不加过滤时, 2024 版旧规定(500 元)排在 2025 版新规定(600 元)前面**; `where={"year": {"$gte": 2025}}` 可以纠正——前提是入库时提取了年份
- top-k(取相似度最高的前 k 条资料): k=3 命中率就到 1.00, 再大只增加噪声
- 相似度阈值: 0.4 会放过"公司股票期权怎么行权"(0.406), 0.5 会误杀 3 个真问题——**阈值只能过滤明显无关的问题, 拒答最终靠 LLM**(大语言模型)
- 去重: 重叠很大的切分下, 前 5 名全是同一句话的片段; 3-gram Jaccard 去重后剩 2 条
- 增量更新: 按文件内容哈希判断变化, 只重新处理改动的文件, 删除的文件同步删掉; 但**只改切分参数时哈希不变, 发现不了**, 要把配置也算进哈希或整库重建
- 模型保护: 把 Embedding(向量嵌入: 把一段文本变成一串数字, 意思相近的文本数字也相近) 模型名和维度写进 collection metadata, 用别的模型打开直接拒绝(混用向量空间等于随机猜)
- 23 条数据上 HNSW 和暴力搜索的结果完全一致, ANN 的近似误差体现不出来

## 4. MongoDB Vector Search(要点, 未实测)

在 collection 上建 vector 类型搜索索引(字段路径、维度、相似度), 查询用 `$vectorSearch`(queryVector、limit、numCandidates、filter)。
好处是业务数据和向量在同一个库里。自建(非 Atlas)版本是否支持、需要什么组件, 用之前要查最新文档。

## 5. 怎么查看本地的 Chroma 库

- 安装: `pipenv install chromadb==1.5.9`, 嵌入式运行(跟着 Python 程序一起跑, 不用启动服务), 数据在项目 `.cache/chroma/`(`chroma.sqlite3` 存文本和 metadata, UUID 文件夹存 HNSW 索引)
- 终端: Python 里 `chromadb.PersistentClient(path='.cache/chroma')` -> `list_collections()` / `peek()` / `get(where=...)`; 自带 `chroma browse <collection> --path .cache/chroma` 终端浏览界面; `chroma run --path .cache/chroma --port 8000` 启动服务器(只监听本机、无认证, 不要对外开放)
- VS Code: 没有确认可用的官方插件; 用 `.py` 或 Jupyter Notebook 跑上面的代码(解释器选 `.venv/bin/python`), 或用 SQLite 查看插件只读打开 `chroma.sqlite3`
- 注意: 服务器开着时不要用 PersistentClient 同时写; collection 名带模型后缀, 换 embedding 模型会自动建新库
- `chroma run` 之后浏览器打开 `localhost:8000` 显示 404 是正常的: 服务只提供 REST API, 没有网页; 打开 `localhost:8000/docs/` 是接口文档页面(Swagger UI), 可以在网页上调用接口
- `chroma.sqlite3` 有 21 张表, 一条记录被拆散在 `embeddings`(id)、`embedding_metadata`(metadata 一个字段一行, 原文的 key 是 `chroma:document`)等几张表里, 向量主要在 HNSW 二进制文件里; 想看完整记录用仓库里的 `tools/chroma_peek.py`
- 完整命令见代码仓库 week07 notes §4
