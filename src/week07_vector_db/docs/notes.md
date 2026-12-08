# Week 7 学习笔记: 向量数据库

代码: `framework/vector_store.py`(VectorStore 接口 + ChromaVectorStore)、`framework/indexing.py`(入库流水线)、`07a_chroma_vector_store.py`(实验)。
环境: chromadb 1.5.9, 云端 qwen3.7-text-embedding-flash, 第 6 周的 6 个样例文档。单次运行。

## 1. 结果(2026-12-07)

- **入库**: 6 个文件 -> 23 个 chunk(按章节递归切分 240 字, overlap 20%, 带 contextual header; 扫描件做了 OCR)。
  每个 chunk 的 metadata: source、format、page、section、kind、chunk_index、year(从文件名推断)、source_hash(文件内容哈希, 用于增量更新)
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
- **HNSW vs 暴力搜索**: 24 个问题的 top-1 和 top-5 顺序全部一致(数据只有 23 条, ANN 的近似误差体现不出来)

## 2. 检查题参考答案

1. **为什么指定 cosine?** embedding 是按余弦相似度训练和评测的; Chroma 默认是 L2(欧氏距离)。对已经归一化的向量, L2 和 cosine 的排序一样(05b: 距离² = 2 - 2cos), 但 distance 的数值含义不同, 阈值就没法用 "1 - distance = 余弦"来理解;
   向量没归一化时(某些本地模型)排序也会不同。所以要显式指定, 和 embedding 模型的用法保持一致
2. **k 从 3 到 10?** 这份语料上命中率在 k=3 就到 1.00, 再增大 k 只增加噪声(每次多带回 7 条无关 chunk)。交给 LLM 时噪声会干扰回答、浪费 token。
   选 k 的办法: 在自己的问题集上找"命中率不再上升"的最小 k, 再留一点余量; 第 8 周用 k=3~5 对比
3. **阈值能完美分开吗?** 不能(0.4 放过 1 个, 0.5 误杀 3 个)。"股票期权"分数高, 是因为样例文档里大量"公司、员工、报销、审批"之类的词, 和"公司股票期权"在话题上接近。
   结论: 阈值只能过滤明显无关的问题, "文档里没有答案"最终要靠 LLM 根据内容判断并回答"不知道"(第 8 周 prompt 约束)
4. **增量更新怎么判断?** 比较文件内容的哈希(source_hash)。只改切分参数时文件没变, 哈希不变, 机制发现不了。
   办法: 把切分配置(方法、size、overlap、parser 版本)也算进哈希, 或者配置变化时整库重建。同理, 换 embedding 模型也要重建
5. **为什么存模型名和维度?** 不同模型的向量不在同一个空间(05c e5: 混用等于随机猜), 维度不同会直接报错。存起来并在打开时检查, 就能防止"用新模型查旧索引"这种不报错却全错的情况
6. **换成 MongoDB 要改什么?** 新写一个 `MongoVectorStore(VectorStore)`, 实现 add_chunks / search / delete_source / count / sync_files(search 用 `$vectorSearch` 聚合, where 过滤换成它的 filter 语法)。
   不用改的: 解析、切分、embedding、入库流水线(indexing.py 只依赖 VectorStore 接口)、第 8 周的 RAG 逻辑

## 3. MongoDB Vector Search(组长方案, 只记要点, **未实测**)

以下来自我对官方文档的印象, 没有在本机验证, 用之前要查最新文档:
- Atlas(云托管)提供 Vector Search: 先在 collection 上建 vector 类型的搜索索引(指定字段路径、维度、相似度 cosine/euclidean/dotProduct), 查询用聚合管道的 `$vectorSearch` 阶段(queryVector、limit、numCandidates、filter)
- 好处: 业务数据和向量放在同一个库里, 不用额外维护向量库; metadata 过滤直接用 MongoDB 的查询能力
- 自建(非 Atlas)的 MongoDB 是否支持向量检索、需要什么版本和组件, 我不确定, 需要确认
- 对我们的代码: 只需要实现一个新的 VectorStore 子类(见上面第 6 题)
