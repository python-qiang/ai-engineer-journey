# Week 5 学习笔记: Embedding 与向量检索基础

## 1. Embedding 模型选型: 要看哪些维度

> 结论先行: embedding 模型**不需要**和 LLM 同厂家。两者在 RAG 里解耦, LLM 只看到检索出来的文本, 看不到向量。
> 同厂家唯一的好处是同一个 API Key / 账单。
> 唯一的硬约束: **query 和 document 必须用同一个 embedding 模型编码**, 换模型就要重建索引。

按重要性排序:

| 维度 | 为什么重要 |
|---|---|
| 语言与模态支持 | 语言: 语料是中文还是中英混合? 纯英文模型处理中文会很差, 要选标明 multilingual(多语言) 的。模态(modality, 数据类型): 只有文本, 还是也有图片/视频/音频? 多模态 embedding(如 `embeddinggemma-2`、`qwen3-vl-embedding`)能把不同模态映射到同一个向量空间, 实现"用文字搜图片"; 纯文本模型做不到。语料只有文本时, 优先选纯文本模型或多模态模型的纯文本版本, 体积更小、更便宜 |
| 输入长度上限 | 决定 chunk 最大能多长(512 / 8192 token 差别很大), Week 6 分块会用到 |
| 向量维度 | 影响存储和检索速度; 支持 MRL(Matryoshka Representation Learning, 套娃表示学习: 向量可截断到更短维度)的模型可降维省存储 |
| 参数量 / 体积 | 本地跑要看内存和速度。embedding 模型通常比 LLM 小得多 |
| 检索效果 | 参考 MTEB(Massive Text Embedding Benchmark, 文本嵌入评测榜) 的 Retrieval / C-MTEB(中文榜), 只作参考; 最终以自己语料上的 hit@k / MRR 为准 |
| query/doc 指令前缀 | 部分模型要求给 query 和 document 加不同前缀, 不加会掉点, 要看模型卡 |
| 成本 | 云端按 token 计费; 本地免费, 只占算力 |
| 许可证 | 学习用途基本不用管; 做产品前再看 |
| 可用性(实测发现) | 云端模型**随地域(region)不同而不同**, 选型前先确认自己的地域有哪些模型 |

## 2. 候选模型信息(2026-12 从官方页面读取, 未实测)

来源: ollama.com/library 对应页面。下面的数字是页面标注, 不是我们的实验结果。

| 模型 | 体积(Ollama tag) | 维度 | 输入上限 | 语言 | 前缀要求 | 备注 |
|---|---|---|---|---|---|---|
| `nomic-embed-text-v2-moe` | 958MB | 768(可截到 256, MRL) | 512 tokens | ~100 种语言 | query 加 `search_query: `, doc 加 `search_document: ` | MoE(Mixture of Experts, 混合专家)架构, 475M 总参数 / 305M 推理激活参数; 权重和训练数据全开源 |
| `embeddinggemma-2` | 270m: ~0.3GB / 440m: ~0.7GB / 570m: ~1GB / 740m: 1.3GB | 768(可截到 128/256/512) | 页面正文写 8K; tag 列表显示 256K(**两处不一致, 待实测**) | 100+ 种语言 | 有 task 指令前缀, 具体写法看模型卡 | 多模态(文本/图/视频/音频); 只用文本时可选 270m tag |

本地实测(`ollama show` + `/api/embed` 输入"你好", 2026-12-04):

| 模型 | 实际体积 | 参数量 | context length(元数据) | 输出维度 | 量化(quantization) |
|---|---|---|---|---|---|
| `nomic-embed-text-v2-moe` | 957MB | 475.29M | 512 | 768 | F16 |
| `embeddinggemma-2:270m` | 303MB | 271.00M | 262144 | 768 | Q8_0 |

- gemma 元数据里的 `embedding length 512` 是模型内部维度(hidden size, 隐藏层维度), 经投影层输出 768, 和页面 "Projection Layer 512→768" 一致。
- gemma 元数据写 256K, README 正文写 8K, 两者仍矛盾。元数据只代表"能接受多长", 不代表"多长还能编码得好"。05a 的超长文本实验来验证。
- 两个模型的 query/doc 前缀写法不同, 05a 先不加前缀, 05c 选型时对比加 / 不加。

注意:
- 两个模型的 benchmark 分数用的评测集不同(nomic 页面用 BEIR/MIRACL, gemma 页面用 MTEB multilingual), **不能互相比大小**, 以 05c 在自己语料上的 hit@k / MRR 为准。
- nomic 的 512 token 上限对 Week 6 的 chunk 大小有约束: chunk 不能超过它。
- 云端候选(百炼): 见下面第 2.1 节。

### 2.1 百炼文本 embedding(北京地域, 2026-12 官方文档)

| 模型 | 维度(可选, 默认 1024) | 单次最多条数(batch) | 单条上限 | 价格(元/千 token) | 免费额度 |
|---|---|---|---|---|---|
| `qwen3.7-text-embedding` | 2560 ~ 256 | 20 | 128K | 0.0005 | 100 万 token, 开通后 90 天内 |
| `qwen3.7-text-embedding-flash` | 1024 ~ 256 | 20 | 128K | 0.000125 | 同上 |
| `text-embedding-v4`(Qwen3-Embedding 系列) | 2048 ~ 64 | 10 | 8192 | 0.0005 | 同上 |

- 新加坡地域的模型列表和价格不同(没有 flash, 也没有免费额度)。印证了"可用模型随地域变化"
- 成本量级: flash 是 0.125 元/百万 token。学习阶段的语料(几万到几十万 token)花费在几分钱级别
- 两套接口:
  - OpenAI 兼容: `POST {API_HOST}/compatible-mode/v1/embeddings`, 参数 `model` / `input`(string 或 list) / `dimensions`
  - DashScope 原生: `POST {API_HOST}/api/v1/services/embeddings/text-embedding/text-embedding`, 多出
    `text_type`(`query` / `document`, 用于非对称检索(asymmetric retrieval: 短问题去搜长文档)) 和 `instruct`(给 query 加任务说明, 文档称约有 1%-5% 提升);
    还支持 `output_type=sparse`(稀疏向量, 第 10 周 Hybrid Search 用得上)
  - **OpenAI 兼容接口没有 `text_type`**: 想区分 query/document 只能走原生接口。05c 选型时可以对比这一点
- usage: flash 返回 `prompt_tokens` + `total_tokens`, 其他模型只返回 `total_tokens`

### 2.2 Ollama 也有 OpenAI 兼容接口(本地实测)

- `POST http://localhost:11434/v1/embeddings` 返回结构和百炼的 OpenAI 兼容接口一样(`data[i].embedding`, `usage`)
- `embeddinggemma-2:270m` 传 `dimensions: 256` 实际返回 256 维(MRL 截断生效)
- 意味着 `embed()` 可以本地 / 云端共用一套请求代码, 只换 base URL 和 model
- Ollama 原生接口 `/api/embed` 返回的是 `{"embeddings": [[...]]}`, 结构不同

## 3. 概念澄清: 输入上限 != 应该用的 chunk 大小

输入上限(context)只是"最多能塞多少", 不是"该塞多少"。chunk 太大会把多个主题混进同一个向量,
检索时语义被稀释。所以即使模型支持 128K, 分块仍然要做(Week 6 会做对比实验)。

## 4. 环境排障: `ollama pull` 超时(IPv6 有路由但不通)

- 现象: `pulling manifest` 卡住, 或报 `dial tcp [2606:...]:443: i/o timeout`
- 诊断: `curl -4` 访问 registry / R2 正常, `curl -6` 全部超时, 说明本机 IPv6 有默认路由但出不了网。Ollama 服务走了 IPv6, 没有回退到 IPv4
- `/etc/gai.conf` 已设 IPv4 优先, 对 Ollama 无效(它是 Go 程序, 推测不走系统的地址排序)
- 解决: `sudo sysctl -w net.ipv6.conf.enp1s0.disable_ipv6=1` 后重新 pull 成功。重启后恢复, 下次 pull 失败时再执行一次

## 5. 手写 embed() 发现的痛点(留给第 9 周框架对比)

- `input` 除了文本还支持 file object; 各模型支持的 `dimensions` 取值不同; 各厂家参数名和特有功能不同(百炼原生接口 `text_type` / `instruct` / sparse, nomic 用文本前缀)
- 当前处理: `embed()` 只收文本, 文件读取放到 Week 6 的解析阶段; `dimensions` 不在本地校验, 传错由 API 报错; 特有功能用到时再加
- 第 9 周验证(以下是预期, 未核实): 框架统一了调用接口、分批(batching)和 query/document 两个入口; 但 dimensions 取值校验、各厂家独有功能、文件输入大概率仍要自己处理或不支持

## 6. 实验 1 的发现: 计费 token 与向量长度(qwen3.7-text-embedding-flash, 2026-12-04 实测)

| 文本 | 本地 Qwen tokenizer | API total_tokens | 差值 | 向量长度的平方(norm²) |
|---|---|---|---|---|
| 你好 | 1 | 17 | 16 | 1.0006 |
| 我喜欢吃苹果 | 3 | 19 | 16 | 0.9991 |
| 我爱吃水果 | 3 | 19 | 16 | 1.0000 |
| 苹果公司股价上涨 | 3 | 19 | 16 | 0.9993 |
| 30 字左右的长句 | 15 | 31 | 16 | 0.9997 |

- **每条输入固定多算 16 个 token**: 5 条一起发(batch)的总数是 105 = 本地合计 25 + 5 × 16, 说明开销按"条"算, 不按"请求"算。
  这 16 个 token 具体是什么(推测是服务端套的模板/指令), 文档没写
- 成本含义: chunk 切得越碎, 固定开销占比越高(3 token 的短句实际按 19 计费)。Week 6 定 chunk 大小时要考虑
- 向量已经 L2 归一化(normalize, 长度 = 1): norm² 在 0.999~1.001 之间, 小偏差推测来自服务端的低精度计算。
  意义: 归一化后余弦相似度 = 点积(05b 会用到)
- 本地 tokenizer 用的是对话模型的分词器, 和 embedding 模型的分词器是否完全一致没有确认; 但 5 条差值完全一致, 结论可信

## 7. 05a 实验 2-4 结果(2026-12-04 实测)

> 实验环境: 共享开发机, 8 核纯 CPU(无 GPU), 当时负载约 6.8, 14 个用户在线。
> 本地延迟受 CPU 争抢影响很大; 云端延迟包含这台机器到北京地域的网络往返。
> 下面的数字只代表这个环境, 不能推广成"本地 / 云端谁更快"。

**同一句话两次调用, 云端返回的向量不完全一样**:"我喜欢吃苹果"在实验 1 和实验 2 里,
第 2 维分别是 -0.0117 和 -0.0112。推测原因是服务端的 GPU 批处理和低精度计算。
影响: 不能用"向量完全相等"判断两段文本相同; 文档入库后不要每次重新 embed 再拿来比对。

**实验 3: 单次延迟**(输入"我喜欢吃苹果", cold 是卸载模型后的第一次调用, 其余是 5 次热调用)

| 模型 | 维度 | cold ms | median ms | min | max |
|---|---|---|---|---|---|
| qwen3.7-text-embedding-flash(云端) | 1024 | 932 | 972 | 830 | 1830 |
| embeddinggemma-2:270m(本地) | 768 | 8704 | 3760 | 3543 | 4107 |
| nomic-embed-text-v2-moe(本地) | 768 | 5787 | 1574 | 1483 | 1586 |

- 本地冷启动比热调用多出 4~5 秒, 主要是加载模型。Ollama 默认空闲 5 分钟后卸载(`ollama ps` 的 UNTIL 列可以看到)
- 在这台机器上, gemma 虽然参数更少, 却比 nomic 慢一倍多。一个可能的原因是 gemma 默认上下文 4096, nomic 只有 512(见 `ollama ps` 的 CONTEXT 列), 但没有验证

**实验 4a: 10 条文本, 逐条发 vs 一次批量发**(3 轮取中位数)

| 模型 | 逐条 | 批量 | 批量快多少 |
|---|---|---|---|
| 云端 flash | 13568 ms | 2323 ms | 约 5.8 倍 |
| 本地 gemma | 33420 ms | 31201 ms | 几乎不变 |

- 云端的大头是每次请求的网络往返, 批量把 10 次往返合成 1 次, 所以快很多
- 本地没有网络开销, 时间几乎全花在 CPU 计算上, 而计算量不会因为批量而变少
- 结论: 入库时对云端一定要批量; 本地在纯 CPU 环境下, 批量基本不提速

**实验 4b: batch 上限**: 文档写最多 20 条, 实际传 21 条没有报错, 返回了 21 个向量。
文档上限可能没有严格执行, 也可能 OpenAI 兼容接口和原生接口的限制不同。代码里仍按 20 条分批, 不依赖这个行为。

**实验 4c: 超长输入, 两种行为截然不同**
- 本地 nomic(上限 512 token): 传 3500 字, **不报错, 静默截断**, usage 显示正好 512 token。后面的内容直接丢掉, 调用方察觉不到
- 云端 flash(上限 128K): 传 42 万字, 返回 HTTP 400, 信息很清楚:
  `maximum context length is 131072 tokens. However, your request has 240047 input tokens`
- 影响: 静默截断比报错更危险。chunk 超过模型上限时, 检索时就找不到尾部的内容。
  Week 6 分块时要保证 chunk 的 token 数小于所选模型的上限(nomic 是 512)
