# 自学续航指南(没有 AI 教练之后怎么继续)

> 写于 2026-12-08。这份仓库到目前为止: 第 1 周、第 2 周 §1-3 自己写完; 第 2 周 §4 做了一半; 第 5-8 周(RAG(检索增强生成: 先从资料库找到相关内容, 再让大模型依据这些内容回答) 全链路)在 Month 1 冲刺期由教练写代码、你 review。
> 下面是换一台电脑、换一个 AI 助手(或者完全自己)也能继续推进的全部信息。

## 1. 在新电脑上恢复环境

```bash
git clone https://github.com/python-qiang/ai-engineer-journey.git && cd ai-engineer-journey
cp .env.dev.example .env.dev          # 填 API_HOST、BEIJING_API_KEY; 需要语雀脚本时再加 YQ_CTOKEN / YQ_SESSION
echo 'source_env .env.dev' > .envrc && direnv allow
PIPENV_VENV_IN_PROJECT=1 pipenv install
ollama pull qwen3:4b && ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text-v2-moe && ollama pull embeddinggemma-2:270m
python src/week06_chunking/data/build_sample_docs.py    # 样例文档已入库, 这一步只在想重新生成时需要
python src/week08_naive_rag/rag_demo.py "婚假有几天?"     # 冒烟测试: 能答出 3 天并给出来源就说明全链路正常
```

常见坑:
- `ollama pull` 卡住 / IPv6 超时: `sudo sysctl -w net.ipv6.conf.<网卡>.disable_ipv6=1`(week05 notes §4)
- 百炼返回 403 `Free quota exhausted`: 免费额度按模型分别计算。默认配置 `DEFAULT_MODEL=auto` 会自动只用还有免费额度的模型(`python -m framework.free_models` 查看当前清单, 需要 .env.dev 里的 `BAILIAN_COOKIE`; 没有 cookie 时用代码里的备用清单)。控制台里给每个用到的模型打开"免费额度用完即停", 可以保证不扣费
- 缓存: `.cache/embeddings/`(向量)、`.cache/ocr/`、`.cache/chroma/`(向量库)都可以随时删, 会自动重建

## 2. 接下来按什么顺序学

| 顺序 | 内容 | 位置 | 说明 |
|---|---|---|---|
| 1 | 回到第 2 周 §4: 04b Part 2 从 5.5 步开始 | `src/week02_prompt/04b_*.py` 文件开头的任务说明 | 先写 `judge(pred, gt)` 和约 8 个纯 Python 测试, 再重跑 M1/M2(蒙提霍尔题措辞改过, 旧结果作废) |
| 2 | 04c-04e、第 2 周 §5 | 大纲第 2 周 | |
| 3 | 第 3 周 结构化输出、第 4 周 Function Calling | 大纲 | 第 8 周的 Triad 裁判输出 JSON 时就会用到第 3 周的内容 |
| 4 | 第 5-8 周"自己重写一遍"核心函数 | 见下方 §3 | 冲刺期是教练写的; 自己写一遍才真正掌握 |
| 5 | 第 9 周 LangChain 重构 RAG, 第 10 周 Advanced RAG | 大纲 | 第 10 周按第 8 周失败案例选技术(`docs/cross_week_deferrals.md` D3 末尾的对照表) |
| 6 | 第 11-20 周 | 大纲 | 北极星产品见大纲开头 |

## 3. 第 5-8 周: 自己动手补的部分

冲刺期约定的"核心函数由你自己写"没来得及做, 建议按这个顺序补(每个 20 行以内, 写完用文件里已有的测试或实验验证):

1. 余弦相似度: 把 `05b_cosine_search.py` 的 `cosine_similarity` 删掉自己写, 跑 `run_cosine_tests()`
2. hit@k(前 k 名命中率: 正确资料有没有排进前 k 名) 和 MRR(平均倒数排名: 正确资料排第 1 记 1 分、第 2 记 1/2 分……再取平均, 衡量排得有多靠前): `05c_model_selection.py` 的 `hit_at_k` / `reciprocal_rank`, 跑 `run_metric_tests()`
3. 分块: `framework/chunking.py` 的 `recursive_split`, 跑 06b 和 06c, 结果应该和 `week06_chunking/docs/notes.md` §4 接近
4. RAG prompt(提示词: 发给模型的完整输入) 拼接: `framework/rag.py` 的 `build_context` 和 strict prompt, 跑 08a, 应该 24/24

每个任务文件末尾都有"检查题", 参考答案在对应周的 notes 里——先自己回答, 再对照。

## 4. 学习方法(这几周验证过的)

- **先手写, 再用框架**: 第 9 周用 LangChain 重写时, 对照自己手写的版本, 记下框架省了什么、没省什么
  - "手写"指不用 AI 框架(LangChain、LlamaIndex 这类把整条流水线封装起来的), 不是什么库都不用。第 5-8 周的分工:

    | 手写(和 RAG 原理相关) | 用现成包(和原理无关的轮子) |
    |---|---|
    | 调模型 API(httpx 直接发请求)、余弦 / hit@k / MRR、暴力搜索、分块、RAG 流程和 prompt、评测与失败归因、`VectorStore` 接口和增量同步 | 文档格式读取(pymupdf、python-docx、openpyxl、beautifulsoup4)、向量数据库本身(chromadb, 内部的 HNSW(一种向量索引: 把向量连成多层的图, 先在上层粗跳再到下层细找) 索引)、数学计算(numpy) |

  - 框架从第 9 周开始引入: LangChain / LCEL(9)、BM25 和 Reranker(10)、语音模型(11)、MCP SDK(12)、LangGraph(13)、LangSmith / LangFuse(14)、评估库对比(16)、FastAPI(17)
- **实验结论要限定范围**: "在这份语料 / 这个模型 / 单次运行上"; 差 1 个样本的差异不当结论; 预期没复现也照实记录(05d 错误码、06c contextual header(上下文标题: 在切片开头加上"文件 | 章节", 让它脱离原文也知道在讲什么) 都是例子)
- **先归因再优化**: 失败先判断坏在解析、切分、检索还是生成(08b), 改 prompt 修不好解析问题
- **评测和调参分开**: dev(开发集: 用来看失败案例、做决策的那部分测试题) 集看失败、做决策, test(测试集: 只用来报告最终数字、调参时不看的那部分测试题) 集只报数字
- **每次改动跑回归**: 用已有的问题集(`week06_chunking/data/questions.json`、`week08_naive_rag/data/hard_questions.json`)重跑, 防止按下葫芦浮起瓢
- **文档和代码保持一致**: 实际做法偏离计划时, 同步大纲、任务说明、notes 三处

## 5. 换一个 AI 助手时怎么交代

把下面这段和 `.kiro/steering/coaching-rules.md` 一起发给新的助手:

```
我在按 docs/AI_Engineer_20周实战大纲.md 自学 AI 应用工程师(有 JS/Python 基础, AI 小白)。
规则: 我自己写代码, 你只给任务描述(中文, 含"需要掌握的 / 不需要关心的 / 练习 / 提示"), 一次一个任务文件;
代码、注释、print 用英文, AI 术语写成"英文(中文注解)"; 结论要限定实验范围, 不要过度概括;
开始新的一节前先 review 技术点是否过时, 并查 docs/cross_week_deferrals.md 里分流到这一节的内容。
当前进度见 README.md 的"当前进度", 下一步是 <填写>。
```

## 6. 语雀知识库

- 知识库: https://www.yuque.com/u26340578/lvgyg9 , 结构说明见库里的"00 知识库导航"
- 维护脚本和接口说明: `tools/yuque/README.md`; 每学完一周, 把 notes 精简后写进"13 AI Engineer 实战笔记", 在相关理论文档末尾加"实战补充"(`tools/yuque/publish_notes.py`)
- 整理前的完整备份在本地 `devenv_temp/yuque_backup/`(不入库; 换电脑前如需保留请自行拷走)
- cookie 会过期; 语雀网页版改版后脚本可能失效, 那时手动维护即可

## 7. 求职作品集可以直接用的材料

- `docs/knowledge_system_handbook.md`: 知识库与记忆系统选型手册(每个技术点怎么选、依据、实测数据; 附录是分享议程和 Demo)
- `src/week08_naive_rag/docs/failure_cases.md` + notes §3: 失败归因分析
- `src/week05_embedding/docs/notes.md` §9: 用检索指标做 Embedding(向量嵌入: 把一段文本变成一串数字, 意思相近的文本数字也相近) 选型
- `src/week02_prompt/docs/notes.md` §11-13: few-shot(少样本: 在提示词里给几个示例) 和 reasoning control 的反直觉实验结论
