# 进度与续做位置

> 这个文件只记"现在做到哪、下一步做什么、有哪些没定的事"。每完成一个任务就更新一次。
> 跨周次的分流决策见 `cross_week_deferrals.md`，整体完成情况见 README 的"当前进度"。

## 当前位置

**Week 10（Advanced RAG），未开始**

- Week 9 全部完成（2026-12-09）：01a-05b，结论和本周总结见 week09 notes（§7 是总结）；装了 langchain 1.5.3 一套和 dspy 3.5.0
  （Pipfile 固定）；新增 `framework/lc.py` 的 `chat_model()`
- Week 4 全部完成（2026-12-09）：01a-05a，结论和本周总结见 week04 notes（§6 是总结）；新增 `stream_chat` 的 `tools` /
  `tool_choice` / `parallel_tool_calls` / `tool_calls`（流式分片按 index 拼接）、`framework/tools.py`（`check_tool_protocol`、
  `tool_schema`、`ToolRegistry`）、`framework/agent.py`（`run_agent`），experiment runner 支持 tools
- Week 3 全部完成（2026-12-09）：01a-05a，结论见 week03 notes；`framework/structured.py`（strict schema、extract、
  extract_with_retry）和 `stream_chat` 的 `response_format` 参数是本周新增
- Week 2 全部完成（2026-12-09）：04c-05b 的结论见 week02 notes §14-18
- 运行结果和原始 JSON 在 `devenv_temp/test_results/week02/`、`week03/`、`week04/`、`week09/`（不入库）
- Week 2 验收里"每次 API 调用都能看到 Token 消耗和费用"没勾：token 一直有记录，费用没算（只用免费额度，单价没核实）

## 下一步

0. **模型选择（2026-12-09 用户要求）**：云端主力改用 qwen4-max，第二个用 kimi-k3.1-pro；不再用 deepseek-v4.1-flash；
   qwen4-35b-a3b 免费额度只剩约 138K，只用于小规模调用。每个实验开跑前用 `free_models.ensure_quota({模型: 预估 token})` 检查额度。
   本地弱模型不再用 qwen2.5:1.5b（太弱，结论没有参考价值）。本机的 qwen3:4b 摘要与 qwen3:4b-thinking 相同（359d7dd4bcda），
   是只会思考的 2507 版：`/api/show` 显示 thinking 只支持 true，Ollama 文档说这种模型 think=false 时"用最低档"，实测推理会写进正文。
   保持默认（开思考）时 thinking 和正文是分开的（OpenAI 兼容接口的字段名是 `reasoning`，`stream_chat` 已兼容）。
   CPU 上一次 13-86 秒，只适合少量题；是否拉 qwen3:4b-instruct-2507（非思考版）等用户决定
   百炼 CLI（`bl`）：`bl usage free` 能直接查免费额度、`bl usage freetier` 管理"用完即停"，可以替代 free_models.py 的无头浏览器抓取；
   安装要 `npm install -g`、鉴权要 API Key 或 OAuth，默认开遥测（可关），等用户决定是否安装
1. 开第 10 周前按 coaching-rules 做 review：每个任务文件前先跑 `tools/yuque/sync_quick_notes.py`；
   INDEX.md 里归到第 10 周的 🟡 材料（双路召回、GraphRAG 多跳、`repos/advanced-rag-techniques`）；
   第 5 周 05d 留下的"错误码 / 内部代号在小语料上没复现"要用更大的语料验证；第 8 周失败案例（h01 否定词、q08 多跳）是本周的靶子；
   北极星块的代码关系检索（调用图）
2. 第 9 周 03a 发现：换成 qwen3-vl-embedding 后 q08 多跳的第二跳没召回，开第 10 周时先确认检索基线
3. 可选：04e 留的消融实验；第 3 周 05a 留的两个未验证原因（弱模型复制上一次输出 / 读不懂英文错误信息）；
   第 4 周 02a 没做的"无意义工具名"对照

## 待用户决定

（暂无）

## 之后的路线

第 10 周 Advanced RAG → 第 11 周多模态 → 第 12 周 Agent + MCP → 阶段四

## 用户自己的待办（不阻塞教练推进）

- 回答各任务文件末尾的"讲给我听"检查题（第 2 周 04c-05b、第 3 周 01a-05a、第 4 周 01a-05a、第 9 周 01a-05b 都还没答）
- 重写 4 个核心函数：余弦、hit@k/MRR、`recursive_split`、`build_context`（见 `self_study_guide.md`）
- 确认百炼控制台"只用免费额度 / 用完即停"仍然开启
- 离职前拷走 `devenv_temp/` 和 `.env.dev`（都不在 git 里）；项目结束后退出语雀和阿里云登录，让 cookie 失效
