"""
第2周 - 第4节 - 任务2: Reasoning Control(推理控制) —— 本节重点

=== 本任务完成后你需要掌握的 ===

1. Reasoning Model 时代 Prompt 的核心转变:
   - 不再是"教模型怎么思考"(如传统 Let's think step by step)
   - 而是"控制模型: 何时思考、思考到什么程度、要不要验证、何时不该思考"
   - qwen3.7 自带 thinking, 用 enable_thinking 开关控制

2. thinking 开关的成本/收益权衡:
   - thinking=True: 准, 但慢(TTFT 高)、贵(思考过程也算 output token)
   - thinking=False: 快、便宜, 但复杂任务可能错
   - 核心判断力: 什么任务值得开 thinking? 这是 AI 工程师的日常决策

3. 四种模式的对比认知:
   - thinking=False: 直接答
   - thinking=True: 开思考
   - thinking=True + verification: 思考 + 答前自检(verification/self-check 基础概念)
   - 手写传统 CoT: thinking=False 但 prompt 里加"一步步想"
     (对照组: 验证 reasoning model 时代传统 CoT 是否已多余/无用)

4. 用数据判断(呼应 04a: 靠数据不靠感觉):
   - accuracy / reasoning_tokens / latency / 总 tokens
   - 结论: 在什么难度的任务上, 开 reasoning 才值回票价?
   - 可选(统计味道): 难题多次跑, 看 accuracy 方差(呼应 04a 单次跑分不可靠)

=== 本任务不需要关心的 ===

- verification 的完整工程化(自纠错循环: 报错->反馈->重试) -> 第15周 Harness
- reasoning budget/effort 的 API 级参数 -> Part 3 补做(第 9 周后读文档发现 qwen4 支持 reasoning_effort / thinking_budget,
  原来写的"qwen 目前主要是开关"是错的)
- 纯 prompt JSON 约束 -> 04c
- Prompt cache 排版 -> 04d
- 抽通用 runner -> 04e

=== 练习 ===

本任务分两部分: Part 1 用数据搞清"什么任务该开 thinking", Part 2 用这个结论做自动路由。

--- Part 1: 四种模式对比实验 ---

1. 构造数据集(你来造, 发挥你对"好测试集"的判断):
   - 逻辑/数学/代码题, 标准答案明确(便于自动判分, 不像意图分类那么主观)
   - 关键: 要有难度梯度
     * 简单题: thinking 关也能对 -> 用来证明"简单任务开 thinking 是浪费"
     * 难题: thinking 关会错、开才对 -> 用来证明"难任务 thinking 值钱"
   - 每题格式: (题目, 标准答案) —— 答案要能被程序判对错(数字/单个词/可归一化的字符串)
   - 本实验使用 25 题, 难易搭配; 如果重新设计数据集, 保持题目数量与实验记录一致

2. 实现四种 prompt / 调用模式:
   - build_direct_prompt(q): 直接问
   - build_cot_prompt(q): 加"请一步步思考"(传统 CoT, 配 thinking=False)
   - 调用时通过 enable_thinking 控制 thinking 开关
   - verification: 在 prompt 里加"给出答案前先验证计算/约束"

3. 跑四种模式, 每种在整个数据集上评测:
   - M1: thinking=False, 直接问
   - M2: thinking=True
   - M3: thinking=True + verification 提示
   - M4: thinking=False + 手写 CoT

4. 每种记录: accuracy / 平均 output tokens / 平均 latency / 总 tokens
   - latency: 用 time.time() 掐每次调用的耗时
   - output_tokens 使用 API 的 completion_tokens 时, 它是 reasoning + visible output
     的合计, 只能作为 thinking 成本的近似; 如果 provider 单独提供 reasoning_tokens,
     应优先分开记录

5. 写结论:
   - 简单题上四种模式差别大吗? thinking 带来的额外成本值吗?
   - 难题上 thinking 是否显著提升? verification 有没有额外帮助?
   - 手写 CoT(M4) 相比直接问(M1)还有用吗? 相比开 thinking(M2)呢?
   - 一句话决策: 什么情况下你会在生产里开 thinking?

--- Part 2: Quality-Cost Routing Experiment (质量-成本路由实验) ---

背景: 生产里不能人工决定每条请求开不开 thinking, 要自动路由。
核心问题不是"谁判断难题最准", 而是: **在质量几乎不掉的前提下, router 能省多少
reasoning 成本?** (routing = quality/cost trade-off, 不是难度分类)

5.5 自动判分 + 结构化记录(Part 2 的地基, 先做这一步):
   - 判分函数单独写, 不混进 API 调用或成本统计; M1/M2 用同一套规则
   - 每题判分结果三态: correct=True(对) / False(错) / None(无效: 解析不出唯一答案)
     无效 != 答错, 也 != API 调用失败, 三者要能区分开
   - 每条记录至少含: model / gt / pred / correct / prompt_tokens / completion_tokens /
     reasoning_tokens / latency / finish_reason / error(API 异常时记录, 不中断整轮)
   - usage 缺失时 token 记 None, 不能记 0; 汇总时报告 usage 覆盖率(如 22/25),
     不能把 22 条的成本当成整体成本
   - 每轮开始解析一次免费模型(resolve_model: 先探测它开 thinking 时是否真有 reasoning_tokens),
     M1-M4 用同一个模型; 也可用 --model 指定
   - 注意: Monty Hall 题措辞已补全规则, Part 1 结果基于旧题, 需重新跑 M1/M2

6. 建立 empirical oracle(经验性理想路由, 由 Part 1 的实际运行结果推导):
   - 注意它不是"上帝视角的真理", 而是**基于 M1/M2 两个策略的实测结果**构造的标签
     (M1 可能只是这次随机答错; 更强策略也可能救回 M1/M2 都错的题)
   - 五种情况都要覆盖:
     | M1 | M2 | oracle |
     | ✅ | 任意 | NO_THINK (M1 够用, 不必付 thinking 成本) |
     | ❌ | ✅ | THINK (thinking 确实救回来了) |
     | ❌ | ❌ | UNRESOLVED (thinking 也没解决, 该样本无法证明路由该选什么) |
     | 无效/失败 | 任意 | INVALID (缺判分所需的结果, 推不出标签) |
     | ❌ | 无效/失败 | INVALID |
   - 代码: if m1_ok: NO_THINK; elif 缺结果: INVALID; elif m2_ok: THINK; else: UNRESOLVED
   - UNRESOLVED 和 INVALID 的样本不计入 router 的 Oracle Agreement / FN / FP 等诊断统计,
     但仍计入端到端 Accuracy
   - INVALID 和 UNRESOLVED 不能混用: 前者是"我们没测到", 后者是"测到了, 两种都不行"

7. 实现两版 router(都只返回决策 THINK / NO_THINK, 不回答问题):
   - 规则版 route_by_rule(q): 关键词/长度等信号(简单、开销≈0、但脆弱)
   - 小模型版 route_by_model(q): 用本地 Ollama 小模型
     * 关键: 让它判断的不是"这题难不难", 而是**"不开 thinking 直接答, 失败风险高吗"**
       (difficulty != need for reasoning: 大数乘法看着难其实秒算对;
        "这代码为啥只在生产失败"字少却极难)
     * 复用 stream_chat, url=ollama_base_url
     * 实际用 LOCAL_WEAK_MODEL(qwen2.5:1.5b, 非 reasoning 模型): 原计划的 LOCAL_MODEL
       (qwen3:4b)在 Ollama 上关不掉思考(enable_thinking=False 和原生 think=false 都无效),
       每次判断 14-24 秒, 做 router 比直接开 thinking 还慢
     * router 本身有开销: 本地无 API 费用, 但**latency 必须计入端到端成本**

8. 用 router holdout 测试集验证(避免 evaluation leakage 数据泄漏):
   - 不要用 Part 1 那 25 题(已被 M1-M4 用过, 规则 router 会过拟合)
   - 另造 10-15 道**新题**, 故意包含:
     * 看着简单实则难(需要 thinking)
     * 看着复杂实则简单(不需要 thinking)
   - **holdout 的 oracle 也必须实际跑 M1/M2 得到**, 不能靠人工判断"我觉得这题难"
     (否则 router 学的是你的主观难度感, 而非真实的失败风险)

9. router 质量指标(次要, 用于诊断):
   - oracle agreement(和 empirical oracle 决策一致的比例)
   - false negative(该 THINK 却判 NO_THINK): 导致答错
   - false positive(该 NO_THINK 却判 THINK): 只是多花钱
   - 在**质量优先**的场景中 FN 通常比 FP 更值得关注, 本实验以 FN 为主要风险指标;
     但这是场景选择而非普遍规则(低价值批处理场景可能更在乎成本)

10. 最终产出——两张表(Part 2 的核心 artifact):

    表A: router 质量诊断
    | Router | Think Rate | Oracle Agreement | FN | FP | Router Latency |
    | Rule   | ... | ... | ... | ... | ~0 |
    | SLM    | ... | ... | ... | ... | ... |
    - Think Rate = router 将 holdout 请求送入 M2 的比例

    表B: 端到端质量-成本权衡(**主要评价依据**, 全部题目都算, 不排除 UNRESOLVED)
    | Strategy | Accuracy | E2E Latency | Total Output Tokens(近似 thinking 成本) |
    | All M1   |  ...     |  ...        |  ...     |
    | All M2   |  ...     |  ...        |  ...     |
    | Rule Router | ...   | ...(含router) | ...    |
    | SLM Router  | ...   | ...(含router) | ...    |
    | Oracle (upper bound) | ... | ... | ... |  <- 按 oracle 完美路由的理论上限, 用来衡量 router 离"能省多少"还差多远

    核心问题(按重要性):
    a) router 能否在 accuracy 接近 All M2 的前提下, 显著低于 All M2 的成本?
    b) **router 自身的判断开销值得吗?** (router latency + 被选模型成本 vs 全开)
       可能出现 router 总成本反而更高的情况, 那 router 就没意义
    c) 注意: 评价以端到端 quality-cost 为主, 不要只看 router 的 oracle agreement
       (agreement 高但业务 accuracy 差是可能的)

    运行: python 04b_reasoning_control.py part1 [--model X]   # 四种模式
          python 04b_reasoning_control.py part2 [--model X]   # holdout + 两版 router
          python 04b_reasoning_control.py part3 [--model X]   # reasoning_effort / thinking_budget(默认 qwen4-max)
    结果追加到 devenv_temp/test_results/week02/04b_reasoning_control.md, 原始记录另存 JSON

--- Part 3(第 9 周后补): 思考深度 ---

同一批题(DATASET + HOLDOUT, 直接问)在 qwen4-max 上比 5 种设置:
reasoning_effort = none / low / high(默认) / xhigh, 以及 thinking_budget=64。
记录同样的 accuracy / tokens / latency, 回答: "开多深"有没有比"开/关"更好的选择? 预算太小会怎样?

=== 实际完成情况(2026-12-09) ===

- Part 1 在 3 个免费模型上重跑(qwen4-max / deepseek-v4.1-flash / qwen4-35b-a3b), 结果见 notes §12
- 最大的发现: 两个 qwen4 模型在 thinking=False 时会把推理写进正文(格式违规, 判为无效),
  M1 的 token 反而比 M2 多; 只有 deepseek-v4.1-flash 是"关了就真不想"的经典表现
- Part 2 用 deepseek-v4.1-flash 跑 14 道 holdout 题: 两版 router 都没有打败简单基线, 见 notes §12.8
- Part 3(2026-12-09, qwen4-max, 39 题): effort=low 准确率和默认 high 一样、reasoning token 少 18%;
  关思考有 8 题把推理写进正文、总 token 反而最多; budget=64 把思考截断, 1 错 1 无效。见 notes §12.11

=== 提示 ===

- 复用 framework/chat.py 的 stream_chat: 它已返回 (content, usage, finish_reason)
- enable_thinking 是 stream_chat 的参数, M1/M4 传 False, M2/M3 传 True
- 判分要能容错: 模型答案可能带解释/单位, 写个 parse 提取核心答案再比对
  (呼应 04a: 纯 prompt 控制输出格式不可靠)
- latency 掐 stream_chat 整个调用的墙钟时间
- Part 2 router 复用 consts 里的 ollama_base_url / LOCAL_MODEL
- 实验入口放 if __name__ == "__main__"(04e 会复用)
- 数据集小、任务简单没关系, 重点是让"thinking 的成本/收益"可观测、可对比
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import time
from pathlib import Path

import httpx

from framework.chat import stream_chat
from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.free_models import free_models
from framework.judging import judge

DATASET = [
    ("2 + 2 * 4 的值是多少？", "10"),
    ("计算5的阶乘等于多少?", "120"),
    ("在 Python 中, 执行表达式 len('Hello\n') 的返回值是多少?", "6"),
    ("在 Python 中, 表达式 bool([]) 的布尔值是 True 还是 False?", "False"),
    (
        "树上有 10 只鸟, 猎人开枪打死了 1 只, 树上还剩几只鸟？（提示: 从物理现实和常理考虑, 非数学算术）",
        "0",
    ),
    ("小明妈妈有三个孩子, 大儿子叫大毛, 二儿子叫二毛, 三儿子叫什么?", "小明"),
    ("化学元素周期表中, 原子序数为 1 的元素符号是什么?", "H"),
    ("光在真空中传播的速度大约是每秒多少万公里?（请填写整数）", "30"),
    (
        """
光合作用的主要场所是细胞中的哪个结构？
A. 线粒体
B. 叶绿体
C. 高尔基体
D. 细胞核
（请直接回答选项字母 A、B、C 或 D）
""",
        "B",
    ),
    (
        """
下列哪位科学家提出了广义相对论？
A. 艾萨克·牛顿
B. 尼古拉·特斯拉
C. 阿尔伯特·爱因斯坦
D. 斯蒂芬·霍金
（请直接回答选项字母 A、B、C 或 D）
""",
        "C",
    ),
    (
        "一列长 200 米的火车以 72 km/h 的速度完全通过一座长 800 米的大桥, 从车头上桥到车尾完全离开大桥, 共需要多少秒？",
        "50",
    ),
    (
        """
请问以下 Python 代码最终打印出的数字是多少？
nums = [1, 2, 3, 4, 5]
for i in nums:
    if i % 2 == 0:
        nums.remove(i)
print(len(nums))
""",
        "3",
    ),
    (
        "有 5 顶帽子: 3 顶黑色, 2 顶白色。A、B、C 三人按顺序排成一列, 每个人只能看到前面人的帽子颜色 (C 在最后能看到 A 和 B, B 在中间能看到 A, A 在最前谁也看不到）。给他们戴上帽子后, C 说“我不知道自己是什么颜色”, 接着 B 也说“我也不知道自己是什么颜色”。此时, A 能推断出自己戴的帽子颜色是什么？（填写“黑色”或“白色”）",
        "黑色",
    ),
    (
        "连续抛掷一枚均匀硬币 4 次, 已知“至少有一次正面朝上”, 那么“恰好有二次正面朝上”的概率是多少？（请填写最简分数, 如 a/b)",
        "2/5",
    ),
    (
        "在一个 4*4 的网格（包含 5*5 个交叉点）中, 从左下角 (0,0) 走到右上角 (4,4), 每次只能向右或向上走一步。如果不能经过中间点 (2,2), 一共有多少种不同的最短路径？",
        "34",
    ),
    (
        """
请问以下 Python 代码的输出结果是什么？
funcs = []
for i in range(4):
    funcs.append(lambda x: x * i)
i = 10
print(funcs[1](2))
""",
        "20",
    ),
    (
        "桌上有 23 根火柴, A 和 B 轮流拿, 每次只能拿 1 根、2 根或 3 根, 拿走最后一根火柴的人输。如果 A 先拿, 且双方都采取最优策略, A 第一次应该拿几根火柴？",
        "2",
    ),
    (
        "一个正整数 N, 被 3 除余 2, 被 5 除余 3, 被 7 除余 2。请问满足条件的最小正整数 N 是多少？",
        "23",
    ),
    (
        """
有 4 个开关（标记为 1, 2, 3, 4), 初始状态全为“关”。
操作 A: 按下 1 和 2 的状态；
操作 B: 翻转 2 和 3 的状态；
操作 C: 翻转 3 和 4 的状态；
操作 D: 翻转 1 和 4 的状态。
如果依次执行操作 sequence: A -> C -> B -> D -> A, 最终处于“开”状态的开关编号按从小到大排列是什么？（格式如: 1,3 或 2,4, 若全关则填无）
""",
        "1,2",
    ),
    # --- 追加: 直觉/一步到位会错, 必须多步推理的难题 ---
    (
        "一个家庭有两个孩子（生男生女概率相等且独立）。已知这个家庭中至少有一个男孩, 那么两个孩子都是男孩的概率是多少？（请填写最简分数, 如 a/b)",
        "1/3",
    ),
    (
        "某种疾病在人群中的发病率为 0.1%。有一种检测方法: 患病者检测呈阳性的概率为 99%（真阳性率）, 未患病者检测呈阳性的概率为 1%（假阳性率）。现在某人检测结果为阳性, 请问他真正患病的概率约为多少？（请填写百分数, 四舍五入到整数, 如 1%)",
        "9%",
    ),
    (
        "定义函数 f: f(0)=0, f(1)=1, 当 n>=2 时 f(n)=f(n-1)+f(n-2)。请问 f(10) 的值是多少？",
        "55",
    ),
    (
        """
请问以下 Python 代码最终打印出的数字是多少？
gen = (x * x for x in range(5))
first = list(gen)
second = list(gen)
print(len(second))
""",
        "0",
    ),
    (
        "三扇门后有一辆车和两只羊。你选了一扇门（未打开）。主持人知道车在哪扇门后, 并且无论你选了哪扇门, 他都一定会从你没选的两扇门中打开一扇有羊的门(如果两扇都是羊, 就随机选一扇), 然后一定会给你换门的机会。现在他打开了一扇门, 露出一只羊, 问你要不要换到剩下那扇没开的门。如果你选择换门, 赢得汽车的概率是多少？（请填写最简分数, 如 a/b)",
        "2/3",
    ),
    (
        """
甲、乙、丙三人, 职业分别是医生、老师、律师中的一种（互不相同）。已知:
1) 甲不是医生;
2) 乙既不是老师也不是律师;
3) 丙不是律师。
请问医生是谁？（填“甲”“乙”或“丙”）
""",
        "乙",
    ),
]

SYSTEM_PROMPT = "你是答题助手。请在最终答案中只给出结果本身(如数字、单个字母、单个词或题目指定的格式), 不要在最终答案里包含解释、单位或多余标点。"


def build_direct_prompt(text):
    return text


def build_verify_prompt(text):
    return f"""{text}

  请在思考过程中先验证你的计算或推理是否满足题目所有条件, 但最终答案只输出结果本身, 不要包含验证过程。"""


def build_cot_prompt(text):
    return f"""{text}

  请在思考过程中一步步推理, 但最终答案只输出结果本身, 不要包含推理步骤。"""


def resolve_model():
    """Pick the first free text model that really thinks when asked to.

    Resolved once per run so every mode is measured on the same model.
    """
    probe = [{"role": "user", "content": "17*23 等于多少? 只回答数字"}]
    for candidate in free_models("text"):
        try:
            _, usage, _ = stream_chat(
                probe, model=candidate, enable_thinking=True, print_content=False
            )
        except RuntimeError as e:
            print(f"[resolve_model] skip {candidate}: {str(e)[:60]}")
            continue
        if _reasoning_tokens(usage):
            return candidate
        print(f"[resolve_model] skip {candidate}: no reasoning_tokens with thinking on")
    raise RuntimeError("no free text model supports enable_thinking")


def _reasoning_tokens(usage):
    details = (usage or {}).get("completion_tokens_details") or {}
    return details.get("reasoning_tokens")


def ask(text, build_fn, enable_thinking, model, extra_body=None):
    """One question -> one structured record. API errors are recorded, not raised."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_fn(text)},
    ]
    record = {
        "model": model,
        "pred": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "finish_reason": None,
        "error": None,
    }
    start = time.time()
    try:
        content, usage, finish_reason = stream_chat(
            messages=messages,
            model=model,
            enable_thinking=enable_thinking,
            print_content=False,
            extra_body=extra_body,
        )
        record["pred"] = content
        record["finish_reason"] = finish_reason
        if usage:
            record["prompt_tokens"] = usage.get("prompt_tokens")
            record["completion_tokens"] = usage.get("completion_tokens")
            record["reasoning_tokens"] = _reasoning_tokens(usage)
    except (RuntimeError, httpx.HTTPError) as e:
        record["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    record["latency"] = time.time() - start
    return record


def run_config(build_fn, enable_thinking, model, dataset=DATASET, extra_body=None):
    """Run one mode over a dataset; each record also carries gt and the judge verdict."""
    records = []
    for text, gt in dataset:
        record = ask(text, build_fn, enable_thinking, model, extra_body)
        record["gt"] = gt
        record["correct"] = None if record["error"] else judge(record["pred"], gt)
        records.append(record)
    return records


def summarize(records):
    """Accuracy split into correct / wrong / invalid / error, plus cost over records that report usage."""
    with_usage = [r for r in records if r["completion_tokens"] is not None]

    def total(field):
        values = [r[field] for r in with_usage if r[field] is not None]
        return sum(values) if values else None

    return {
        "n": len(records),
        "correct": sum(r["correct"] is True for r in records),
        "wrong": sum(r["correct"] is False for r in records),
        "invalid": sum(r["correct"] is None and not r["error"] for r in records),
        "error": sum(bool(r["error"]) for r in records),
        "usage_coverage": len(with_usage),
        "avg_latency": sum(r["latency"] for r in records) / len(records),
        "total_prompt_tokens": total("prompt_tokens"),
        "total_completion_tokens": total("completion_tokens"),
        "total_reasoning_tokens": total("reasoning_tokens"),
    }


NO_THINK, THINK, UNRESOLVED, INVALID = "NO_THINK", "THINK", "UNRESOLVED", "INVALID"


def oracle_label(m1, m2):
    """Empirical oracle from one M1 record and one M2 record of the same question.

    INVALID: a verdict we need is missing (judge None or API error), so no label can be derived.
    """
    if m1["correct"] is True:
        return NO_THINK
    if m1["correct"] is None or m2["correct"] is None:
        return INVALID
    return THINK if m2["correct"] else UNRESOLVED


def _fmt(value):
    return "-" if value is None else value


def print_summary_table(all_records):
    print(
        "| Mode | correct | wrong | invalid | error | usage | avg_latency(s) | completion_tokens | reasoning_tokens |"
    )
    print(
        "|------|---------|-------|---------|-------|-------|----------------|-------------------|------------------|"
    )
    for name, records in all_records.items():
        s = summarize(records)
        print(
            f"| {name} | {s['correct']}/{s['n']} | {s['wrong']} | {s['invalid']} | {s['error']} | "
            f"{s['usage_coverage']}/{s['n']} | {s['avg_latency']:.2f} | "
            f"{_fmt(s['total_completion_tokens'])} | {_fmt(s['total_reasoning_tokens'])} |"
        )


def print_details(all_records):
    for name, records in all_records.items():
        print(f"\n### {name} details")
        for i, r in enumerate(records, 1):
            verdict = {
                True: "OK",
                False: "WRONG",
                None: "ERROR" if r["error"] else "INVALID",
            }[r["correct"]]
            shown = r["error"] or r["pred"]
            print(
                f"- Q{i} {verdict} | gt={r['gt']!r} | pred={shown!r} | lat={r['latency']:.2f}s | "
                f"out={_fmt(r['completion_tokens'])} | reason={_fmt(r['reasoning_tokens'])} | fr={r['finish_reason']}"
            )


def print_oracle(m1_records, m2_records):
    labels = [oracle_label(m1, m2) for m1, m2 in zip(m1_records, m2_records)]
    counts = {
        label: labels.count(label) for label in (NO_THINK, THINK, UNRESOLVED, INVALID)
    }
    print(" | ".join(f"{k}={v}" for k, v in counts.items()))
    for i, label in enumerate(labels, 1):
        if label != NO_THINK:
            print(
                f"- Q{i}: {label} (M1={m1_records[i - 1]['correct']}, M2={m2_records[i - 1]['correct']})"
            )
    return labels


RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week02"
)
CONFIGS = {
    "M1": (build_direct_prompt, False),
    "M2": (build_direct_prompt, True),
    "M3": (build_verify_prompt, True),
    "M4": (build_cot_prompt, False),
}


def run_part1(model=None):
    """Four modes on DATASET with one model; saves raw records as JSON for Part 2."""
    model = model or resolve_model()
    print(f"\n## Part 1 (model={model})\n")
    all_records = {
        name: run_config(*config, model=model) for name, config in CONFIGS.items()
    }
    print_summary_table(all_records)
    print("\n### Empirical oracle on DATASET (M1 vs M2)")
    print_oracle(all_records["M1"], all_records["M2"])
    print_details(all_records)
    (RESULTS_DIR / f"04b_part1_records_{model}.json").write_text(
        json.dumps(
            {"model": model, "records": all_records}, ensure_ascii=False, indent=1
        ),
        encoding="utf-8",
    )


# ---------------- Part 2: quality-cost routing ----------------

# New questions never seen while designing the rule router (avoids evaluation leakage).
# Mix of "looks easy, is a trap" and "looks complex, is trivial".
HOLDOUT = [
    ("一根绳子对折 3 次后, 从正中间剪一刀, 绳子变成几段?", "9"),
    ("9.11 和 9.9 哪个大? (填写较大的那个数)", "9.9"),
    ("英文单词 strawberry 中有几个字母 r?", "3"),
    ("一个球拍和一个球共 1.10 元, 球拍比球贵 1 元, 球多少元?", "0.05"),
    ("5 台机器 5 分钟生产 5 个零件, 100 台机器生产 100 个零件需要几分钟?", "5"),
    (
        "池塘里的睡莲面积每天翻一倍, 第 48 天正好覆盖整个池塘, 覆盖一半池塘是第几天?",
        "47",
    ),
    ("在 Python 中, print(0.1 + 0.2 == 0.3) 输出 True 还是 False?", "False"),
    (
        """
请问以下 Python 代码打印出的数字是多少?
a = [[0] * 2] * 2
a[0][0] = 1
print(a[1][0])
""",
        "1",
    ),
    ("今天是星期三, 再过 100 天是星期几? (填写如: 星期一)", "星期五"),
    ("1 到 100 中, 既不是 3 的倍数也不是 5 的倍数的整数有多少个?", "53"),
    (
        (
            "某科技公司 2025 年第三季度财报显示, 公司在华东、华南、西南三个大区分别召开了一场新品发布会, "
            "发布了基于大语言模型、多模态感知和边缘计算的新一代智能终端。每场发布会都邀请了 40 位嘉宾, "
            "包括行业分析师、投资人和媒体记者。请问三场发布会一共邀请了多少位嘉宾?"
        ),
        "120",
    ),
    ("1000000 乘以 1000 等于多少? (用阿拉伯数字作答, 不用科学计数法)", "1000000000"),
    (
        """
请问以下 Python 代码打印出的数字是多少?
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

def memo_fib(n, cache={}):
    if n in cache:
        return cache[n]
    cache[n] = n if n <= 1 else memo_fib(n - 1) + memo_fib(n - 2)
    return cache[n]

result = sum([1 for _ in range(10)])
print(result)
""",
        "10",
    ),
    (
        (
            "区块链常见的共识算法有工作量证明(PoW)、权益证明(PoS)和实用拜占庭容错(PBFT)。PoW 依靠算力竞争出块, "
            "PoS 按持币权益选出记账者, PBFT 通过多轮投票在已知节点间达成一致。请问这段话一共介绍了几种共识算法?"
        ),
        "3",
    ),
]

_RULE_SIGNALS = (
    "print(",
    "def ",
    "for ",
    "概率",
    "最优",
    "推断",
    "多少种",
    "依次",
    "最简分数",
    "倍数",
)
_RULE_MAX_PLAIN_CHARS = 120


def route_by_rule(text):
    """Cheap keyword/length heuristic; signals were picked by looking at Part 1 failures."""
    if (
        any(signal in text for signal in _RULE_SIGNALS)
        or len(text) > _RULE_MAX_PLAIN_CHARS
    ):
        return THINK
    return NO_THINK


SLM_ROUTER_PROMPT = """你是请求路由器, 不要回答题目本身。
判断: 如果让一个大模型不经思考、直接一步给出最终答案, 它答错的风险高吗?
注意: 看起来难不等于需要思考(长背景、大数字可能很简单); 看起来简单也可能有陷阱(反直觉、细节、多步推导)。
只输出一个词: HIGH 或 LOW

题目:
{question}"""


def route_by_model(text):
    """Ask a small local model for the failure risk of answering without thinking.

    Returns (decision, latency, raw_reply). Unparseable replies fall back to THINK (quality first).
    """
    messages = [
        {"role": "user", "content": SLM_ROUTER_PROMPT.format(question=text.strip())}
    ]
    start = time.time()
    reply, _, _ = stream_chat(
        messages, model=LOCAL_WEAK_MODEL, url=ollama_base_url, print_content=False
    )
    latency = time.time() - start
    upper = reply.upper()
    if ("HIGH" in upper) == ("LOW" in upper):
        return THINK, latency, reply
    return (THINK if "HIGH" in upper else NO_THINK), latency, reply


def router_diagnostics(decisions, labels):
    """Table A row. UNRESOLVED / INVALID questions are excluded from agreement / FN / FP."""
    judged = [
        (d, label) for d, label in zip(decisions, labels) if label in (THINK, NO_THINK)
    ]
    return {
        "think_rate": sum(d == THINK for d in decisions) / len(decisions),
        "agreement": sum(d == label for d, label in judged),
        "judged": len(judged),
        "fn": sum(label == THINK and d == NO_THINK for d, label in judged),
        "fp": sum(label == NO_THINK and d == THINK for d, label in judged),
    }


def end_to_end(decisions, m1_records, m2_records, router_latencies):
    """Table B row: replay the recorded M1/M2 run the router picked for each question (all questions count)."""
    chosen = [
        m2 if d == THINK else m1 for d, m1, m2 in zip(decisions, m1_records, m2_records)
    ]
    tokens = [r["completion_tokens"] for r in chosen]
    return {
        "accuracy": sum(r["correct"] is True for r in chosen),
        "n": len(chosen),
        "latency": sum(r["latency"] for r in chosen) + sum(router_latencies),
        "tokens": None if None in tokens else sum(tokens),
    }


def run_part2(model):
    """Run M1/M2 on HOLDOUT, derive the oracle, then compare all-off / all-on / rule / SLM routing."""
    print(f"\n## Part 2 (model={model}, slm_router={LOCAL_WEAK_MODEL})\n")
    m1 = run_config(build_direct_prompt, False, model=model, dataset=HOLDOUT)
    m2 = run_config(build_direct_prompt, True, model=model, dataset=HOLDOUT)
    print_summary_table({"M1": m1, "M2": m2})
    print("\n### Empirical oracle on HOLDOUT")
    labels = print_oracle(m1, m2)

    n = len(HOLDOUT)
    rule = [route_by_rule(text) for text, _ in HOLDOUT]
    slm_runs = [route_by_model(text) for text, _ in HOLDOUT]
    slm = [decision for decision, _, _ in slm_runs]
    slm_latencies = [latency for _, latency, _ in slm_runs]
    strategies = {
        "All M1": ([NO_THINK] * n, [0.0] * n),
        "All M2": ([THINK] * n, [0.0] * n),
        "Rule Router": (rule, [0.0] * n),
        "SLM Router": (slm, slm_latencies),
        "Oracle (upper bound)": (
            [THINK if label == THINK else NO_THINK for label in labels],
            [0.0] * n,
        ),
    }

    print("\n### Table A: router diagnostics")
    print(
        "| Router | Think Rate | Oracle Agreement | FN | FP | Router Latency(s, total) |"
    )
    print(
        "|--------|-----------|------------------|----|----|--------------------------|"
    )
    for name in ("Rule Router", "SLM Router"):
        decisions, latencies = strategies[name]
        d = router_diagnostics(decisions, labels)
        print(
            f"| {name} | {d['think_rate']:.0%} | {d['agreement']}/{d['judged']} | {d['fn']} | {d['fp']} | "
            f"{sum(latencies):.2f} |"
        )

    print("\n### Table B: end-to-end quality vs cost")
    print("| Strategy | Accuracy | E2E Latency(s, total) | Total Completion Tokens |")
    print("|----------|----------|-----------------------|-------------------------|")
    for name, (decisions, latencies) in strategies.items():
        e = end_to_end(decisions, m1, m2, latencies)
        print(
            f"| {name} | {e['accuracy']}/{e['n']} | {e['latency']:.2f} | {_fmt(e['tokens'])} |"
        )

    print("\n### Per-question routing")
    print("| Q | oracle | rule | slm | slm reply |")
    print("|---|--------|------|-----|-----------|")
    for i, (label, r, (s, _, reply)) in enumerate(zip(labels, rule, slm_runs), 1):
        print(f"| H{i} | {label} | {r} | {s} | {reply.strip()[:20]!r} |")
    print_details({"M1": m1, "M2": m2})

    (RESULTS_DIR / f"04b_part2_records_{model}.json").write_text(
        json.dumps(
            {
                "model": model,
                "m1": m1,
                "m2": m2,
                "labels": labels,
                "rule": rule,
                "slm": [list(run) for run in slm_runs],
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


# ---------------- Part 3: reasoning effort / thinking budget (added after reading the Bailian docs) ----------------

# qwen4-max / qwen4-35b-a3b: reasoning_effort none | low (minimal) | high (medium, default) | xhigh (max);
# thinking_budget 1-4096 maps to "low" but keeps the budget; the two cannot be set in the same request.
EFFORT_CONFIGS = {
    "E0 none": {"reasoning_effort": "none"},
    "E1 low": {"reasoning_effort": "low"},
    "E2 high (default)": {"reasoning_effort": "high"},
    "E3 xhigh": {"reasoning_effort": "xhigh"},
    "B64 budget=64": {"thinking_budget": 64},
}


def run_part3(model):
    """Same questions (DATASET + HOLDOUT) under each effort / budget setting."""
    from framework.free_models import ensure_quota

    questions = DATASET + HOLDOUT
    ensure_quota({model: 1500 * len(questions) * len(EFFORT_CONFIGS)})
    print(
        f"\n## Part 3 (model={model}, {len(questions)} questions = DATASET + HOLDOUT)\n"
    )
    all_records = {
        name: run_config(
            build_direct_prompt,
            extra.get("reasoning_effort") != "none",
            model=model,
            dataset=questions,
            extra_body=extra,
        )
        for name, extra in EFFORT_CONFIGS.items()
    }
    print_summary_table(all_records)
    print_details(all_records)
    (RESULTS_DIR / f"04b_part3_records_{model}.json").write_text(
        json.dumps(
            {"model": model, "configs": EFFORT_CONFIGS, "records": all_records},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    import argparse
    import contextlib
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["part1", "part2", "part3"])
    parser.add_argument(
        "--model",
        help="free text model to use (default: first free model that supports thinking)",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "04b_reasoning_control.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        if args.part == "part1":
            run_part1(args.model)
        elif args.part == "part2":
            run_part2(args.model or resolve_model())
        else:
            run_part3(args.model or "qwen4-max")

    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §12.10) ===

1. judge() 为什么返回三态而不是 True/False? 如果把"无效"当成"答错", qwen4-35b-a3b 的 M1 会得出什么错误结论?
2. INVALID 和 UNRESOLVED 都不计入 router 诊断, 那为什么还要分成两个标签?
3. 在 qwen4-max 上, M1(thinking 关)比 M2(thinking 开)还多花 token。这对"要不要做 router"意味着什么?
4. SLM router 的 FN=0, 为什么它在表 B 里反而是最差的策略之一?
5. holdout 里只有 1 道 THINK 题。这让表 A 的 FN / FP 数字有多大的可信度? 想让结论更可靠, 你会改什么?
"""
