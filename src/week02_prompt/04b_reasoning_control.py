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
- reasoning budget/effort 的 API 级参数(qwen 目前主要是开关) -> 了解概念即可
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
   - 每条记录至少含: gt / pred / correct / prompt_tokens / completion_tokens /
     latency / finish_reason / error(API 异常时记录)
   - usage 缺失时 token 记 None, 不能记 0; 汇总时报告 usage 覆盖率(如 22/25),
     不能把 22 条的成本当成整体成本
   - 注意: Monty Hall 题措辞已补全规则, Part 1 结果基于旧题, 需重新跑 M1/M2

6. 建立 empirical oracle(经验性理想路由, 由 Part 1 的实际运行结果推导):
   - 判分无效或 API 失败的记录, 不参与 oracle 推导(该题标记为 UNRESOLVED 并注明原因)
   - 注意它不是"上帝视角的真理", 而是**基于 M1/M2 两个策略的实测结果**构造的标签
     (M1 可能只是这次随机答错; 更强策略也可能救回 M1/M2 都错的题)
   - 四种情况都要覆盖:
     | M1 | M2 | oracle |
     | ✅ | ✅ | NO_THINK (M1 够用, 不必付 thinking 成本) |
     | ✅ | ❌ | NO_THINK |
     | ❌ | ✅ | THINK (thinking 确实救回来了) |
     | ❌ | ❌ | UNRESOLVED (thinking 也没解决, 该样本无法证明路由该选什么) |
   - 代码: if m1_ok: NO_THINK; elif m2_ok: THINK; else: UNRESOLVED
   - UNRESOLVED 的样本不计入 router 的 Oracle Agreement / FN / FP 等诊断统计,
     但仍计入端到端 Accuracy

7. 实现两版 router(都只返回决策 THINK / NO_THINK, 不回答问题):
   - 规则版 route_by_rule(q): 关键词/长度等信号(简单、开销≈0、但脆弱)
   - 小模型版 route_by_model(q): 用本地 Ollama 模型(LOCAL_MODEL, thinking=False)
     * 关键: 让它判断的不是"这题难不难", 而是**"不开 thinking 直接答, 失败风险高吗"**
       (difficulty != need for reasoning: 大数乘法看着难其实秒算对;
        "这代码为啥只在生产失败"字少却极难)
     * 复用 stream_chat, url=ollama_base_url, model=LOCAL_MODEL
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

    核心问题(按重要性):
    a) router 能否在 accuracy 接近 All M2 的前提下, 显著低于 All M2 的成本?
    b) **router 自身的判断开销值得吗?** (router latency + 被选模型成本 vs 全开)
       可能出现 router 总成本反而更高的情况, 那 router 就没意义
    c) 注意: 评价以端到端 quality-cost 为主, 不要只看 router 的 oracle agreement
       (agreement 高但业务 accuracy 差是可能的)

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

import time

from framework.chat import stream_chat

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


def run_config(build_fn, enable_thinking):
    """Run one config over the whole dataset.

    Returns list of per-question records:
        {gt, pred, latency, input_tokens, output_tokens}
    """
    records = []
    for text, gt in DATASET:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_fn(text)},
        ]
        start = time.time()
        content, usage, _ = stream_chat(
            messages=messages,
            enable_thinking=enable_thinking,
            print_content=False,
        )
        latency = time.time() - start
        records.append(
            {
                "gt": gt,
                "pred": content,
                "latency": latency,
                "input_tokens": usage["prompt_tokens"] if usage else 0,
                "output_tokens": usage["completion_tokens"] if usage else 0,
            }
        )
    return records


def summarize(records):
    """Aggregate cost/latency stats across a config's records."""
    n = len(records)
    total_out = sum(r["output_tokens"] for r in records)
    total_in = sum(r["input_tokens"] for r in records)
    total_lat = sum(r["latency"] for r in records)
    return {
        "avg_latency": total_lat / n,
        "avg_output_tokens": total_out / n,
        "total_output_tokens": total_out,
        "total_input_tokens": total_in,
    }


if __name__ == "__main__":
    import contextlib
    import os
    from datetime import datetime, timezone

    configs = {
        "M1": (build_direct_prompt, False),
        "M2": (build_direct_prompt, True),
        "M3": (build_verify_prompt, True),
        "M4": (build_cot_prompt, False),
    }

    out_dir = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "devenv_temp",
        "test_results",
        "week02",
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "04b_reasoning_control.md")

    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")

        all_stats = {}
        all_records = {}
        for name, config in configs.items():
            records = run_config(*config)
            all_records[name] = records
            all_stats[name] = summarize(records)

        # Cost/latency comparison table (the core finding of 04b)
        print("\n## 成本对比 (accuracy 之外的代价)")
        print("| Mode | avg_latency(s) | avg_output_tokens | total_output_tokens |")
        print("|------|---------------|-------------------|---------------------|")
        for name, s in all_stats.items():
            print(
                f"| {name} | {s['avg_latency']:.2f} | "
                f"{s['avg_output_tokens']:.0f} | {s['total_output_tokens']} |"
            )

        # Per-question details for manual accuracy check
        for name, records in all_records.items():
            print(f"\n## {name} details")
            for r in records:
                print(
                    f"- gt={r['gt']!r} | pred={r['pred']!r} | "
                    f"lat={r['latency']:.2f}s | out_tok={r['output_tokens']}"
                )

    print(f"Output saved to {os.path.relpath(out_path)}")
