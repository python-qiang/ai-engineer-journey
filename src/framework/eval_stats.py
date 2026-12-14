"""
framework/eval_stats.py - 评估结果的统计(第 16 周 16b; 16g 的 eval.py 复用)

不依赖 scipy: 都是几行公式, 写出来更容易看懂在算什么。
- wilson: 一个比例(k/n)的 95% 置信区间, 小样本和 0 / n 时比"p ± 1.96·SE"可靠
- bootstrap_mean: 有放回地重抽题目, 看平均分的波动范围(题目层面的不确定性)
- paired_bootstrap: 同一批题上两种配置的差, 按题配对重抽(比两边各自的区间是否重叠灵敏得多)
- pass_at_k / pass_hat_k: n 次里对了 c 次时, "k 次至少对一次" 和 "k 次全对" 的无偏估计
- fisher_two_sided: 两个独立比例的精确检验(只有汇总数字、没有逐题记录时用)
- mde: 配对设计下, 给定题数能可靠分辨的最小差距(minimum detectable effect)
"""

import math
import random
from collections.abc import Sequence

Z95 = 1.959964


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def bootstrap_mean(
    scores: Sequence[float], iters: int = 10_000, seed: int = 16
) -> tuple[float, float]:
    """95% interval of the mean of per-question scores (a score can be 0/1 or a pass rate over repeats)."""
    rng = random.Random(seed)
    n = len(scores)
    means = [sum(rng.choices(scores, k=n)) / n for _ in range(iters)]
    return (_percentile(means, 0.025), _percentile(means, 0.975))


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], iters: int = 10_000, seed: int = 16
) -> tuple[float, float, float]:
    """mean(b - a), its 95% interval, resampling questions (a[i] and b[i] are the same question)."""
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    low, high = bootstrap_mean(diffs, iters, seed)
    return (sum(diffs) / len(diffs), low, high)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k runs (drawn from the n we made) is right."""
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that all k runs are right (pass^k, the reliability view)."""
    return math.comb(c, k) / math.comb(n, k) if c >= k else 0.0


def fisher_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Exact p-value that two independent proportions differ (hypergeometric, two-sided)."""
    total, ones = n1 + n2, k1 + k2

    def prob(x):
        return (
            math.comb(ones, x) * math.comb(total - ones, n1 - x) / math.comb(total, n1)
        )

    observed = prob(k1)
    low, high = max(0, ones - n2), min(ones, n1)
    return min(
        1.0,
        sum(prob(x) for x in range(low, high + 1) if prob(x) <= observed * (1 + 1e-9)),
    )


def mde(sd_diff: float, n: int, z_alpha: float = Z95, z_power: float = 0.8416) -> float:
    """Smallest true mean difference a paired comparison on n questions detects with 80% power at alpha 0.05."""
    return (z_alpha + z_power) * sd_diff / math.sqrt(n)
