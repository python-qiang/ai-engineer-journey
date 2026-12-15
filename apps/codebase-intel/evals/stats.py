"""Statistics for eval results, no scipy: bootstrap intervals and pass^k."""

import math
import random
from collections.abc import Sequence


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


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that all k runs are right (pass^k, the reliability view)."""
    return math.comb(c, k) / math.comb(n, k) if c >= k else 0.0
