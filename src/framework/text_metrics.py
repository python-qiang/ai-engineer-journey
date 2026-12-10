"""
framework/text_metrics.py - 识别类任务的文本指标: CER(字错误率)

OCR(第 11 周 11a)和语音识别(11b)都用: 把识别结果和标准答案逐字比, 编辑距离 / 标准答案长度。
比较前去掉空白和标点, 只比"字"本身(标点和空格不同不算错)。
"""

import re
import unicodedata

_DROP = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize(text: str) -> str:
    """NFKC (full-width -> half-width), lower case, drop whitespace and punctuation."""
    return _DROP.sub("", unicodedata.normalize("NFKC", text).lower())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insertions, deletions, substitutions all cost 1)."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate after normalisation; can exceed 1.0 when the hypothesis adds a lot of text."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    return edit_distance(ref, hyp) / max(len(ref), 1)
