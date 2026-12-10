"""
framework/text_metrics.py - 识别类任务的文本指标: CER(字错误率)

OCR(第 11 周 11a)和语音识别(11b)都用: 把识别结果和标准答案逐字比, 编辑距离 / 标准答案长度。
比较前去掉空白和标点, 只比"字"本身(标点和空格不同不算错)。
"""

import re
import unicodedata

_DROP = re.compile(r"[\s\W_]+", re.UNICODE)
_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CN_NUMBER = re.compile(r"[零〇一二两三四五六七八九十百千万]+")
_EN_NUMBERS = {
    w: str(n)
    for n, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
}


def _cn_to_int(text: str) -> int:
    total, section, digit = 0, 0, 0
    for ch in text:
        if ch in _CN_DIGITS:
            digit = _CN_DIGITS[ch]
        elif ch == "万":
            total += (section + digit) * 10000
            section, digit = 0, 0
        else:
            section += (digit or 1) * _CN_UNITS[ch]
            digit = 0
    return total + section + digit


def numbers_to_digits(text: str) -> str:
    """'二十三' -> '23', '四零四' -> '404', 'five' -> '5'. Applied to both sides, so '每一次' -> '每1次' is harmless.

    ASR systems differ in inverse text normalization (ITN: writing spoken numbers as digits); this keeps that
    formatting choice from counting as a recognition error.
    """

    def convert(match: re.Match) -> str:
        s = match.group(0)
        if any(u in s for u in _CN_UNITS):
            return str(_cn_to_int(s))
        return "".join(str(_CN_DIGITS[c]) for c in s)

    text = _CN_NUMBER.sub(convert, text)
    return re.sub(
        r"[A-Za-z]+", lambda m: _EN_NUMBERS.get(m.group(0).lower(), m.group(0)), text
    )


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


def cer(reference: str, hypothesis: str, numbers: bool = False) -> float:
    """Character Error Rate after normalisation; can exceed 1.0 when the hypothesis adds a lot of text.

    numbers=True first rewrites Chinese / English number words as digits on both sides (see numbers_to_digits).
    """
    if numbers:
        reference, hypothesis = (
            numbers_to_digits(reference),
            numbers_to_digits(hypothesis),
        )
    ref, hyp = normalize(reference), normalize(hypothesis)
    return edit_distance(ref, hyp) / max(len(ref), 1)
