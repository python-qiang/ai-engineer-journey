"""
framework/judging.py - Rule-based judging for questions with one normalizable answer.

judge(pred, gt) returns:
    True   pred is the expected answer
    False  pred is a clear, different answer
    None   invalid: no unique answer can be extracted, so we refuse to guess

None is deliberately separate from False: a verbose or ambiguous reply is not
"wrong", it is unjudgeable, and counting it either way would distort accuracy.
"""

import re
import unicodedata
from fractions import Fraction
from math import gcd

_NUMBER = re.compile(r"-?\d+\s*/\s*\d+|-?\d+(?:\.\d+)?")
_INT_LIST = re.compile(r"\d+(?:,\d+)*")
_ASCII_WORD = re.compile(r"[A-Za-z]+")
_LIST_SEPARATORS = re.compile(r"[,，、;；\s]+")
_EDGE_CHARS = " \t\r\n。.!！?？\"'“”‘’,，;；:：、()（）[]【】"
_MAX_SHORT_ANSWER_CHARS = 8
_BOOL_WORDS = {
    "true": True,
    "false": False,
    "真": True,
    "假": False,
    "正确": True,
    "错误": False,
}


def judge(pred, gt):
    """Judge one model reply against the standard answer."""
    if not isinstance(pred, str):
        return None
    pred = _normalize(pred)
    gt = _normalize(gt)
    if not pred:
        return None
    return _JUDGES[_kind(gt)](pred, gt)


def _normalize(text):
    return unicodedata.normalize("NFKC", text).strip()


def _strip_edges(text):
    return text.strip(_EDGE_CHARS)


def _as_int_list(text):
    cleaned = _LIST_SEPARATORS.sub(",", text).strip(",")
    if not _INT_LIST.fullmatch(cleaned):
        return None
    return [int(item) for item in cleaned.split(",")]


def _to_number(token):
    try:
        return Fraction(token.replace(" ", ""))
    except (ValueError, ZeroDivisionError):
        return None


def _kind(gt):
    if gt.lower() in ("true", "false"):
        return "bool"
    items = _as_int_list(gt)
    if items is not None and len(items) > 1:
        return "list"
    if _NUMBER.fullmatch(gt.rstrip("%").strip()):
        return "number"
    if len(gt) == 1 and gt.isascii() and gt.isalpha():
        return "letter"
    return "text"


def _judge_number(pred, gt):
    gt_token = _NUMBER.search(gt).group()
    expected = _to_number(gt_token)
    tokens = _NUMBER.findall(pred)
    found = {_to_number(token) for token in tokens}
    if len(found) != 1 or None in found:
        return None
    if found != {expected}:
        return False
    # A fraction answer (questions ask for "最简分数") must include the fraction in lowest terms:
    # "6/15" or "0.4" alone for "2/5" has the right value but not the required form.
    if "/" in gt_token:
        return any(_is_lowest_fraction(token) for token in tokens)
    return True


def _is_lowest_fraction(token):
    if "/" not in token:
        return False
    numerator, denominator = (int(part) for part in token.replace(" ", "").split("/"))
    return gcd(numerator, denominator) == 1


def _judge_list(pred, gt):
    items = _as_int_list(pred)
    if items is None:
        # A short reply with no number at all (e.g. "无" for "all off") is a clear different answer.
        stripped = _strip_edges(pred)
        if (
            not any(ch.isdigit() for ch in stripped)
            and len(stripped) <= _MAX_SHORT_ANSWER_CHARS
        ):
            return False
        return None
    return items == _as_int_list(gt)


def _judge_letter(pred, gt):
    found = {word.upper() for word in _ASCII_WORD.findall(pred)}
    if len(found) != 1:
        return None
    return found == {gt.upper()}


def _judge_bool(pred, gt):
    stripped = _strip_edges(pred).lower()
    if stripped in _BOOL_WORDS:
        found = {_BOOL_WORDS[stripped]}
    else:
        found = {
            word == "true"
            for word in _ASCII_WORD.findall(stripped)
            if word in ("true", "false")
        }
    if len(found) != 1:
        return None
    return found == {gt.lower() == "true"}


def _judge_text(pred, gt):
    pred = _strip_edges(pred).lower()
    gt = _strip_edges(gt).lower()
    if not pred:
        return None
    if pred == gt:
        return True
    if gt in pred:
        return None
    if len(pred) > _MAX_SHORT_ANSWER_CHARS:
        return None
    return False


_JUDGES = {
    "number": _judge_number,
    "list": _judge_list,
    "letter": _judge_letter,
    "bool": _judge_bool,
    "text": _judge_text,
}
