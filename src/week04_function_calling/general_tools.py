"""
general_tools.py - 05a 的 5 个通用工具: 天气、计算器、当前时间、公司术语翻译、搜索(都是假数据, 结果固定)

"现在"固定为 2026-12-09 14:30 Asia/Shanghai, 让涉及日期的题有唯一答案。
make_registry(descriptions) 用传进来的描述注册工具, 05a 用它比较两版描述。
"""

import ast
import operator
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field

from framework.tools import BusinessError, ToolRegistry

NOW = datetime(2026, 12, 9, 14, 30, tzinfo=ZoneInfo("Asia/Shanghai"))
WEATHER = {
    "北京": {"today": ("晴", -2, 6), "tomorrow": ("小雪", -5, 1)},
    "上海": {"today": ("多云", 8, 14), "tomorrow": ("小雨", 7, 12)},
    "广州": {"today": ("晴", 18, 26), "tomorrow": ("晴", 19, 27)},
}
GLOSSARY = {
    "星河计划": "Project Stellar",
    "灯塔客户": "Beacon Account",
    "飞轮周会": "Flywheel Sync",
}
SEARCH = {
    "Acme": "Acme 公司于 2026-12-01 发布 Acme Cloud 5.0, 起价每月 99 美元。",
    "汇率": "2026-12-09 美元兑人民币中间价 7.12。",
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WeatherArgs(Strict):
    city: str = Field(description="城市名, 如 北京")
    day: Literal["today", "tomorrow"] = Field(
        "today", description="today=今天, tomorrow=明天"
    )


class CalculatorArgs(Strict):
    expression: str = Field(
        description="只含数字、+ - * / ** % 和括号的算式, 如 (1+2)*3"
    )


class TimeArgs(Strict):
    timezone: str = Field(
        "Asia/Shanghai",
        description="IANA 时区名, 如 Asia/Shanghai、Europe/London、America/New_York",
    )


class TermsArgs(Strict):
    text: str = Field(description="要查术语的中文文本")


class SearchArgs(Strict):
    query: str = Field(description="搜索关键词")


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expression: str) -> float:
    """Arithmetic only: no names, no calls. Never use eval() on model output."""

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(walk(node.right)) > 100:
                raise BusinessError("exponent too large")
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise BusinessError(f"unsupported expression element: {ast.dump(node)[:40]}")

    try:
        return walk(ast.parse(expression, mode="eval"))
    except SyntaxError as e:
        raise BusinessError(f"not a valid arithmetic expression: {e.msg}") from e
    except ZeroDivisionError as e:
        raise BusinessError("division by zero") from e


def make_registry(descriptions: dict[str, str]) -> ToolRegistry:
    registry = ToolRegistry(backoff=0)

    @registry.register("get_weather", descriptions["get_weather"], WeatherArgs)
    def get_weather(city, day):
        if city not in WEATHER:
            raise BusinessError(
                f"no weather data for {city}; available: {list(WEATHER)}"
            )
        condition, low, high = WEATHER[city][day]
        return {
            "city": city,
            "day": day,
            "condition": condition,
            "low_c": low,
            "high_c": high,
        }

    @registry.register("calculator", descriptions["calculator"], CalculatorArgs)
    def calculator(expression):
        return {"expression": expression, "result": safe_eval(expression)}

    @registry.register("get_current_time", descriptions["get_current_time"], TimeArgs)
    def get_current_time(timezone):
        try:
            local = NOW.astimezone(ZoneInfo(timezone))
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise BusinessError(f"unknown timezone {timezone!r}") from e
        return {
            "timezone": timezone,
            "datetime": local.strftime("%Y-%m-%d %H:%M"),
            "weekday": local.strftime("%A"),
        }

    @registry.register("translate_terms", descriptions["translate_terms"], TermsArgs)
    def translate_terms(text):
        return {"terms": {zh: en for zh, en in GLOSSARY.items() if zh in text}}

    @registry.register("web_search", descriptions["web_search"], SearchArgs)
    def web_search(query):
        return {"results": [text for key, text in SEARCH.items() if key in query]}

    return registry
