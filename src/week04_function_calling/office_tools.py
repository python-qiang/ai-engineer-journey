"""
office_tools.py - 第 4 周共用的"办公助手"工具: 参数模型、假数据实现、两版工具描述

参数模型(Pydantic)是函数的真实契约: 不管给模型看的是哪一版描述, 判分和执行时都用它校验参数。
GOOD_TOOLS: 写清楚做什么、什么时候用 / 不用、参数格式和取值范围
BARE_TOOLS: 只有一个词的描述, 参数没有说明、没有枚举和范围(对照组)
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from framework.tools import tool_schema

ORDER_ID = r"^ORD-\d{6}$"
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
OrderStatus = Literal["pending", "shipped", "delivered", "refunded", "all"]


class SearchOrdersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    keyword: str = Field("", description="商品名、买家名等关键词, 如 蓝牙耳机; 不限时留空")
    status: OrderStatus = Field("all", description="订单状态: pending=待发货, shipped=已发货, "
                                                   "delivered=已签收, refunded=已退款, all=不限")
    limit: int = Field(10, ge=1, le=50, description="最多返回几条, 1-50")


class OrderDetailArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=ORDER_ID, description="订单号, 格式 ORD- 加 6 位数字, 如 ORD-482913")


class SearchKbArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, description="要查的政策或流程, 如 退货政策")


class SendEmailArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    to: list[str] = Field(min_length=1, description="收件人邮箱地址列表, 必须是用户明确给出的完整地址")
    subject: str = Field(min_length=1, description="邮件主题")
    body: str = Field(min_length=1, description="邮件正文")
    cc: list[str] = Field(default_factory=list, description="抄送邮箱地址列表, 没有就留空")

    @field_validator("to", "cc")
    @classmethod
    def check_addresses(cls, addresses):
        bad = [a for a in addresses if not EMAIL.match(a)]
        if bad:
            raise ValueError(f"not an email address: {bad}")
        return addresses


ARG_MODELS = {
    "search_orders": SearchOrdersArgs,
    "get_order_detail": OrderDetailArgs,
    "search_kb": SearchKbArgs,
    "send_email": SendEmailArgs,
}

GOOD_DESCRIPTIONS = {
    "search_orders": "按关键词和状态搜索订单, 返回订单列表。用于'找出/列出一批订单'; "
                     "已经知道具体订单号时不要用它, 改用 get_order_detail。",
    "get_order_detail": "按订单号查询单个订单的详情(状态、物流、金额)。只在用户给出了 ORD- 开头的订单号时使用。",
    "search_kb": "查询公司知识库里的政策、流程和规则(退货、退款时效、发票、报销、考勤等)。"
                 "回答'一般怎么规定'的问题时用; 不查具体订单。",
    "send_email": "发送邮件(有副作用, 发出后无法撤回)。只在用户给出了收件人的完整邮箱地址、并明确要求发送时使用; "
                  "缺少邮箱地址时先问用户, 不要猜测或编造地址。",
}

GOOD_TOOLS = [tool_schema(name, GOOD_DESCRIPTIONS[name], model) for name, model in ARG_MODELS.items()]


def _bare(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {p: {"type": t} if t != "array" else {"type": "array", "items": {"type": "string"}}
                                         for p, t in properties.items()},
        "required": required}}}


BARE_TOOLS = [
    _bare("search_orders", "搜索", {"keyword": "string", "status": "string", "limit": "integer"}, []),
    _bare("get_order_detail", "查询", {"order_id": "string"}, ["order_id"]),
    _bare("search_kb", "搜索", {"query": "string"}, ["query"]),
    _bare("send_email", "发邮件", {"to": "array", "subject": "string", "body": "string", "cc": "array"},
          ["to", "subject", "body"]),
]


def without_boundaries(tools):
    """GOOD_TOOLS with the 'when (not) to use' sentences removed: keeps only the first sentence of each description."""
    stripped = []
    for tool in tools:
        function = dict(tool["function"])
        function["description"] = re.split(r"[。;；]", function["description"])[0] + "。"
        stripped.append({"type": "function", "function": function})
    return stripped
