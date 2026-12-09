"""Intent-classification data shared by Section 5 (05a/05b): 04a's dataset plus label definitions."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "task04a", Path(__file__).resolve().parents[1] / "04a_zero_few_shot.py"
)
_task04a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_task04a)

LABELS = ["退换货", "物流查询", "商品咨询", "投诉", "催单", "其他"]
assert set(LABELS) == _task04a.LABELS

LABEL_DEFINITIONS = {
    "退换货": "客户要求退货、换货或退款, 不论原因是什么",
    "物流查询": "已发货的包裹在哪、何时到、签收异常",
    "商品咨询": "下单前询问商品本身: 价格、库存、规格、是否包邮、售后政策",
    "投诉": "表达不满或要求追责, 但没有提出退换货诉求",
    "催单": "已付款但还没发货, 要求尽快发货",
    "其他": "促销活动、发票、店铺信息等不属于以上类别的问题",
}

DATASET = [{"text": text, "gt": gt} for text, gt in _task04a.DATASET]
EXAMPLES = [{"text": text, "label": label} for text, label in _task04a.EXAMPLES_GOOD]
parse_label = _task04a.parse_label
