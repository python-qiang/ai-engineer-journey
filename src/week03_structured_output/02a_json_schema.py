"""
第3周 - 第2节 - 任务1: JSON Schema 规范

基于 01a 扩展: 01a 用 model_json_schema() 生成了 ReviewAnalysis 的 schema, 这里反过来先手写 schema,
再和 Pydantic 生成的版本对比, 最后把它整理成 strict 模式(04a 发给 API 用)要求的形状。

=== 本任务完成后你需要掌握的 ===

1. JSON Schema 是什么: 用一段 JSON 描述"另一段 JSON 应该长什么样"的标准语言
   - Function Calling 的工具参数(第 4 周)、Structured Outputs 的 response_format(04a)、MCP 的工具定义(第 12 周)
     用的都是它。Pydantic 是 Python 里写 schema 的方便方式, 发给 API 的始终是 JSON Schema
   - 基本关键字: type、properties、required、enum、items(数组元素)、description
   - 约束关键字: minimum / maximum、minLength / maxLength、minItems / maxItems

2. description 是写给模型看的"说明书":
   - 字段名 score 不说明含义; "1-5 的整数, 5 表示最满意"才说明(开课探测里四个模型对 score 给了 5、1、0、95)
   - 第 4 周工具描述的质量直接决定调用准确率, 道理一样

3. 手写 schema vs Pydantic 生成的差别:
   - Pydantic 会加 title、把枚举放进 $defs 再用 $ref 引用、可选字段写成 anyOf [类型, null]
   - 两者描述的约束相同时, 校验结果相同; 区别只是写法

4. strict 模式对 schema 的要求(OpenAI 风格的 Structured Outputs, 百炼兼容接口沿用这个格式):
   - 每个 object 的所有字段都必须列进 required, 并且 additionalProperties: false
   - 可选字段不能"省略", 要写成可为 null(["string", "null"] 或 anyOf), 让模型显式输出 null
   - framework/structured.py 的 to_strict_json_schema() 做这个转换

5. JSON Schema 能表达什么、不能表达什么:
   - 能: 类型、必填、枚举、范围、长度、数组元素结构
   - 不能(或很别扭): 跨字段规则, 如"订单总价 = 各商品单价 × 数量之和" -> 交给 Pydantic 的 model_validator

=== 本任务不需要关心的 ===

- JSON Schema 的高级关键字(oneOf / if-then-else / patternProperties) -> 各家 strict 模式大多不支持
- schema 的版本号($schema: draft 2020-12 等) -> 了解有版本即可
- 各厂商 strict 模式支持哪些关键字 -> 04a 用实验测, 不凭记忆

=== 练习 ===

1. 手写 WEATHER_SCHEMA(city、temperature、condition 枚举、humidity 0-100), 写 WeatherReport 模型, 对比两份 schema
2. 手写一个含数组的 ORDER_SCHEMA(一个订单多个商品), 写 Order / OrderItem 模型
3. 用 jsonschema 库校验几条数据, 和 Pydantic 的结论对比; 找一条"schema 通过、Pydantic 不通过"的数据
4. 打印 Order 的 to_strict_json_schema(), 看 coupon(可选字段)被转成了什么样

   运行: python 02a_json_schema.py

=== 提示 ===

- jsonschema.Draft202012Validator(schema).iter_errors(data) 列出全部错误, 不是遇到第一个就停
- Pydantic 生成的 schema 里有 $ref, jsonschema 能直接解析同一份文档里的 $defs
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
from enum import Enum

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from framework.structured import to_strict_json_schema

WEATHER_SCHEMA = {
    "type": "object",
    "description": "某个城市当前的天气",
    "properties": {
        "city": {"type": "string", "description": "城市名, 如 北京"},
        "temperature": {"type": "number", "description": "摄氏度, 可以是小数"},
        "condition": {
            "type": "string",
            "enum": ["晴", "多云", "阴", "雨", "雪"],
            "description": "天气状况",
        },
        "humidity": {
            "type": "integer",
            "minimum": 0,
            "maximum": 100,
            "description": "相对湿度百分比, 0-100",
        },
    },
    "required": ["city", "temperature", "condition", "humidity"],
    "additionalProperties": False,
}

ORDER_SCHEMA = {
    "type": "object",
    "properties": {
        "order_id": {"type": "string", "description": "订单号"},
        "items": {
            "type": "array",
            "minItems": 1,
            "description": "订单里的商品, 至少一件",
            "items": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "商品编号, 如 SKU-017"},
                    "quantity": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "购买数量",
                    },
                    "unit_price": {
                        "type": "number",
                        "minimum": 0,
                        "description": "单价(元)",
                    },
                },
                "required": ["sku", "quantity", "unit_price"],
                "additionalProperties": False,
            },
        },
        "total": {"type": "number", "minimum": 0, "description": "订单总价(元)"},
        "coupon": {
            "type": ["string", "null"],
            "description": "优惠券码, 没有则为 null",
        },
    },
    "required": ["order_id", "items", "total"],
    "additionalProperties": False,
}


class Condition(str, Enum):
    SUNNY = "晴"
    CLOUDY = "多云"
    OVERCAST = "阴"
    RAIN = "雨"
    SNOW = "雪"


class WeatherReport(BaseModel):
    """某个城市当前的天气"""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(description="城市名, 如 北京")
    temperature: float = Field(description="摄氏度, 可以是小数")
    condition: Condition = Field(description="天气状况")
    humidity: int = Field(ge=0, le=100, description="相对湿度百分比, 0-100")


class OrderItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku: str = Field(description="商品编号, 如 SKU-017")
    quantity: int = Field(ge=1, description="购买数量")
    unit_price: float = Field(ge=0, description="单价(元)")


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(description="订单号")
    items: list[OrderItem] = Field(min_length=1, description="订单里的商品, 至少一件")
    total: float = Field(ge=0, description="订单总价(元)")
    coupon: str | None = Field(default=None, description="优惠券码, 没有则为 null")

    @model_validator(mode="after")
    def total_matches_items(self):
        expected = round(sum(i.quantity * i.unit_price for i in self.items), 2)
        if self.coupon is None and abs(self.total - expected) > 0.01:
            raise ValueError(f"total {self.total} != sum of items {expected}")
        return self


ORDER_SAMPLES = {
    "valid": {
        "order_id": "A1",
        "items": [{"sku": "SKU-017", "quantity": 2, "unit_price": 99.5}],
        "total": 199.0,
    },
    "quantity 0": {
        "order_id": "A2",
        "items": [{"sku": "SKU-017", "quantity": 0, "unit_price": 99.5}],
        "total": 0,
    },
    "no items": {"order_id": "A3", "items": [], "total": 0},
    "extra field in item": {
        "order_id": "A4",
        "items": [{"sku": "SKU-1", "quantity": 1, "unit_price": 5, "color": "红"}],
        "total": 5,
    },
    "wrong total": {
        "order_id": "A5",
        "items": [{"sku": "SKU-1", "quantity": 3, "unit_price": 10}],
        "total": 20,
    },
}


def schema_errors(schema, data):
    return [
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in Draft202012Validator(schema).iter_errors(data)
    ]


def pydantic_errors(model, data):
    try:
        model.model_validate(data)
        return []
    except ValidationError as e:
        return [
            f"{'.'.join(map(str, err['loc'])) or '<root>'}: {err['msg']}"
            for err in e.errors()
        ]


def compare_schemas(title, handwritten, generated):
    print(f"\n--- {title}: handwritten vs Pydantic ---")
    print("handwritten top-level keys:", sorted(handwritten))
    print("generated   top-level keys:", sorted(generated))
    for name, prop in generated["properties"].items():
        print(f"  {name}: hand={handwritten['properties'][name]} | pydantic={prop}")


def main():
    compare_schemas("weather", WEATHER_SCHEMA, WeatherReport.model_json_schema())
    compare_schemas("order", ORDER_SCHEMA, Order.model_json_schema())

    print("\n--- validate order samples: handwritten schema vs Pydantic ---")
    for label, data in ORDER_SAMPLES.items():
        print(
            f"- {label}:\n    schema:   {schema_errors(ORDER_SCHEMA, data) or 'ok'}"
            f"\n    pydantic: {pydantic_errors(Order, data) or 'ok'}"
        )

    print("\n--- Order.model_json_schema() -> to_strict_json_schema(Order) ---")
    print("coupon before:", Order.model_json_schema()["properties"]["coupon"])
    strict = to_strict_json_schema(Order)
    print("coupon after: ", strict["properties"]["coupon"])
    print("required before:", Order.model_json_schema()["required"])
    print("required after: ", strict["required"])
    print(json.dumps(strict, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §2.3) ===

1. 发给 API 的是 JSON Schema 还是 Pydantic 模型? Pydantic 在这个链路里起什么作用?
2. 开课探测里同一个 score 字段, 四个模型给了 5、1、0、95。怎么改 schema 能减少这种分歧? 改了之后还需要校验吗?
3. Pydantic 生成的 schema 和手写的长得不一样($defs、$ref、title、anyOf), 校验结果会不同吗?
4. strict 模式为什么要求所有字段都 required? 可选字段 coupon 被转成了什么样, 模型需要怎么输出?
5. "wrong total" 这条数据 schema 校验通过、Pydantic 不通过。这说明什么? 如果 API 保证了 schema, 你还要不要 Pydantic?
"""
