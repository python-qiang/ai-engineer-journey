"""
main.py - 组装根(composition root): 唯一知道"用哪个模型、哪个产品版本"的地方

启动(在 src 目录): uvicorn week17_backend.service.main:app --host 127.0.0.1 --port 8017
只监听 127.0.0.1: 17a 还没有鉴权(17e 才加), 不能让局域网里的其他机器调用(会花模型额度、能读代码库)。
换模型 / 换产品版本: 环境变量 PRODUCT_MODEL / PRODUCT_VERSION, 不用改其他文件。
"""

import os

from week16_evaluation.product import build_product

from .api import create_app
from .core import ProductService

MODEL = os.environ.get("PRODUCT_MODEL", "scnet/SCNet-Max")
VERSION = os.environ.get("PRODUCT_VERSION", "v2_prompt")


def real_service(model: str = MODEL, version: str = VERSION) -> ProductService:
    return ProductService(
        lambda: build_product(model, version=version), name=f"{version}@{model}"
    )


app = create_app(real_service())
