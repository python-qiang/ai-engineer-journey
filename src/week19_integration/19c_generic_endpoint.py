"""
19c 部署: 通用 OpenAI 兼容配置的实测(任务说明见 19c_deploy.md)

    cd src && python week19_integration/19c_generic_endpoint.py

不用百炼 / 方舟 / SCNet 的任何 key, 只靠"base_url + key + 模型名"跑产品: 对话模型、文档检索的 embedding、
LLM 重排全部指向本机 Ollama 的 OpenAI 兼容接口(http://localhost:11434/v1)。证明换一个平台只改配置。
两道题: 一道影响分析(只用调用图工具)、一道文档问答(用到 embedding 和重排)。单独的缓存目录, 向量从零算起。
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "apps" / "codebase-intel"
RESULTS = ROOT / "devenv_temp" / "test_results" / "week19"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
QUESTIONS = {
    "impact": "改了 Client.send 会影响哪些方法? 只算静态分析确认的直接调用者。",
    "docs": "httpx 怎么设置请求超时? 默认超时是多少?",
}
ENV = {
    "PYTHONPATH": str(APP),
    # nothing from the three Chinese platforms: their keys are removed for this run
    "BEIJING_API_KEY": "",
    "ARK_API_KEY": "",
    "SCNET_API_KEY": "",
    "OPENAI_BASE_URL": "http://localhost:11434/v1",
    "OPENAI_API_KEY": "ollama",
    "EMBEDDING_BASE_URL": "http://localhost:11434/v1",
    "EMBEDDING_API_KEY": "ollama",
    "DEFAULT_EMBEDDING_MODEL": "nomic-embed-text-v2-moe",
    "RERANK_MODEL": f"openai/{MODEL}",
    "CODEBASE_INTEL_CACHE_DIR": str(ROOT / "devenv_temp" / "cache-19c"),
}

CHILD = """
import json, sys
from codebase_intel.agent.product import build_product
from codebase_intel.runtime.service import ProductService
answer = ProductService(lambda: build_product(sys.argv[1], version="v2"), "v2").ask(sys.argv[2])
print(json.dumps(answer.model_dump(), ensure_ascii=False))
"""


def main():
    out = {}
    for name, question in QUESTIONS.items():
        start = time.perf_counter()
        r = subprocess.run(
            [sys.executable, "-c", CHILD, f"openai/{MODEL}", question],
            cwd=APP,
            env={**os.environ, **ENV},
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )
        if r.returncode:
            out[name] = {"error": r.stderr[-1500:]}
        else:
            answer = json.loads(r.stdout.strip().splitlines()[-1])
            out[name] = answer | {"wall_seconds": round(time.perf_counter() - start, 1)}
        print(name, json.dumps(out[name], ensure_ascii=False)[:1500], flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "19c_generic.json").write_text(
        json.dumps({"model": f"openai/{MODEL}", **out}, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    main()
