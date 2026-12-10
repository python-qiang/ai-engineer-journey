"""
framework/lc.py - LangChain model factories (week 9 on).

chat_model("qwen4-35b-a3b")       -> ChatOpenAI on the Bailian OpenAI-compatible endpoint
chat_model("qwen2.5:1.5b")        -> ChatOllama (any name containing ":" is treated as a local Ollama model)
chat_model("auto")                -> the free-quota text models chained with .with_fallbacks(),
                                     the LangChain counterpart of stream_chat(model="auto")
"""

import os

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

BAILIAN_BASE_URL = os.environ.get("API_HOST", "") + "/compatible-mode/v1"


def chat_model(
    model: str = "auto",
    *,
    thinking: bool = False,
    temperature: float | None = None,
    **kwargs,
) -> BaseChatModel | Runnable:
    if model == "auto":
        from framework.free_models import free_models

        candidates = [
            chat_model(m, thinking=thinking, temperature=temperature, **kwargs)
            for m in free_models("text")
        ]
        return candidates[0].with_fallbacks(candidates[1:])
    if ":" in model:
        return ChatOllama(
            model=model, temperature=temperature, reasoning=thinking, **kwargs
        )
    return ChatOpenAI(
        model=model,
        base_url=BAILIAN_BASE_URL,
        api_key=os.environ["BEIJING_API_KEY"],
        temperature=temperature,
        stream_usage=True,
        extra_body={"enable_thinking": thinking},
        **kwargs,
    )
