"""
framework/lc.py - LangChain model factories (week 9 on).

chat_model("qwen4-35b-a3b")       -> ChatOpenAI on the Bailian OpenAI-compatible endpoint
chat_model("ark/kimi-k3.1-pro")   -> ChatOpenAI on Volcengine Ark (versioned model id filled in by framework.providers)
chat_model("scnet/SCNet-Max")     -> ChatOpenAI on SCNet (only SCNet-Max is allowed, see framework.providers)
chat_model("qwen2.5:1.5b")        -> ChatOllama (any name containing ":" is treated as a local Ollama model)
chat_model("auto")                -> the free-quota text models chained with .with_fallbacks(),
                                     the LangChain counterpart of stream_chat(model="auto")
"""

from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from framework.providers import split, thinking_body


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
    provider, model_id = split(model)
    return ChatOpenAI(
        model=model_id,
        base_url=provider.base_url,
        api_key=provider.api_key,
        temperature=temperature,
        stream_usage=True,
        extra_body=thinking_body(provider, thinking),
        **kwargs,
    )


QUOTA_EXHAUSTED = ("usage limit", "paused", "SetLimitExceeded", "quota")


def is_transient_model_error(exc: Exception) -> bool:
    """Worth retrying: connection errors and request-rate limits (week 13: SCNet 429 "Request Rate Reaches Maximum Limit").
    Not worth retrying: Ark's 429 when the free quota is used up (safe mode pauses the model; the message says
    "usage limit ... paused"), or any other 4xx. What SCNet returns once its free quota is gone has not been seen."""
    if isinstance(exc, ModelConnectionError):
        return True
    if isinstance(exc, ModelRateLimitError):
        return not any(s.lower() in str(exc).lower() for s in QUOTA_EXHAUSTED)
    return False
