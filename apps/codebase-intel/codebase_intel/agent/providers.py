"""
providers.py - the OpenAI-compatible platforms the product can call, and how they differ

"OpenAI-compatible" only covers the skeleton (/chat/completions, messages, tools, SSE). Thinking switches,
model ids and what happens when a free quota runs out are per platform (measured in the learning repo's
week 12 provider probe).

- bailian: Alibaba Bailian. Free quota per model, the console's "stop when used up" switch is ON.
- ark:     Volcengine Ark. 500K free tokens per model, "safe experience mode" stops at the free quota.
           Model ids must carry a version suffix (kimi-k3-1-pro-261024); the bare name returns 404.
- scnet:   SCNet. Only SCNet-Max has a free quota; there is NO auto-stop, usage beyond the quota is charged
           to the cash balance. MODEL_ALLOWLIST makes every other SCNet model fail before a request is sent.
- openai:  any other OpenAI-compatible endpoint (19c): OPENAI_BASE_URL + OPENAI_API_KEY, model "openai/<name>".
           OpenAI itself, DeepSeek's own API, a local Ollama (http://localhost:11434/v1), vLLM, ... No thinking
           switch is sent (each server spells it differently); OPENAI_EXTRA_BODY (JSON) adds one if needed.
"""

import json
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key_env: str
    auto_stop: (
        bool  # does the platform itself refuse calls once the free quota is gone?
    )
    model_ids: dict[str, str] = field(
        default_factory=dict
    )  # our name -> platform model id
    allowlist: frozenset[str] | None = None  # None = any model the platform serves

    @property
    def api_key(self) -> str:
        return os.environ[self.api_key_env]

    def model_id(self, model: str) -> str:
        if self.allowlist is not None and model not in self.allowlist:
            raise ValueError(
                f"{self.name}: model {model!r} is not allowed (no free quota, no auto-stop); "
                f"allowed: {sorted(self.allowlist)}"
            )
        return self.model_ids.get(model, model)


PROVIDERS = {
    "bailian": Provider(
        "bailian",
        os.environ.get("API_HOST", "") + "/compatible-mode/v1",
        "BEIJING_API_KEY",
        auto_stop=True,
    ),
    "ark": Provider(
        "ark",
        "https://ark.cn-beijing.volces.com/api/v3",
        "ARK_API_KEY",
        auto_stop=True,
        model_ids={
            "kimi-k3.1-pro": "kimi-k3-1-pro-261024",
            "glm-5.4": "glm-5-4-261123",
            "deepseek-v4.1-flash": "deepseek-v4-1-flash-261017",
            "doubao-seed-2.1-pro": "doubao-seed-2-1-pro-260915",
            "deepseek-v4-pro": "deepseek-v4-pro-ga-260813",
            "deepseek-v4-flash": "deepseek-v4-flash-ga-260731",
            "doubao-seed-2.1-lite": "doubao-seed-2-1-lite-260915",
            # 2026-12-13: unused 500K free quotas, already callable (safe mode applies to the whole account)
            "glm-5.2": "glm-5-2-260617",
            "glm-5.3-flash": "glm-5-3-flash-260828",
            "deepseek-v4.1-flash-economy": "deepseek-v4-1-flash-economy-261017",
            # 2026-12-14: more unused 500K quotas; deepseek-v4-pro-260425 and doubao-seed-2-0-pro are shut down (404)
            "doubao-seed-2.1-turbo": "doubao-seed-2-1-turbo-260628",
            "doubao-seed-2.0-lite": "doubao-seed-2-0-lite-260428",
            "doubao-seed-2.0-mini": "doubao-seed-2-0-mini-260428",
        },
    ),
    "scnet": Provider(
        "scnet",
        "https://api.scnet.cn/api/llm/v1",
        "SCNET_API_KEY",
        auto_stop=False,
        allowlist=frozenset({"SCNet-Max"}),
    ),
    "openai": Provider(
        "openai",
        os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "OPENAI_API_KEY",
        auto_stop=False,
    ),
}


def split(model: str) -> tuple[Provider, str]:
    """'ark/kimi-k3.1-pro' -> (ark, 'kimi-k3-1-pro-261024'); a name without a prefix is Bailian.
    '/' rather than ':' because Ollama names already use ':' (qwen3:4b)."""
    name, _, rest = model.partition("/")
    if rest and name in PROVIDERS:
        provider = PROVIDERS[name]
        return provider, provider.model_id(rest)
    return PROVIDERS["bailian"], model


def thinking_body(provider: Provider, thinking: bool) -> dict:
    """The thinking switch in each platform's own dialect ."""
    if provider.name == "openai":
        return json.loads(os.environ.get("OPENAI_EXTRA_BODY") or "{}")
    if provider.name == "ark":
        return {"thinking": {"type": "enabled" if thinking else "disabled"}}
    return {"enable_thinking": thinking}
