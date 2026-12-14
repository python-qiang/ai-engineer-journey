"""
framework/providers.py - the three OpenAI-compatible platforms this project uses, and how they differ

"OpenAI-compatible" only covers the skeleton (/chat/completions, messages, tools, SSE). Everything beyond it
(thinking switches, model ids, quota, what happens when the free quota runs out) is per platform and
sometimes per model; tools/provider_probe.py measures it, the findings live in week12 notes §9.

- bailian: Alibaba Bailian. Free quota per model, the console's "stop when used up" switch is ON.
- ark:     Volcengine Ark. 500K free tokens per model, "safe experience mode" stops at the free quota.
           Model ids must carry a version suffix (kimi-k3-1-pro-261024); the bare name returns 404.
- scnet:   SCNet. Only SCNet-Max has a free quota; there is NO auto-stop, usage beyond the quota is charged
           to the cash balance. MODEL_ALLOWLIST makes every other SCNet model fail before a request is sent.
"""

import json
import os
import shutil
import subprocess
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
    """The thinking switch in each platform's own dialect (all verified by tools/provider_probe.py)."""
    if provider.name == "ark":
        return {"thinking": {"type": "enabled" if thinking else "disabled"}}
    return {"enable_thinking": thinking}


def ark_free_quota() -> dict[str, int]:
    """Remaining free tokens per Ark model id prefix (e.g. 'kimi-k3-1-pro'), via the logged-in arkcli."""
    if not shutil.which("arkcli"):
        raise RuntimeError("arkcli is not installed")
    out = subprocess.run(
        [
            "arkcli",
            "usage",
            "balance",
            "--type",
            "free-quota",
            "--modality",
            "LLM",
            "--page-all",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    quotas = {}
    for item in json.loads(out)["items"]:
        packs = item.get("resource_packs") or [item.get("free_usage") or {}]
        quotas[item["model"]] = sum(int(p.get("remaining", 0)) for p in packs)
    return quotas


def scnet_free_quota() -> dict[str, int]:
    """Remaining free tokens per SCNet model, read from the console API with the browser session cookie."""
    import httpx

    response = httpx.post(
        "https://www.scnet.cn/acx/charge/account/llmapi/resource/list/statistics",
        cookies={
            "userName": os.environ["SCNET_USER"],
            "Token": os.environ["SCNET_TOKEN"],
        },
        json={"accountId": os.environ["SCNET_ACCOUNT_ID"]},
        timeout=30,
    )
    body = response.json()
    if response.status_code != 200 or body.get("code") != "0":
        raise RuntimeError(
            f"SCNet quota query failed ({response.status_code}): {body.get('msg')}; refresh SCNET_TOKEN"
        )
    quotas: dict[str, int] = {}
    for row in body["data"]["list"]:
        if row.get("status") == "enable":
            quotas[row["resourceId"]] = quotas.get(row["resourceId"], 0) + int(
                row["balance"]
            )
    return quotas
