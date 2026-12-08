"""Chat / vision calls with a model pool: on 403 (free quota exhausted) switch to the next model."""

import base64
import os
import time

import httpx

# Only models with remaining free quota (user's list, 2026-12-08). glm-5.4 rejects our parameters (HTTP 400), so it is left out.
TEXT_MODELS = ["qwen4-max", "kimi-k3.1-pro", "deepseek-v4.1-flash-1017", "qwen4-35b-a3b", "tongyi-xiaomi-analysis-pro"]
# None of the free-quota models accept images. All screenshots of the knowledge base are already described in the local cache;
# set VISION_MODELS (comma separated) only if you accept paid / other vision models for new screenshots.
VISION_MODELS = [m for m in os.environ.get("VISION_MODELS", "").split(",") if m]
_dead: set[str] = set()


def _post(model: str, messages: list[dict], max_tokens: int) -> str:
    url = f"{os.environ['API_HOST']}/compatible-mode/v1/chat/completions"
    headers = {"Authorization": f"Bearer {os.environ['BEIJING_API_KEY']}"}
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "enable_thinking": False, "temperature": 0.2}
    for attempt in range(3):
        resp = httpx.post(url, headers=headers, json=payload, timeout=httpx.Timeout(300.0, connect=15.0))
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        if resp.status_code == 403 or "quota" in resp.text.lower():
            raise PermissionError(resp.text[:200])
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        raise RuntimeError(f"{model}: HTTP {resp.status_code} {resp.text[:200]}")
    raise RuntimeError(f"{model}: retries exhausted")


def _with_pool(pool: list[str], messages: list[dict], max_tokens: int) -> tuple[str, str]:
    for model in pool:
        if model in _dead:
            continue
        try:
            return _post(model, messages, max_tokens), model
        except PermissionError:
            _dead.add(model)
    raise RuntimeError(f"all models exhausted: {pool}")


def chat(prompt: str, max_tokens: int = 8000) -> tuple[str, str]:
    return _with_pool(TEXT_MODELS, [{"role": "user", "content": prompt}], max_tokens)


def vision(image: bytes, prompt: str, mime: str = "image/png", max_tokens: int = 1500) -> tuple[str, str]:
    data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}, {"type": "text", "text": prompt}]}]
    return _with_pool(VISION_MODELS, messages, max_tokens)
