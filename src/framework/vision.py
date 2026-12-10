"""
framework/vision.py - 调用视觉模型(Vision Language Model)识别图片中的文字

用于扫描件 PDF 的 OCR(第 6 周 06a), 以及把语雀里的截图转成文字。第 11 周会系统学习多模态。
默认 VISION_MODEL="auto": 用还有免费额度、能看图的模型(qwen3.5-omni-plus 等, 见 framework/free_models.py)。
"""

import base64
import logging
import os

import httpx

from framework.consts import beijing_openai_base_http_api_url

logger = logging.getLogger(__name__)

VISION_MODEL = os.environ.get("VISION_MODEL", "auto")
OCR_PROMPT = "请把图片中的全部文字按原有的阅读顺序完整转写出来。表格用 Markdown 表格表示; 不要添加任何解释或总结。"


def image_to_text(
    image: bytes,
    mime: str = "image/png",
    prompt: str = OCR_PROMPT,
    model: str = VISION_MODEL,
    url: str = beijing_openai_base_http_api_url,
) -> tuple[str, dict | None]:
    """Send one image to a vision model and return (text, usage). model="auto" tries free vision models in order."""
    if model == "auto":
        from framework.free_models import free_models

        last_error = None
        for candidate in free_models("vision"):
            try:
                return image_to_text(image, mime, prompt, candidate, url)
            except RuntimeError as e:
                if not str(e).startswith(("HTTP 403", "HTTP 400")):
                    raise
                last_error = e
        raise RuntimeError(f"no free vision model available: {last_error}")

    data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    if "omni" in model:
        payload["modalities"] = ["text"]
    headers = {
        "Authorization": f"Bearer {os.environ['BEIJING_API_KEY']}",
        "Content-Type": "application/json",
    }
    resp = httpx.post(
        url, headers=headers, json=payload, timeout=httpx.Timeout(180.0, connect=10.0)
    )
    if resp.status_code != 200:
        logger.error(
            "Vision API error: HTTP %d - %s", resp.status_code, resp.text[:200]
        )
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    return data["choices"][0]["message"]["content"], data.get("usage")


def image_part(image: bytes, mime: str = "image/png") -> dict:
    """One OpenAI-style content part carrying a base64 image (data URL)."""
    data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    return {"type": "image_url", "image_url": {"url": data_url}}


def image_message(images: list[bytes], text: str) -> list[dict]:
    """User content with the images first and the question last (the order used in the Bailian examples)."""
    return [image_part(i) for i in images] + [{"type": "text", "text": text}]
