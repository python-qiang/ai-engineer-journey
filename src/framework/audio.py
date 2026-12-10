"""
framework/audio.py - 语音: TTS(文字转语音)和 ASR(语音转文字)的调用, 都走百炼工作空间域名

公司网络屏蔽了百炼存放结果文件的 OSS 域名(dashscope-result-bj.oss-cn-beijing.aliyuncs.com), 所以:
- TTS 用 SSE 流式接口, 音频以 base64 分块直接在响应里返回, 不下载结果 URL
- ASR 用实时识别的 WebSocket(qwen-audio-3.1-asr-flash-streaming)和全模态模型的 chat 接口(音频 base64 放进 messages),
  不用需要上传 / 下载 OSS 文件的录音文件识别(filetrans)
音频统一用 16 kHz、单声道、16 bit PCM; 需要文件时再包成 WAV。
"""

import asyncio
import base64
import io
import json
import os
import time
import uuid
import wave

import httpx
import numpy as np
import websockets

from framework.chat import stream_chat

API_HOST = os.environ.get("API_HOST", "")
SAMPLE_RATE = 16000
TTS_MODEL = "qwen-audio-3.1-tts-plus"
ASR_MODEL = "qwen-audio-3.1-asr-flash-streaming"
OMNI_MODEL = "qwen3.8-omni-flash"


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {os.environ['BEIJING_API_KEY']}",
        "Content-Type": "application/json",
    }


def to_wav(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def duration(pcm: bytes, rate: int = SAMPLE_RATE) -> float:
    return len(pcm) / (2 * rate)


def tts(
    text: str, voice: str = "longanhuan_v3.1", model: str = TTS_MODEL, rate: float = 1.0
) -> tuple[bytes, dict, float]:
    """Synthesize speech; returns (16 kHz PCM, usage, seconds until the first audio chunk)."""
    pcm, usage, first = b"", {}, None
    start = time.perf_counter()
    payload = {
        "model": model,
        "input": {
            "text": text,
            "voice": voice,
            "format": "pcm",
            "sample_rate": SAMPLE_RATE,
            "rate": rate,
        },
    }
    with httpx.stream(
        "POST",
        f"{API_HOST}/api/v1/services/audio/tts/SpeechSynthesizer",
        headers={**_headers(), "X-DashScope-SSE": "enable"},
        json=payload,
        timeout=120,
    ) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.read()[:200]!r}")
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            data = json.loads(line[5:])
            chunk = data.get("output", {}).get("audio", {}).get("data")
            if chunk:
                first = first or time.perf_counter() - start
                pcm += base64.b64decode(chunk)
            usage = data.get("usage") or usage
    return pcm, usage, first or 0.0


def add_noise(
    pcm: bytes, snr_db: float, noise: bytes | None = None, seed: int = 0
) -> bytes:
    """Mix white noise (or the given PCM, looped) at a target signal-to-noise ratio in dB."""
    signal = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    if noise is None:
        mix = np.random.default_rng(seed).standard_normal(len(signal))
    else:
        mix = np.resize(
            np.frombuffer(noise, dtype=np.int16).astype(np.float64), len(signal)
        )
    scale = np.sqrt(np.mean(signal**2) / (np.mean(mix**2) * 10 ** (snr_db / 10)))
    out = np.clip(signal + scale * mix, -32768, 32767)
    return out.astype(np.int16).tobytes()


async def _stream_asr(
    pcm: bytes, model: str, vocabulary: dict | None, context: str | None
):
    task = str(uuid.uuid4())
    parameters = {"format": "pcm", "sample_rate": SAMPLE_RATE}
    if vocabulary:
        parameters["vocabulary"] = vocabulary
    payload_input = (
        {
            "context": [
                {"role": "user", "content": [{"type": "input_text", "text": context}]}
            ]
        }
        if context
        else {}
    )
    url = API_HOST.replace("https://", "wss://") + "/api-ws/v1/inference"
    async with websockets.connect(
        url,
        additional_headers={"Authorization": f"Bearer {os.environ['BEIJING_API_KEY']}"},
    ) as ws:
        await ws.send(
            json.dumps(
                {
                    "header": {
                        "action": "run-task",
                        "task_id": task,
                        "streaming": "duplex",
                    },
                    "payload": {
                        "task_group": "audio",
                        "task": "asr",
                        "function": "recognition",
                        "model": model,
                        "parameters": parameters,
                        "input": payload_input,
                    },
                }
            )
        )
        started = json.loads(await ws.recv())
        if started["header"]["event"] != "task-started":
            raise RuntimeError(f"ASR task not started: {started['header']}")
        for i in range(0, len(pcm), 3200):  # 100 ms per frame
            await ws.send(pcm[i : i + 3200])
        await ws.send(
            json.dumps(
                {
                    "header": {
                        "action": "finish-task",
                        "task_id": task,
                        "streaming": "duplex",
                    },
                    "payload": {"input": {}},
                }
            )
        )
        sentences, usage = [], {}
        async for message in ws:
            data = json.loads(message)
            event = data["header"]["event"]
            if event == "result-generated":
                sentence = data["payload"]["output"]["sentence"]
                if sentence.get("sentence_end") and not sentence.get("heartbeat"):
                    sentences.append(sentence["text"])
            elif event == "task-finished":
                usage = data["payload"].get("usage", {})
                break
            elif event == "task-failed":
                raise RuntimeError(
                    f"ASR task failed: {data['header'].get('error_message')}"
                )
        return "".join(sentences), usage


def asr_streaming(
    pcm: bytes,
    model: str = ASR_MODEL,
    vocabulary: dict | None = None,
    context: str | None = None,
) -> tuple[str, dict]:
    """Dedicated ASR over WebSocket. The audio is sent as fast as possible, not at real-time pace."""
    return asyncio.run(_stream_asr(pcm, model, vocabulary, context))


def asr_omni(pcm: bytes, prompt: str, model: str = OMNI_MODEL) -> tuple[str, dict]:
    """Transcribe with an omni (audio-in) chat model: the WAV goes into messages as base64 input_audio."""
    data = base64.b64encode(to_wav(pcm)).decode()
    content = [
        {
            "type": "input_audio",
            "input_audio": {"data": f"data:audio/wav;base64,{data}", "format": "wav"},
        },
        {"type": "text", "text": prompt},
    ]
    text, usage, _ = stream_chat(
        [{"role": "user", "content": content}], model=model, print_content=False
    )
    return text.strip(), usage


SPEAKING_OMNI_MODEL = "qwen3.5-omni-plus"
OMNI_OUTPUT_RATE = 24000  # omni audio output: 16-bit mono PCM at 24 kHz


def omni_speak(
    messages: list[dict], model: str = SPEAKING_OMNI_MODEL, voice: str = "Tina"
) -> dict:
    """Ask an omni model for a text + audio answer (streaming is required for audio output).

    Returns {"text", "pcm" (24 kHz), "usage", "first_audio" (s), "seconds"}.
    """
    payload = {
        "model": model,
        "messages": messages,
        "modalities": ["text", "audio"],
        "audio": {"voice": voice, "format": "wav"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    text, transcript, pcm, usage, first = "", "", b"", {}, None
    start = time.perf_counter()
    with httpx.stream(
        "POST",
        f"{API_HOST}/compatible-mode/v1/chat/completions",
        headers=_headers(),
        json=payload,
        timeout=180,
    ) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.read()[:200]!r}")
        for line in resp.iter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            data = json.loads(line[5:])
            usage = data.get("usage") or usage
            for choice in data.get("choices", []):
                delta = choice.get("delta", {})
                text += delta.get("content") or ""
                audio = delta.get("audio") or {}
                transcript += audio.get("transcript") or ""
                if audio.get("data"):
                    first = first or time.perf_counter() - start
                    pcm += base64.b64decode(audio["data"])
    return {
        "text": max(text, transcript, key=len),
        "pcm": pcm,
        "usage": usage,
        "first_audio": first or 0.0,
        "seconds": time.perf_counter() - start,
    }


def resample(pcm: bytes, source_rate: int, target_rate: int = SAMPLE_RATE) -> bytes:
    """Linear-interpolation resampling (good enough to feed 24 kHz omni output to a 16 kHz ASR)."""
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    n = int(len(samples) * target_rate / source_rate)
    out = np.interp(
        np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples
    )
    return out.astype(np.int16).tobytes()
