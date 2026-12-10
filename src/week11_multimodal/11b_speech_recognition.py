"""
第11周 - 任务 b: 语音识别(ASR, Automatic Speech Recognition)—— 专用 ASR / 全模态模型 / 本地 Whisper, 用 CER 比

基于 11a 扩展: 同样"数据自己生成、答案已知"—— 12 句话(8 中 4 英, 含 httpx 术语、人名、数字、订单号)先用 TTS 合成, 再加噪声;
CER 用 11a 写的 framework/text_metrics.py。调用代码在 framework/audio.py。

=== 本任务完成后你需要掌握的 ===

1. 三类语音识别方案:
   - 专用 ASR 模型(qwen-audio-3.1-asr-flash-streaming): 为转写训练, 支持热词(hotword)和上下文增强, 流式, 便宜
   - 全模态模型(qwen3.8-omni-flash): 音频直接放进 chat 的 messages, 一个模型既能转写也能直接回答问题(端到端), 7 token / 秒
   - 本地开源模型(faster-whisper, OpenAI Whisper 的 CTranslate2 加速版): 离线、数据不出本机, 但要自己的 CPU / GPU
2. 怎么比: CER(字错误率)。比较前要统一格式, 否则"五秒"和"5秒"会被算成错: 这是 ITN(Inverse Text Normalization 逆文本规范化,
   把读出来的数字写成阿拉伯数字)的差别, 不是识别错误; 另外单独看关键词(术语、人名、数字)对不对 —— 业务上错一个订单号比错一个"的"严重得多
3. RTF(Real-Time Factor 实时率): 处理时间 / 音频时长, 小于 1 才跟得上实时
4. 噪声鲁棒性: 白噪声按 SNR(Signal-to-Noise Ratio 信噪比, 单位 dB, 越小越吵)加, 再加一路"旁边有人在说话"的人声干扰
5. 热词 / 上下文: 领域术语(ConnectTimeout、HTTPX_LOG_LEVEL)和人名不在常用词里, 要告诉 ASR —— 专用 ASR 用 vocabulary,
   全模态模型写进 prompt, Whisper 用 initial_prompt

=== 本任务不需要关心的 ===

- 声学模型原理(梅尔频谱、CTC、Transformer 编解码): 知道"音频切帧 -> 编码 -> 解码成文字"就够
- 说话人分离(diarization)、方言、时间戳: 百炼的录音文件识别都支持, 本任务不用
- 真正的实时流式(边说边出字): 本任务把整段音频一次发完, 实时交互留到 11c 讲概念、第 17-18 周实现

=== 练习 ===

Part A 准备音频: 12 句话用 qwen-audio-3.1-tts-plus 合成(16 kHz PCM, 缓存在 .cache/audio/); 4 种条件: 干净 / 白噪声 SNR 10 dB /
       白噪声 SNR 0 dB / 人声干扰 SNR 5 dB(背景是另一个音色念的车站广播)
Part B 三个系统 × 4 种条件: CER、关键词命中率、RTF
Part C 热词: 干净和 SNR 10 dB 两种条件下, 三个系统各自加上术语表, 看 CER 和关键词有没有变化
Part D 逐句看错在哪里(干净条件), 找出"识别对了但格式不同"和"真的听错了"

运行: python 11b_speech_recognition.py
结果追加到 devenv_temp/test_results/week11/11b_speech_recognition.md; 识别结果存在同目录 11b_outputs.json(重跑不再花钱)

=== 实际完成情况(2026-12-10) ===

- 专用 ASR(qwen-audio-3.1-asr-flash-streaming)最稳: 干净、SNR 10、SNR 0 都几乎 0 错, 人声干扰下 CER 0.08(丢了 1 句英文)
- 全模态 qwen3.8-omni-flash 白噪声下和专用 ASR 一样好, 但有人在旁边说话时会转写错人: 12 句里 5 句写出了背景里的车站广播, 1 句编了一句话,
  CER 0.45 —— prompt 只说"转写这段语音", 没说转写哪个人
- 本地 faster-whisper small: 英文 0 错; 中文 CER 0.23, 大部分是输出了繁体字(还有"连接持""重视三次"这类真听错);
  initial_prompt 写一行简体术语表后 CER 0.15 -> 0.04, 主要是变回了简体
- 热词: 专用 ASR 本来就全对, 加不加一样; omni 干净条件下多对 1 个术语; RTF: 专用 ASR 约 1.1(流式接口按实时节奏处理), omni 约 0.9-1.5, Whisper small 在 8 核 CPU 上约 0.7
- 公司网络屏蔽了百炼的 OSS 结果域名, 录音文件识别(filetrans)用不了, TTS 改用 SSE
- 详见 docs/notes.md §2

=== 提示 ===

- 公司网络屏蔽了百炼存放结果文件的 OSS 域名, 所以 TTS 用 SSE 流式取音频、ASR 用 WebSocket 和 chat 接口; 需要上传 / 下载文件的录音文件识别(filetrans)用不了
- faster-whisper 第一次运行会从 Hugging Face 下载 small 模型(约 480 MB); CPU 上用 int8
- 合成语音比真人录音清晰、语速均匀, CER 会偏低; 结论只能用来比较系统和条件, 不代表真实场景的绝对水平
"""

import contextlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from media import BACKGROUND_TEXT, HOTWORDS, SENTENCES

from framework.audio import (
    ASR_MODEL,
    OMNI_MODEL,
    TTS_MODEL,
    add_noise,
    asr_omni,
    asr_streaming,
    duration,
    tts,
)
from framework.free_models import ensure_quota
from framework.text_metrics import cer, normalize, numbers_to_digits

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week11"
STORE_PATH = RESULTS_DIR / "11b_outputs.json"
AUDIO_DIR = ROOT / ".cache" / "audio"
WHISPER_SIZE = "small"
CONDITIONS = ["clean", "white_snr10", "white_snr0", "babble_snr5"]
SYSTEMS = ["asr-streaming", "omni-flash", f"whisper-{WHISPER_SIZE}"]
OMNI_PROMPT = "把这段语音逐字转写成文字, 只输出转写结果, 不要翻译、不要解释。"
_whisper = None


def load_store():
    return (
        json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if STORE_PATH.exists()
        else {}
    )


def save_store(store):
    STORE_PATH.write_text(
        json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def clean_audio(sentence_id: str, text: str, voice: str = "longanhuan_v3.1") -> bytes:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    path = AUDIO_DIR / f"{sentence_id}.pcm"
    if not path.exists():
        pcm, _, _ = tts(text, voice=voice)
        path.write_bytes(pcm)
    return path.read_bytes()


def condition_audio(pcm: bytes, condition: str, background: bytes) -> bytes:
    if condition == "clean":
        return pcm
    if condition == "white_snr10":
        return add_noise(pcm, 10)
    if condition == "white_snr0":
        return add_noise(pcm, 0)
    return add_noise(pcm, 5, noise=background)


def whisper(pcm: bytes, prompt: str | None):
    global _whisper
    import numpy as np
    from faster_whisper import WhisperModel

    if _whisper is None:
        _whisper = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    segments, info = _whisper.transcribe(audio, beam_size=5, initial_prompt=prompt)
    return "".join(s.text for s in segments).strip(), {"language": info.language}


def transcribe(store, system, sentence, condition, pcm, hotwords: bool):
    key = f"{system}:{sentence['id']}:{condition}:{'hot' if hotwords else 'plain'}"
    if key in store:
        return store[key]
    start = time.perf_counter()
    if system == "asr-streaming":
        vocabulary = {w: 5 for w in HOTWORDS} if hotwords else None
        text, usage = asr_streaming(pcm, vocabulary=vocabulary)
        model = ASR_MODEL
    elif system == "omni-flash":
        prompt = OMNI_PROMPT + (
            f"\n可能出现的专有名词: {', '.join(HOTWORDS)}" if hotwords else ""
        )
        text, usage = asr_omni(pcm, prompt)
        model = OMNI_MODEL
    else:
        prompt = ("术语: " + ", ".join(HOTWORDS) + "。") if hotwords else None
        text, usage = whisper(pcm, prompt)
        model = f"faster-whisper {WHISPER_SIZE} int8 (CPU)"
    store[key] = {
        "model": model,
        "text": text,
        "usage": usage,
        "seconds": round(time.perf_counter() - start, 3),
        "audio_seconds": round(duration(pcm), 3),
    }
    save_store(store)
    return store[key]


def terms_hit(sentence, text):
    hyp = normalize(numbers_to_digits(text))
    return sum(t in hyp for t in sentence["terms"]), len(sentence["terms"])


def summarize(records):
    cers = [cer(s["text"], r["text"], numbers=True) for s, r in records]
    hits = [terms_hit(s, r["text"]) for s, r in records]
    rtf = sum(r["seconds"] for _, r in records) / sum(
        r["audio_seconds"] for _, r in records
    )
    return sum(cers) / len(cers), sum(h for h, _ in hits), sum(n for _, n in hits), rtf


def run_grid(store, audio, hotwords, conditions):
    rows = {}
    for system in SYSTEMS:
        for condition in conditions:
            records = [
                (
                    s,
                    transcribe(
                        store, system, s, condition, audio[s["id"]][condition], hotwords
                    ),
                )
                for s in SENTENCES
            ]
            rows[(system, condition)] = records
    return rows


def part_a(store):
    print("\n## Part A: test audio\n")
    background = clean_audio("background", BACKGROUND_TEXT, voice="longanlingxin_v3.1")
    audio = {}
    for s in SENTENCES:
        pcm = clean_audio(s["id"], s["text"])
        audio[s["id"]] = {c: condition_audio(pcm, c, background) for c in CONDITIONS}
    total = sum(duration(a["clean"]) for a in audio.values())
    print(
        f"- {len(SENTENCES)} sentences ({TTS_MODEL}, voice longanhuan_v3.1, 16 kHz), {total:.1f} s of speech; background: longanlingxin_v3.1"
    )
    print(f"- conditions: {', '.join(CONDITIONS)}")
    return audio


def part_b(store, audio):
    print("\n## Part B: three systems x four conditions (no hotwords)\n")
    rows = run_grid(store, audio, False, CONDITIONS)
    print("| system | condition | mean CER | key terms | RTF |")
    print("|---|---|---|---|---|")
    for (system, condition), records in rows.items():
        mean_cer, hit, n, rtf = summarize(records)
        print(f"| {system} | {condition} | {mean_cer:.3f} | {hit}/{n} | {rtf:.2f} |")
    print("\n### by language (clean)\n")
    for system in SYSTEMS:
        for lang in ("zh", "en"):
            records = [(s, r) for s, r in rows[(system, "clean")] if s["lang"] == lang]
            mean_cer, hit, n, _ = summarize(records)
            print(f"- {system} {lang}: CER {mean_cer:.3f}, key terms {hit}/{n}")
    return rows


def part_c(store, audio, base):
    print("\n## Part C: hotwords / context (term list given to each system)\n")
    print(f"- term list: {', '.join(HOTWORDS)}\n")
    rows = run_grid(store, audio, True, ["clean", "white_snr10"])
    print("| system | condition | CER without -> with | key terms without -> with |")
    print("|---|---|---|---|")
    for (system, condition), records in rows.items():
        c0, h0, n, _ = summarize(base[(system, condition)])
        c1, h1, _, _ = summarize(records)
        print(
            f"| {system} | {condition} | {c0:.3f} -> {c1:.3f} | {h0}/{n} -> {h1}/{n} |"
        )
    return rows


def part_d(base, hot):
    print(
        "\n## Part D: every clean transcript (CER after number normalisation; terms missed)\n"
    )
    for s in SENTENCES:
        print(f"- **{s['id']}** {s['text']}")
        for system in SYSTEMS:
            for label, rows in (("plain", base), ("hotwords", hot)):
                r = {x["id"]: y for x, y in rows[(system, "clean")]}[s["id"]]
                hyp = normalize(numbers_to_digits(r["text"]))
                missed = [t for t in s["terms"] if t not in hyp]
                print(
                    f"  - {system} ({label}): CER {cer(s['text'], r['text'], numbers=True):.2f}, "
                    f"missed {missed or '-'}: `{r['text']}`"
                )


if __name__ == "__main__":
    store = load_store()
    ensure_quota(
        {TTS_MODEL: 13 * 150, ASR_MODEL: 72 * 150, OMNI_MODEL: 72 * 150}, margin=1.3
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "11b_speech_recognition.md"
    audio = part_a(store)
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n# RUN: {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        part_a(store)
        base = part_b(store, audio)
        hot = part_c(store, audio, base)
        part_d(base, hot)
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. 为什么算 CER 之前要把"五秒"和"5秒"统一? 不统一会让哪类系统吃亏?
2. 只看平均 CER 够不够? 为什么还要单独看关键词?
3. 专用 ASR 和全模态模型都能转写, 各自适合什么场景? "端到端"省掉了什么, 又失去了什么?
4. 本地 Whisper 的优点是什么? 这次它在哪些条件下明显变差?
5. 合成语音测出来的 CER, 能直接当成真实用户录音的效果吗? 要上线前还该怎么测?
"""
