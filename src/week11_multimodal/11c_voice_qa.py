"""
第11周 - 任务 c: TTS(文字转语音)与语音问答闭环 —— 说一句话问 httpx, 听到回答

基于 11b(framework/audio.py 的 TTS / ASR)和第 10 周 10e 的 Advanced RAG(dense top-20 -> qwen3-vl-rerank -> top-5 -> qwen4-max)扩展:
把两头接上语音, 测每一段花了多少时间、哪里可以省。

=== 本任务完成后你需要掌握的 ===

1. 级联(cascade)语音问答: 语音 -> ASR -> 检索 + LLM -> TTS -> 语音。每一段都能单独换、单独查错
2. 端到端(end-to-end): 全模态模型直接输出语音(qwen3.5-omni-plus 的 modalities=["text","audio"]);
   但 RAG 的检索仍然要文字查询, 所以 ASR 这一步省不掉, 省掉的是"LLM 写完再交给 TTS"
3. 用户感受到的延迟 = 说完话到听见第一个字(time to first audio)。拆成: ASR、检索(embedding + rerank)、LLM 首 token / 写完、TTS 首个音频块
4. 降延迟的标准做法: LLM 流式输出, 每写完一句就送去 TTS(sentence-level streaming), 不等整段回答写完
5. 给耳朵听的回答和给眼睛看的回答不一样: 不要 Markdown、不要 [1] 引用编号、不要代码块, 标识符要能念(HTTPX_LOG_LEVEL 会被念成"下划线")
6. TTS 的控制: 音色(voice)、语速(rate)

=== 本任务不需要关心的 ===

- 实时语音对话(WebSocket 双向流、打断 barge-in、VAD 语音活动检测)、Realtime API: 只讲概念, 第 17-18 周做前端时再实现
- 声音复刻(voice cloning)、SSML 细节
- 播放音频: 结果存成 WAV 文件, 自己用播放器听

=== 练习 ===

Part A TTS 控制: 同一句话用 3 种语速、2 种音色合成, 记录时长和首个音频块的延迟
Part B 级联闭环: 4 个问题(来自第 10 周评测集)先合成为语音; ASR -> 检索 + rerank -> qwen4-max 回答 -> TTS;
       回答用两种 prompt: 第 10 周 10e 的书面版 / 口语版; 记录每段延迟、TTS 字数, 再把回答的语音用 ASR 转回文字, 检查关键事实还在不在
Part C 按句流式: 记录 LLM 写完第一句的时间, 算"第一句就送 TTS"能把听到第一个字的时间提前多少
Part D 端到端对照: 同样的检索结果交给 qwen3.5-omni-plus, 直接输出语音, 比较延迟和关键事实

运行: python 11c_voice_qa.py
结果追加到 devenv_temp/test_results/week11/11c_voice_qa.md; 生成的 WAV 在 devenv_temp/test_results/week11/audio/

=== 实际完成情况(2026-12-10) ===

- 4 个问题的关键事实在文字和语音里都在(语音再用 ASR 转回文字检查); 但"httpx"在语音里被听成"HTTP/X""HTTP/2", "0.25.0"被听成"0.250"
- 书面版回答直接念太长: m08 有 1265 字、念 86 秒, 还会念出 URL 和代码; 口语版 405 字、28.5 秒, 4 题平均短 2-3 倍
- 表里"说完到听见第一个字"约 17-24 秒, 但大头是测量方式: ASR 一栏(6-8 秒)是按实时节奏送音频, 真实流式识别在用户说话时就在跑;
  "embed+search"一栏(5.5-8 秒)主要是本地 70 MB embedding 缓存文件的写盘。去掉这两项, 口语版约 7-9 秒
- 按句流式: 口语版回答本来就短, 只省 0.2-0.9 秒; 长的书面版能省 3.3 秒
- 端到端 qwen3.5-omni-plus: 首个音频块 2.6-3.6 秒, 比"LLM 写完 + TTS 首块"(约 4-5 秒)快 1.5-2 秒; 语音里关键事实都在, 但流式返回的文字部分不完整(没查清是接口行为还是解析问题)
- 详见 docs/notes.md §3

=== 提示 ===

- qwen-audio-3.1-tts-plus 免费额度只有 1 万 token(每句约 90), 本任务约用 3000; 每次合成都有缓存(存在 11c_outputs.json 里的不再调用)
- 延迟是单次测量, 网络波动很大, 只看量级
"""

import contextlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from framework.audio import (
    OMNI_OUTPUT_RATE,
    SPEAKING_OMNI_MODEL,
    TTS_MODEL,
    asr_streaming,
    duration,
    omni_speak,
    resample,
    to_wav,
    tts,
)
from framework.free_models import ensure_quota
from framework.hybrid import dense_scores, top_indices
from framework.lc import chat_model
from framework.rerank import rerank_scores
from framework.text_metrics import normalize, numbers_to_digits
from week10_advanced_rag.corpus import build_chunks, load_questions

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week11"
AUDIO_OUT = RESULTS_DIR / "audio"
STORE_PATH = RESULTS_DIR / "11c_outputs.json"
GEN_MODEL = "qwen4-max"
QUESTION_IDS = ["p01", "i04", "m08", "k01"]

WRITTEN = (
    "你是 httpx(Python HTTP 客户端库)的文档助手, 只能依据<资料>回答<问题>。\n"
    "规则: 只用资料里明确写出的信息; 资料里没有就说没有找到; 每个关键结论后用 [编号] 标注来源; "
    "资料之间不一致要指出并说明哪个较新; 用问题的语言回答, 先给结论。"
)
SPOKEN = (
    "你是语音助手, 回答会被直接念给用户听。只能依据<资料>回答<问题>, 资料里没有就说没有找到。\n"
    "要求: 用问题的语言, 两三句话, 先说结论; 不要 Markdown、不要列表、不要代码块、不要念引用编号; "
    "参数名和类名用口语读法(例如 max_connections 说成 max connections); 资料之间说法不一致时用一句话提醒。"
)
SENTENCE_END = re.compile(r"[。！？!?\n]|\.\s")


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


def save_wav(name, pcm, rate=16000):
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)
    (AUDIO_OUT / f"{name}.wav").write_bytes(to_wav(pcm, rate))


def cached_tts(store, key, text, **kwargs):
    """TTS with the PCM stored on disk and timings in the store (free quota is small)."""
    path = AUDIO_OUT / f"{key}.pcm"
    if key not in store or not path.exists():
        start = time.perf_counter()
        pcm, usage, first = tts(text, **kwargs)
        AUDIO_OUT.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pcm)
        store[key] = {
            "model": TTS_MODEL,
            "text": text,
            "usage": usage,
            "first_audio": round(first, 3),
            "seconds": round(time.perf_counter() - start, 3),
            "audio_seconds": round(duration(pcm), 3),
        }
        save_store(store)
    return path.read_bytes(), store[key]


def speakable(text: str) -> str:
    """Strip what should not be read aloud: citations [1], Markdown marks, code fences."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"[*#>`|]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def facts_present(question, text):
    hyp = normalize(numbers_to_digits(text))
    return [normalize(numbers_to_digits(a)) in hyp for a in question["answer"]]


class Retriever:
    def __init__(self):
        self.texts = [c.text for c in build_chunks()]

    def __call__(self, query):
        start = time.perf_counter()
        cands = top_indices(dense_scores(self.texts, [query])[0], 20)
        t1 = time.perf_counter()
        scores = rerank_scores(query, [self.texts[i] for i in cands])
        t2 = time.perf_counter()
        top = [i for _, i in sorted(zip(scores, cands), key=lambda p: -p[0])][:5]
        context = "\n\n".join(f"[{n + 1}] {self.texts[i]}" for n, i in enumerate(top))
        return context, {"dense": t1 - start, "rerank": t2 - t1}


def generate(system, question, context):
    """Stream the answer; record time to first token and to the end of the first sentence."""
    llm = chat_model(GEN_MODEL)
    messages = [
        ("system", system),
        ("human", f"<资料>\n{context}\n</资料>\n\n<问题>{question}</问题>"),
    ]
    start, first, first_sentence, text = time.perf_counter(), None, None, ""
    for chunk in llm.stream(messages):
        if chunk.content:
            first = first or time.perf_counter() - start
            text += chunk.content
            if first_sentence is None and SENTENCE_END.search(text):
                first_sentence = time.perf_counter() - start
    total = time.perf_counter() - start
    return text, {
        "ttft": first,
        "first_sentence": first_sentence or total,
        "total": total,
    }


def part_a(store):
    print(f"\n## Part A: TTS controls ({TTS_MODEL})\n")
    text = "连接池默认最多一百个连接，空闲连接五秒后关闭。"
    print("| voice | rate | audio s | first audio s | total s | output tokens |")
    print("|---|---|---|---|---|---|")
    for voice, rate in (
        ("longanhuan_v3.1", 0.8),
        ("longanhuan_v3.1", 1.0),
        ("longanhuan_v3.1", 1.3),
        ("longanlingxin_v3.1", 1.0),
    ):
        key = f"A:{voice}:{rate}"
        pcm, rec = cached_tts(store, key, text, voice=voice, rate=rate)
        save_wav(key.replace(":", "_"), pcm)
        print(
            f"| {voice} | {rate} | {rec['audio_seconds']:.2f} | {rec['first_audio']:.2f} | {rec['seconds']:.2f} | "
            f"{(rec['usage'] or {}).get('output_tokens')} |"
        )


def part_b_c(store, questions, retriever):
    print(
        "\n## Part B: cascade voice QA (ASR -> retrieve + rerank -> qwen4-max -> TTS)\n"
    )
    rows = []
    for q in questions:
        q_pcm, _ = cached_tts(store, f"Q:{q['id']}", q["question"])
        key = f"B:{q['id']}"
        if key not in store:
            t0 = time.perf_counter()
            transcript, _ = asr_streaming(q_pcm)
            asr_s = time.perf_counter() - t0
            context, ret = retriever(transcript)
            answers = {}
            for name, system in (("written", WRITTEN), ("spoken", SPOKEN)):
                text, timing = generate(system, transcript, context)
                answers[name] = {"text": text, "timing": timing}
            store[key] = {
                "model": GEN_MODEL,
                "transcript": transcript,
                "asr": asr_s,
                "retrieval": ret,
                "context": context,
                "answers": answers,
            }
            save_store(store)
        rec = store[key]
        for name, ans in rec["answers"].items():
            spoken_text = speakable(ans["text"]) if name == "written" else ans["text"]
            a_pcm, tts_rec = cached_tts(store, f"T:{q['id']}:{name}", spoken_text)
            save_wav(f"answer_{q['id']}_{name}", a_pcm)
            back_key = f"R:{q['id']}:{name}"
            if back_key not in store:
                store[back_key] = {
                    "model": "qwen-audio-3.1-asr-flash-streaming",
                    "text": asr_streaming(a_pcm)[0],
                }
                save_store(store)
            rows.append((q, name, rec, ans, tts_rec, store[back_key]["text"]))
    print(
        "| q | prompt | ASR s | embed+search s | rerank s | LLM TTFT s | LLM done s | TTS first audio s | first audio after speech (s) | answer chars | audio s | facts in text / in audio |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for q, name, rec, ans, tts_rec, back in rows:
        t = ans["timing"]
        wait = (
            rec["asr"]
            + rec["retrieval"]["dense"]
            + rec["retrieval"]["rerank"]
            + t["total"]
            + tts_rec["first_audio"]
        )
        print(
            f"| {q['id']} | {name} | {rec['asr']:.2f} | {rec['retrieval']['dense']:.2f} | {rec['retrieval']['rerank']:.2f} | "
            f"{t['ttft']:.2f} | {t['total']:.2f} | {tts_rec['first_audio']:.2f} | {wait:.2f} | {len(tts_rec['text'])} | "
            f"{tts_rec['audio_seconds']:.1f} | {sum(facts_present(q, ans['text']))}/{len(q['answer'])} / {sum(facts_present(q, back))}/{len(q['answer'])} |"
        )
    print("\n### transcripts and answers\n")
    for q, name, rec, ans, tts_rec, back in rows:
        if name == "written":
            print(f"- **{q['id']}** asked: {q['question']} | ASR: {rec['transcript']}")
        print(
            f"  - {name} ({len(ans['text'])} chars written, {len(tts_rec['text'])} chars spoken): {ans['text'][:220]!r}"
        )
        print(f"    - heard back: {back[:160]!r}")
    print(
        "\n## Part C: sentence-level streaming (send the first sentence to TTS as soon as it is written)\n"
    )
    print(
        "| q | prompt | wait for full answer s | wait for first sentence s | saved s |"
    )
    print("|---|---|---|---|---|")
    for q, name, rec, ans, tts_rec, _ in rows:
        t = ans["timing"]
        before = rec["asr"] + sum(rec["retrieval"].values())
        full = before + t["total"] + tts_rec["first_audio"]
        first = before + t["first_sentence"] + tts_rec["first_audio"]
        print(f"| {q['id']} | {name} | {full:.2f} | {first:.2f} | {full - first:.2f} |")
    print(
        "\n(The TTS first-audio time of the whole answer is used for the first sentence too; a shorter input would start slightly sooner.)"
    )
    return rows


def part_d(store, questions):
    print(
        f"\n## Part D: end-to-end speech output ({SPEAKING_OMNI_MODEL}, same retrieved context, spoken prompt)\n"
    )
    print(
        "| q | first audio s | total s | audio s | output audio tokens | facts in text / in audio |"
    )
    print("|---|---|---|---|---|---|")
    for q in questions:
        rec = store[f"B:{q['id']}"]
        key = f"D:{q['id']}"
        path = AUDIO_OUT / f"{key}.pcm"
        if key not in store or not path.exists():
            messages = [
                {"role": "system", "content": SPOKEN},
                {
                    "role": "user",
                    "content": f"<资料>\n{rec['context']}\n</资料>\n\n<问题>{rec['transcript']}</问题>",
                },
            ]
            out = omni_speak(messages)
            AUDIO_OUT.mkdir(parents=True, exist_ok=True)
            path.write_bytes(out["pcm"])
            pcm16 = resample(out["pcm"], OMNI_OUTPUT_RATE)
            store[key] = {
                "model": SPEAKING_OMNI_MODEL,
                "text": out["text"],
                "usage": out["usage"],
                "first_audio": round(out["first_audio"], 3),
                "seconds": round(out["seconds"], 3),
                "audio_seconds": round(duration(pcm16), 3),
                "heard_back": asr_streaming(pcm16)[0],
            }
            save_store(store)
        d = store[key]
        save_wav(f"omni_{q['id']}", path.read_bytes(), OMNI_OUTPUT_RATE)
        audio_tokens = ((d["usage"] or {}).get("completion_tokens_details") or {}).get(
            "audio_tokens"
        )
        print(
            f"| {q['id']} | {d['first_audio']:.2f} | {d['seconds']:.2f} | {d['audio_seconds']:.1f} | {audio_tokens} | "
            f"{sum(facts_present(q, d['text']))}/{len(q['answer'])} / {sum(facts_present(q, d['heard_back']))}/{len(q['answer'])} |"
        )
    for q in questions:
        text = store[f"D:{q['id']}"]["text"]
        print(f"- {q['id']}: {text[:200]!r}")


if __name__ == "__main__":
    store = load_store()
    ensure_quota(
        {TTS_MODEL: 3500, GEN_MODEL: 30_000, SPEAKING_OMNI_MODEL: 10_000}, margin=1.3
    )
    questions = [q for q in load_questions() if q["id"] in QUESTION_IDS]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "11c_voice_qa.md"
    retriever = Retriever()
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n# RUN: {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(
            f"- TTS {TTS_MODEL}; ASR qwen-audio-3.1-asr-flash-streaming; generation {GEN_MODEL} (thinking off); single timing run"
        )
        part_a(store)
        part_b_c(store, questions, retriever)
        part_d(store, questions)
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. 用户说完话到听见第一个字, 时间都花在哪几段? 哪一段最值得优化?
2. 为什么第 10 周的回答不能直接拿去 TTS? 口语版 prompt 改了哪些东西?
3. "按句流式"能省多少时间? 它有什么副作用?
4. 全模态模型直接输出语音, 省掉了哪一步? 为什么 RAG 场景里 ASR 这一步还省不掉?
5. 把回答的语音再用 ASR 转回文字检查关键事实, 这一步在测什么? 如果文字里有、语音里没有, 可能是哪里出了问题?
"""
