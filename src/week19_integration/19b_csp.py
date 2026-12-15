"""
19b CSP 与安全响应头: 实验脚本(任务说明见 19b_csp.md), 不调用模型

    cd src && python week19_integration/19b_csp.py

用 18d 的 12 种渲染攻击(同一份回答, 同一个"攻击者"服务器), 在加了 CSP 的生产构建上再跑一遍 4 个渲染配置:
本项目的两个安全配置 + 两个库的默认配置(18d 里默认配置会加载外部图片, 把数据发给攻击者)。
看三件事: 攻击者收到几次请求、浏览器报了哪些 CSP 违规、和 18d(没有 CSP)比有没有变化。
"""

import importlib
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "week18_frontend"))

from stack import ROOT, Stack, browser, build_web

r18d = importlib.import_module("18d_rendering")
RESULTS = ROOT / "devenv_temp" / "test_results" / "week19"
BEFORE = ROOT / "devenv_temp" / "test_results" / "week18" / "18d_attacks.json"
ENGINES = r18d.ENGINES + r18d.CONTROLS


def main():
    build_web()
    server = ThreadingHTTPServer(("127.0.0.1", r18d.EXFIL_PORT), r18d.Exfil)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    before = json.loads(BEFORE.read_text())["attacks"]
    out = {}
    try:
        answer = r18d.write("attacks", r18d.attack_answer())
        with Stack(
            "19b", FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.002, FAKE_ANSWER_FILE=answer
        ) as s:
            for engine in ENGINES:
                r18d.Exfil.hits = []
                task = s.submit()
                r = browser(
                    "render",
                    {"url": f"{s.web}/tasks/{task}?md={engine}", "scenario": "attacks"},
                )
                out[engine] = r | {"exfil_hits": sorted(set(r18d.Exfil.hits))}
    finally:
        server.shutdown()
    print(f"{'engine':24} {'18d hits':>8} {'19b hits':>8}  imgs  pwned  CSP blocked")
    for engine, r in out.items():
        blocked = sorted({(v["directive"], v["blocked"]) for v in r["csp"]})
        print(
            f"{engine:24} {len(before[engine]['exfil_hits']):>8} {len(r['exfil_hits']):>8}"
            f"  {r['imgs']:>4}  {r['pwned']!s:5}  {blocked}"
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "19b_attacks.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    main()
