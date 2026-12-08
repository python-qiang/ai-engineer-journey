"""Pre-compute image notes (cache only, no writes to Yuque) for docs under the given root folders."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from localize import IMAGE_RE, docs_under, image_note  # noqa: E402
from yuque import Yuque  # noqa: E402

if __name__ == "__main__":
    yq = Yuque(68612956)
    urls = []
    for node in docs_under(yq, sys.argv[1:]):
        urls += IMAGE_RE.findall(yq.doc_markdown(node["doc_id"]))
    print(f"{len(urls)} images")
    done = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(lambda u: image_note(u), urls):
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(urls)}", flush=True)
    print("done")
