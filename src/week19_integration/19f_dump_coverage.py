"""
19f: 把 coverage 的按测试记录(dynamic_context = test_function)导出成 JSON。用跑测试的那个环境执行(里面装了 coverage):

    devenv_temp/httpx-testenv/.venv/bin/python src/week19_integration/19f_dump_coverage.py <.coverage> <repo root> <out.json>

输出: {相对路径: {行号: [测试的限定名, ...]}}, 只含被至少一个测试执行过的行。空 context(导入模块时执行的行)不要。
"""

import json
import sys
from pathlib import Path

from coverage import CoverageData

data = CoverageData(basename=sys.argv[1])
data.read()
root = Path(sys.argv[2]).resolve()
out = {}
for path in data.measured_files():
    rel = str(Path(path).resolve().relative_to(root))
    by_line = data.contexts_by_lineno(path)
    rows = {line: sorted(c for c in ctx if c) for line, ctx in by_line.items()}
    rows = {line: tests for line, tests in rows.items() if tests}
    if rows:
        out[rel] = rows
Path(sys.argv[3]).write_text(json.dumps(out))
print(
    len(out),
    "files,",
    len({t for f in out.values() for ts in f.values() for t in ts}),
    "tests",
)
