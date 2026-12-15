"""
export_coverage.py - turn a coverage.py data file with per-test contexts into the small JSON the PR report reads

Run it in the project's own test environment (it needs only `coverage`, nothing else from this package):

    coverage run --context=... -m pytest      # with  [run] dynamic_context = test_function  in the coverage config
    python export_coverage.py .coverage <repository root> coverage-by-test.json

Output: {path relative to the repository root: {line: [test, ...]}}, only lines some test executed; lines run
outside any test (module import) are dropped. `coverage json --show-contexts` holds the same facts but was
560 MB for httpx's suite; this is about 9 MB.
"""

import json
import sys
from pathlib import Path


def export(data_file: str, root: str) -> dict:
    from coverage import CoverageData

    data = CoverageData(basename=data_file)
    data.read()
    base = Path(root).resolve()
    out = {}
    for path in data.measured_files():
        try:
            rel = str(Path(path).resolve().relative_to(base))
        except ValueError:
            continue  # a file outside the repository (an installed dependency)
        rows = {}
        for line, contexts in data.contexts_by_lineno(path).items():
            tests = sorted(c for c in contexts if c)
            if tests:
                rows[str(line)] = tests
        if rows:
            out[rel] = rows
    return out


if __name__ == "__main__":
    result = export(sys.argv[1], sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(result))
    tests = {t for f in result.values() for ts in f.values() for t in ts}
    print(f"{len(result)} files, {len(tests)} tests")
