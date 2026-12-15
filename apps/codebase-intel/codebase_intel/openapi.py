"""Write the API contract (OpenAPI JSON) the frontend generates its TypeScript types from.

    python -m codebase_intel.openapi            -> apps/codebase-intel/openapi.json

Built from the scripted-model app: same routes and models as the real one, no keys or model needed.
tests/test_openapi.py fails when the committed file is out of date.
"""

import json
import os
import tempfile

from .config import APP_ROOT

OUT = APP_ROOT / "openapi.json"


def render() -> str:
    with tempfile.TemporaryDirectory() as data:
        os.environ["SERVICE_DATA_DIR"] = data
        from .testing import fake_app

        app = fake_app()
        text = json.dumps(app.openapi(), ensure_ascii=False, indent=1, sort_keys=True)
        app.state.tasks.executor.shutdown(wait=True)
        app.state.repos.executor.shutdown(wait=True)
    return text + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8")
    print(f"wrote {OUT}")
