"""Where the product keeps files it did not ship with: caches, cloned repositories, service state.

Every path can be moved with an environment variable; the defaults live under the app directory so a fresh
checkout works on its own. In the learning monorepo .env.dev points the caches and the httpx clone at the
existing ones, so the extracted product reuses the same vectors and rankings (no API calls, identical results).
"""

import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]


def _path(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    return Path(value) if value else default


CACHE_DIR = _path("CODEBASE_INTEL_CACHE_DIR", APP_ROOT / ".cache")
REPOS_DIR = _path("CODEBASE_INTEL_REPOS_DIR", APP_ROOT / ".repos")
DATA_DIR = _path("SERVICE_DATA_DIR", APP_ROOT / ".data")
