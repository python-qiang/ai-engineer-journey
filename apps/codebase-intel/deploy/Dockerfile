# Codebase Intelligence API. Build from apps/codebase-intel:
#   docker build -f deploy/Dockerfile -t codebase-intel .
# Run (secrets come from an env file at run time, never from the image):
#   docker run --init --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
#     -p 127.0.0.1:8017:8017 --env-file <env file> \
#     -v "<state dir>:/app/.data" -v "<repos dir>:/app/.repos" -v "<cache dir>:/app/.cache" codebase-intel
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# git: POST /v1/repos clones GitHub repositories
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# dependencies first: this layer is reused while only the code changes
COPY deploy/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

RUN useradd --uid 10001 --create-home app \
    && mkdir -p /app/.data /app/.repos /app/.cache \
    && chown -R app /app/.data /app/.repos /app/.cache
COPY codebase_intel/ /app/codebase_intel/

USER app
WORKDIR /app
# --env-file overrides ENV: pass only the API keys, not an env file that sets CODEBASE_INTEL_* / SERVICE_DATA_DIR
ENV PYTHONPATH=/app SERVICE_DATA_DIR=/app/.data CODEBASE_INTEL_REPOS_DIR=/app/.repos \
    CODEBASE_INTEL_CACHE_DIR=/app/.cache HOME=/tmp
EXPOSE 8017
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8017/health', timeout=2)"
# exec form: uvicorn is PID 1's child under --init and gets SIGTERM directly (graceful shutdown)
CMD ["uvicorn", "codebase_intel.main:app", "--host", "0.0.0.0", "--port", "8017", "--timeout-graceful-shutdown", "10"]
