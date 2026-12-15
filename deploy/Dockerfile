# Codebase Intelligence API (week 17 17f). Build from the repository root:
#   docker build -f deploy/Dockerfile -t codebase-intel:17f .
# Run (secrets come from an env file at run time, never from the image):
#   docker run --init --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
#     -p 127.0.0.1:8017:8017 --env-file .env.dev \
#     -v "$PWD/devenv_temp/service-docker:/app/devenv_temp/service" \
#     -v "$PWD/devenv_temp/references/repos:/app/devenv_temp/references/repos" \
#     -v "$PWD/.cache:/app/.cache" codebase-intel:17f
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# git: POST /v1/repos clones GitHub repositories
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# dependencies first: this layer is reused while only the code changes
COPY deploy/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

RUN useradd --uid 10001 --create-home app \
    && mkdir -p /app/devenv_temp/service /app/devenv_temp/references/repos /app/.cache \
    && chown -R app /app/devenv_temp /app/.cache
COPY src/ /app/src/

USER app
WORKDIR /app/src
ENV PYTHONPATH=/app/src SERVICE_DATA_DIR=/app/devenv_temp/service HOME=/tmp
EXPOSE 8017
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8017/health', timeout=2)"
# exec form: uvicorn is PID 1's child under --init and gets SIGTERM directly (graceful shutdown)
CMD ["uvicorn", "week17_backend.service.main:app", "--host", "0.0.0.0", "--port", "8017", "--timeout-graceful-shutdown", "10"]
