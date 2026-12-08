import os

# API host is workspace-specific (contains your workspace ID).
# Set API_HOST in .env.dev, e.g.
#   https://llm-xxxxxx.cn-beijing.maas.aliyuncs.com
# The legacy public host (dashscope.aliyuncs.com) is being deprecated by Alibaba.
_api_host = os.environ.get("API_HOST", "")

beijing_openai_base_http_api_url = f"{_api_host}/compatible-mode/v1/chat/completions"
beijing_openai_embedding_http_api_url = f"{_api_host}/compatible-mode/v1/embeddings"
ollama_base_url = "http://localhost:11434/v1/chat/completions"
ollama_embedding_url = "http://localhost:11434/v1/embeddings"

# --- Model names (read from env, change in .env.dev without touching code) ---
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "qwen3.7-plus")
DEFAULT_EMBEDDING_MODEL = os.environ.get(
    "DEFAULT_EMBEDDING_MODEL", "qwen3.7-text-embedding-flash"
)
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "qwen3:4b")
LOCAL_WEAK_MODEL = os.environ.get("LOCAL_WEAK_MODEL", "qwen2.5:1.5b")
LOCAL_EMBEDDING_MODEL = os.environ.get("LOCAL_EMBEDDING_MODEL", "embeddinggemma-2:270m")
# Generation model for the week 8 RAG pipeline. The week 8 results in the notes were produced with qwen-plus;
# the default is now qwen4-max because it still has free quota (2026-12-08). Override with RAG_MODEL in .env.dev.
RAG_MODEL = os.environ.get("RAG_MODEL", "qwen4-max")
