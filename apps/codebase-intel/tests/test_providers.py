"""19c: model and embedding endpoints are configuration, not code."""

import httpx
from codebase_intel.agent import embeddings
from codebase_intel.agent.models import chat_model
from codebase_intel.agent.providers import PROVIDERS, split, thinking_body
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


def test_generic_openai_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    provider, model_id = split("openai/qwen3:4b")
    assert provider.name == "openai" and model_id == "qwen3:4b"
    model = chat_model("openai/qwen3:4b")
    assert isinstance(model, ChatOpenAI), "a ':' after a provider prefix is not Ollama"
    assert isinstance(chat_model("qwen3:4b"), ChatOllama)
    assert thinking_body(PROVIDERS["openai"], True) == {}, "no dialect guessed"
    monkeypatch.setenv("OPENAI_EXTRA_BODY", '{"think": false}')
    assert thinking_body(PROVIDERS["openai"], False) == {"think": False}


class Captured:
    def __init__(self):
        self.calls = []

    def __call__(self, url, headers, json, timeout):
        self.calls.append((url, headers["Authorization"], json))
        data = [
            {"index": i, "embedding": [1.0, 0.0]} for i in range(len(json["input"]))
        ]
        return httpx.Response(200, json={"data": data})


def test_embedding_endpoint_is_configurable(monkeypatch):
    fake = Captured()
    monkeypatch.setattr(embeddings.httpx, "post", fake)
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("EMBEDDING_API_KEY", "local")
    assert embeddings.embed(["a", "b"], model="nomic-embed-text") == [[1.0, 0.0]] * 2
    url, auth, body = fake.calls[-1]
    assert url == "http://localhost:11434/v1/embeddings" and auth == "Bearer local"
    assert body == {"model": "nomic-embed-text", "input": ["a", "b"]}

    monkeypatch.delenv("EMBEDDING_BASE_URL")
    monkeypatch.setenv("API_HOST", "https://bailian.example")
    monkeypatch.setenv("BEIJING_API_KEY", "bl")
    embeddings.embed(["a"], model="text-embedding-v4")
    assert fake.calls[-1][0] == "https://bailian.example/compatible-mode/v1/embeddings"
