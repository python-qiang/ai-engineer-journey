# codebase-intel

AI codebase intelligence and change impact copilot. Ask about a Python repository ("if I change
`Client.send`, what is affected?") and get an answer that ends in an evidence table: every claim with a
`file:line` or doc path and a confidence level (confirmed / inferred / needs verification). Evidence comes from
tools (docs search, definitions, source, a static call graph), not from the model's memory.

Built and evaluated week by week in the learning repository (weeks 4-17); this directory is the product
extracted from it. Nothing here imports the learning code.

## Layout

| Path | What |
|---|---|
| `codebase_intel/domain/` | No LLM: call graph (`ast`), Markdown parsing and chunking, the built-in httpx corpus, the answer / evidence model |
| `codebase_intel/agent/` | Model factory and providers, embeddings + cache, LLM listwise rerank, the code tools, the ReAct graph, product prompts (v1 / v2) |
| `codebase_intel/runtime/` | Task runtime (state machine, event log, checkpoint resume, cancel, budget), repository import and indexing, the approval-gated comment tool |
| `codebase_intel/api/` | FastAPI (REST + SSE + WebSocket, problem details), API keys / rate and usage limits / stream tokens, the MCP surface |
| `codebase_intel/main.py` | Composition root: which model, which product version |
| `codebase_intel/testing.py` | The whole service on a scripted model (tests, frontend development) |
| `evals/` | Eval set (121 questions), deterministic graders, runner, stored records, the CI gate |
| `tests/` | API contract, repository import attacks, SSE tasks, approval, security, process lifecycle, MCP |
| `deploy/` | Dockerfile and the pinned requirements generator |

## Run

Python 3.13; dependencies from `deploy/requirements.txt`. From this directory:

```bash
# real model (PRODUCT_MODEL, default scnet/SCNet-Max; needs that platform's API key and BEIJING_API_KEY for embeddings)
python -m codebase_intel.main issue-key alice          # an API key for scripts / MCP clients, printed once
python -m codebase_intel.main add-user alice           # a web login (password read without echo)
uvicorn codebase_intel.main:app --host 127.0.0.1 --port 8017

# scripted model, no keys needed
SERVICE_AUTH=off uvicorn codebase_intel.testing:fake_app --factory --port 8017
```

Paths: `CODEBASE_INTEL_CACHE_DIR` (embeddings, rankings), `CODEBASE_INTEL_REPOS_DIR` (cloned repositories),
`SERVICE_DATA_DIR` (keys, tasks, checkpoints); defaults are `.cache/`, `.repos/`, `.data/` here.

Models (19c) are configuration only; see `../.env.example` for the full list:

| Variable | Meaning |
|---|---|
| `PRODUCT_MODEL` | `openai/<name>` for any OpenAI-compatible server (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, optional `OPENAI_EXTRA_BODY`); presets `ark/...`, `scnet/...`, a bare Bailian name, or `name:tag` for a local Ollama |
| `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `DEFAULT_EMBEDDING_MODEL` | docs search vectors; without a base URL, Bailian (`API_HOST`, `BEIJING_API_KEY`) |
| `RERANK_MODEL` | the LLM that reranks docs search candidates |

To run both services with Docker, see `../compose.yaml`.

## Test and evaluate

```bash
python -m pytest -q                                     # no model calls
python -m evals.run --version v2 --baseline v1          # report from the stored records
python -m evals.run --version v2 --run                  # run missing records first (spends tokens)
```

Shipped version v2, dev split, SCNet-Max, 3 runs per question: pass@1 97% (v1: 86%); the regression suite passes
every run. The 121 questions resolve differences of about 10 points.
