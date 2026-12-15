# ChangeWitness

**Change impact analysis you can check.** For a pull request or a question about a Python code base, ChangeWitness
says which functions are affected, who calls them, which tests run them and how risky the change is — and every
claim carries evidence (`file:line`, a doc section) that the server verifies, with a confidence level.
When the evidence is not there it says "needs verification" instead of guessing.

Two ways to use it:

- **GitHub Action** — a deterministic impact report on every pull request. No model, no API key, nothing to install.
- **Web app + API** — an agent answers questions about the code base and its docs, with an evidence table,
  approval for side effects, streaming progress and a test-backed evaluation.

> Status: built as a portfolio project; the numbers below are from its own evaluation runs. Python repositories only.

## The pull request report

```yaml
# .github/workflows/changewitness.yml in your repository
on: pull_request
permissions: { contents: read, pull-requests: write }
jobs:
  impact:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with: { fetch-depth: 0 }
      - uses: python-qiang/changewitness@main
        with:
          package: yourpackage          # the directory of your Python package
```

The comment lists the changed functions, their confirmed callers (static analysis can prove the call) and inferred
ones (matched by name), the tests, a risk level with reasons and a review checklist; later pushes update the same comment.

**Tests from coverage, not guesses.** Give the action a coverage file recorded with one context per test
(`[run] dynamic_context = test_function`) and it lists the tests that really executed the changed code — and which
changes no test runs. In a mutation experiment on httpx (20 functions, a `raise` injected into each), running only
the listed tests caught 20/20 bugs with exactly the same failures as the full suite, in a median 0.9 s instead of 10.8 s.
Without coverage it falls back to call-graph paths and says so: measured against coverage, that list is 71-84% right but
finds only 12-33% of the tests, so it never claims "untested".

## The web app

`docker compose up` starts the API (FastAPI, the agent, SQLite) and the web app (Next.js). Users sign in; the browser
only holds an httpOnly session cookie. Ask "what does changing `Client.send` affect?" and watch the agent's steps
stream in, read the answer with its evidence table (each `file:line` checked on the server and linked to the source),
upload a diff, approve or reject side effects, give 👍/👎 feedback.

```bash
cp .env.example .env              # pick a model: any OpenAI-compatible endpoint (or a local Ollama)
docker compose up -d --build
docker compose exec api python -m codebase_intel.main add-user alice
open http://127.0.0.1:3000
```

## Numbers

| | |
|---|---|
| Product evaluation (121 questions: impact analysis, docs Q&A, dynamic calls, non-existent symbols, regressions) | test split pass@1 98% [95%, 100%], all 3 runs right 95% (SCNet-Max) |
| Tool design vs prompt on an unseen repository (starlette, 2-hop impact) | impact tool returning definition locations 8/8, prompt-only 2/8 |
| Latency (deployed with compose, real model) | first progress event ~35 ms; impact answer ~9 s, docs answer ~27 s; 95% of the time is model calls |
| Cost | ~¥0.037 per task without prompt-cache discount (measured cache hits cover 80-99% of input) |

## Layout

| Path | What |
|---|---|
| `codebase-intel/` | backend: `domain/` (call graph, diff mapping, PR report), `agent/`, `runtime/` (tasks, harness, OTel), `api/`; `evals/`; `tests/` |
| `web/` | Next.js app: BFF, login, CSP, task timeline, evidence report |
| `action.yml` | the GitHub Action |
| `compose.yaml`, `.env.example` | single-machine deployment |

## License

MIT
