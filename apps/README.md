# ChangeWitness

[![CI](https://github.com/python-qiang/changewitness/actions/workflows/ci.yml/badge.svg)](https://github.com/python-qiang/changewitness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Change impact analysis you can check.** Ask what a change to a Python code base affects — or open a pull request —
and ChangeWitness answers with the changed functions, their callers, the tests that run them and a risk level.
Every claim carries evidence (`file:line` or a doc section) that the server verifies, and a confidence level.
When the evidence is missing it says *needs verification* instead of guessing.

[中文说明](README.zh-CN.md) · [Architecture decisions](docs/architecture.md) · [Evaluation](docs/evaluation.md) · [Security](SECURITY.md)

![Sign in, ask what changing Client.send affects, watch the agent's steps, read the verified evidence, open the source, upload a diff](docs/demo.gif)

<sub>Recorded with a real model (DeepSeek V4.1 Flash) on the compose deployment; the UI is in Chinese.</sub>

## Why

Coding agents can already answer "what does changing this break?". The answer usually *looks* right; checking it
means opening a dozen files. ChangeWitness is built around checkability:

- **Evidence, verified.** The answer ends with an evidence table; the server looks up every `file:line` and marks it
  as a definition, a line inside code, a doc section or missing. A confident row that does not check out is highlighted.
- **Three kinds of call edges.** *Confirmed* (static analysis proves the call), *inferred* (matched by name, receiver
  type unknown), *unresolved* (callbacks, dependency injection). Only confirmed edges count as "affected".
- **Tests from coverage, not guesses.** With per-test coverage data the report lists the tests that really executed
  the changed code — and which changes no test runs.
- **Measured.** A 121-question evaluation set with code graders, repeated runs, confidence intervals and a CI gate.

## Two ways to use it

### 1. GitHub Action: a report on every pull request

Deterministic: no model, no API key, nothing to install (standard-library Python on the runner).

```yaml
# .github/workflows/changewitness.yml
on: pull_request
permissions: { contents: read, pull-requests: write }
jobs:
  impact:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with: { fetch-depth: 0 }
      # optional, recommended: run your tests with one coverage context per test
      # ([run] dynamic_context = test_function), then pass coverage-data below
      - uses: python-qiang/changewitness@main
        with:
          package: yourpackage            # your package directory
          # coverage-data: .coverage
```

The comment shows the changed functions (public API or not, signature changed or not), confirmed callers with hop
counts, inferred callers, the tests, a risk level with its reasons, a review checklist and a `pytest` command that
runs only the relevant tests. Later pushes update the same comment. Pull requests from forks get a read-only token;
the report then goes to the job summary. A live example: [pull request #1](https://github.com/python-qiang/changewitness/pull/1).

<img src="docs/images/pr-comment.png" alt="The impact report comment on a pull request" width="640">

**How good is the test list?** In a mutation experiment on httpx — 20 functions, a `raise` injected into each — running
only the tests listed from coverage caught **20/20** bugs with exactly the same failures as the full suite, in a median
**0.9 s instead of 10.8 s**. Without coverage the action falls back to call-graph paths and says so: measured against
real coverage that list is 71-84% right but finds only 12-33% of the tests, so it never claims "untested".

### 2. Web app and API: ask the agent

```bash
cp .env.example .env              # choose a model: any OpenAI-compatible endpoint, or a local Ollama
docker compose up -d --build
docker compose exec api python -m changewitness.main add-user alice    # asks for a password
open http://127.0.0.1:3000
```

Sign in, pick a repository (httpx is built in; import any public GitHub repository at a fixed ref), and ask
*"What does changing `Client.send` affect?"*. The agent's steps stream in; the answer arrives with its evidence table,
each `file:line` linked to the source. Upload a diff for an impact analysis, approve or reject side effects
(a demo "post a review comment" action, stored locally), stop or regenerate a task, give feedback. The same tools are exposed over MCP for
Claude Code, Kiro and other agents.

You bring the model: the deployment holds the key on the server; browser users never see or choose one.

<img src="docs/images/evidence-report.png" alt="An answer with its evidence table; every file:line is checked on the server" width="640">

## Numbers

| What | Result |
|---|---|
| Product evaluation, held-out test split (60 questions × 3 runs, SCNet-Max) | pass@1 **98%** [95%, 100%]; all three runs right 95% |
| Tool design vs prompt, unseen repository (starlette, 2-hop impact) | impact tool returning definition locations **8/8**, prompt-only 2/8 |
| Second model (DeepSeek V4.1 Flash, test impact questions) | 16/16, 38% fewer tokens than the previous version |
| Latency, real model, deployed with compose | first progress event ~35 ms; impact answer ~9 s, docs answer ~27 s; 95% of the time is model calls |
| Cost | ~¥0.037 per task before prompt-cache discounts (cache hits measured at 80-99% of input) |
| Crash recovery (`kill -9` the API mid-task, 5 runs) | 5/5 tasks resumed from checkpoints; clients reconnected with 0 lost and 0 duplicated events |

Details, methods and caveats: [docs/evaluation.md](docs/evaluation.md).

## Layout

| Path | What |
|---|---|
| `backend/changewitness/domain/` | call graph (`ast`), diff → functions, test mapping, the PR report — no model |
| `backend/changewitness/agent/` | model clients, the code tools, the ReAct graph |
| `backend/changewitness/runtime/` | task service: checkpoints, resume, cancel, approvals, budgets, OpenTelemetry |
| `backend/changewitness/api/` | FastAPI (SSE task events, REST commands), auth, MCP |
| `backend/evals/`, `backend/tests/` | evaluation set, graders, stored runs, CI gate; pytest suite (no model calls) |
| `web/` | Next.js: backend-for-frontend, login, CSP, task timeline, evidence report |
| `action.yml` | the GitHub Action |
| `compose.yaml`, `.env.example` | single-machine deployment |

## Limitations

- Python only, one package per repository, static call graph (dynamic dispatch is reported as unresolved, not followed).
- Single replica: tasks, sessions and rate limits live in SQLite and process memory.
- Your code and questions go to the model endpoint you configure (use a local model if that is not acceptable).
  The GitHub Action sends nothing anywhere.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). License: [MIT](LICENSE).
