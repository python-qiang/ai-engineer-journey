# Architecture decisions

Each decision below records what was chosen, what was measured, and what would change it. The experiments behind
the numbers were run while building the project; where a number came from a narrow setup, the setup is named.

```
browser ──► web (Next.js BFF: session cookie, CSP, route allowlist) ──► api (FastAPI)
                                                                         ├─ task service: queue, checkpoints, SSE events
                                                                         ├─ agent (ReAct graph) ──► model endpoint
                                                                         └─ code tools ──► call graph · docs index · repos
GitHub pull request ──► action.yml ──► changewitness.pr_report (deterministic, no model)
other agents ──► /mcp (same tools, read-only)
```

## 1. One agent, strong tools, deterministic checks

**Decision.** A single ReAct agent with code tools; correctness is pushed into the tools and into server-side checks,
not into more agents. Sub-agents are spawned only on demand for wide, independent sub-questions.

**Evidence.** On narrow impact questions a coordinator + researchers design used about 6× the tokens of one agent and
introduced errors when results were relayed (names rewritten, results dropped); adding a verifier cost 17-25× and
15 of 19 rejections were of drafts that were already right. On wide tasks (four independent change points) a fixed
fan-out failed when the splitter could not see the tools; dynamic delegation by the main agent matched the single agent.

**Would change if** tasks routinely need more context than one model call can hold, or a weaker model has to be used
where splitting helps it.

## 2. Tools over prompts

**Decision.** `get_impact` returns each affected method *with its definition location*, instead of a prompt asking the
model to look locations up.

**Evidence.** On the repository the prompt was tuned on (httpx) both versions score the same. On an unseen repository
(starlette, 2-hop impact) the tool version answered 8/8, the prompt version 2/8 (32/32 vs 23/32 over both repositories,
p≈0.004). It also needs fewer steps: impact answers take 2-3 model calls.

## 3. The PR report is deterministic

**Decision.** The pull request report (changed functions → callers → tests → risk → checklist) is computed by code.
The model explains it on request; it never produces the lists.

**Why.** It has to be reproducible, free to run on every push, and trustworthy enough to act on. A model can invent a
caller; the call graph cannot. Risk rules are written out (deleted function, public signature change, security-sensitive
code → high; public implementation change, ≥10 confirmed callers, no covering test → medium).

## 4. Tests from coverage; static paths only as a labelled fallback

**Evidence.** Against per-test coverage on httpx and starlette: the static "confirmed" test list is 71-88% precise but
finds 11-32% of the tests; 90%+ of functions it called "no test path" were in fact executed by tests. With coverage,
the listed tests caught 20/20 injected bugs with the same failures as the full suite (median 0.9 s vs 10.8 s).
So without coverage the report says "no test path found", never "untested".

Improving the call graph for test code (star re-exports, `client = httpx.Client()` locals) raised static recall from
0.5% to 33% on httpx. Those inferences apply to test code only: the package graph — and therefore the evaluated
impact answers — stayed edge-for-edge identical.

Inner functions are definitions of their own (found on PR #1: FastAPI routes are defined inside `create_app`, so every
helper a route used made `create_app` "affected"). A call by name to an inner function is confirmed; an inner function
that is only registered or passed on (a route, a callback) links to its outer function as *inferred*, so confirmed
impact stops at the route. On httpx this changed no 2-hop impact result and no stored evaluation score.

## 5. Tasks: 202 + server-sent events + REST commands

**Decision.** A question is a background task. The client gets `202`, follows `/events` (SSE, resumable with
`Last-Event-ID`) and sends commands (`/cancel`, `/decision`) as plain REST calls. WebSocket was built and compared.

**Evidence.** Both transports behaved the same in every test (approval, double clicks, cancel, 20 concurrent
approvals); SSE needs no extra protocol, works through the BFF, and reconnected with 0 lost / 0 duplicated events
after the server was killed.

## 6. Checkpointed runtime with idempotent side effects

**Decision.** Every agent step is checkpointed in SQLite; on start the service resumes tasks a crashed process left.
Side-effect tools carry an idempotency key (task + arguments) and stop for human approval.

**Evidence.** `kill -9` mid-task: 5/5 resumed and finished inside the compose deployment. Without idempotency keys a
resume re-ran the last tool: 8 questions created 16 tickets; with keys, 8. The last unsaved step is redone, so a resumed
task can repeat one model call — accepted. Stopping a task interrupts a streaming model call within 0.2-1.4 s.

## 7. Browser security: BFF, per-user sessions, CSP

- The browser talks only to the Next.js server (backend-for-frontend), which forwards an allowlist of routes.
- Login gives each user their own server-issued session token, stored in an httpOnly, SameSite=Lax, Secure cookie;
  the backend authenticates and rate-limits every request per user (a shared BFF key had let one user exhaust everyone's limit).
- Mutating requests must carry this site's `Origin`. Each page gets a fresh CSP nonce; `img-src 'self'` alone blocked
  every image-exfiltration attempt even with the Markdown renderer's safe settings turned off.

## 8. Single node, SQLite

**Decision.** One API process with SQLite (WAL) and in-memory rate limits; docker compose for deployment.

**Evidence.** 95% of task time is model calls; with 16 worker threads one process ran ~160 scripted tasks per minute.
The only bottleneck measured was the worker count (default 4 → ~51 tasks/min).

**Would change when** more than one replica is needed: tasks and events move to PostgreSQL, sessions and rate limits to
Redis, background work to separate workers.

## 9. Bring your own model

**Decision.** The product does not provide a model. The deployment configures an OpenAI-compatible endpoint
(`openai/<model>` + base URL + key; presets for a few providers; a local Ollama works), plus an embedding endpoint
and the reranking model. Thinking switches differ per provider and are not guessed (`OPENAI_EXTRA_BODY`).

## 10. Evaluation is a gate, and graders are tested too

121 questions (impact at 1/2/3 hops, docs Q&A including unanswerable ones, dynamic calls, non-existent symbols,
regression tasks), graded by code against the call graph and the docs. Runs are stored; CI checks the gate from stored
runs without calling a model. The graders were audited whenever outputs changed: twelve fixes in one week, almost all
of them "graded too strictly" — so every reported number was recomputed after each fix.

## 11. Observability

Each task has an event log (the UI timeline is built from it). With an OTLP endpoint configured, each run is also an
OpenTelemetry trace using the GenAI semantic conventions (`invoke_agent`, `chat <model>`, `execute_tool <tool>`, token
counts, tool arguments). In a fault-injection run the failing model call was the one red span. Spans are flushed on
shutdown; without that, the last task's trace was lost on SIGTERM.
