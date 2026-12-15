# Contributing

## Backend

Python 3.13.

```bash
cd backend
pip install -r deploy/requirements.txt -r deploy/requirements-dev.txt
python -m pytest -q                      # no model calls; clones httpx 0.29.0 on first run
SERVICE_AUTH=off uvicorn changewitness.testing:fake_app --factory --port 8017   # the whole service on a scripted model
```

The scripted model (`changewitness/testing.py`) plays fixed tool-call scripts, so the API, task runtime, approvals
and the web app can be developed and tested without a model or a key. Changing an API model? Regenerate the contract:
`python -m changewitness.openapi`, then `npm run gen:api` in `web/`.

The deterministic parts — `changewitness/domain/` and the PR report — use only the standard library; keep it that way
so the GitHub Action needs no installation.

## Web

Node 22.

```bash
cd web
npm ci
npm run typecheck && npm test
npm run build && npm run e2e             # Playwright against a real backend process on the scripted model
```

## Evaluation

Changes to prompts, tools or the call graph can move the evaluation numbers. Run the dev split first
(`python -m evals.run --split dev --run`); the test split is for confirming a version, not for tuning.
If a grader is wrong, fix it, re-grade every stored run and say so in the change.
