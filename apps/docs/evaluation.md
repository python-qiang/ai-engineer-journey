# Evaluation

## The evaluation set

`backend/evals/data/product_eval.json` — 121 questions on httpx 0.29.0, split dev / test:

| Kind | Count | Graded on |
|---|---|---|
| Impact analysis (1, 2, 3 hops, unions) | 33 | every affected method named **and** located at its definition line; no invented symbols or locations |
| Docs Q&A (incl. questions the docs cannot answer) | 56 | the fact from the docs; refusing when the docs do not say |
| Dynamic calls | 10 | finds the call and marks it as inferred / unverifiable |
| Non-existent symbols | 10 | says the symbol does not exist (two of them existed in older httpx versions) |
| Regression tasks | 12 | multi-step impact questions taken from earlier failures |

Graders are code (`backend/evals/graders.py`), checked against the call graph and source files. Records of every run
are stored in `backend/evals/results/`; `python -m evals.run` re-reports from them without calling a model, and
`evals/test_gate.py` is the CI gate.

```bash
cd backend
python -m evals.run --version v2 --split dev --reps 3            # report from stored runs
python -m evals.run --version v2 --split test --reps 3 --run     # fill in missing runs (calls the model)
python -m evals.run --version v2 --split test --reps 1 --baseline v1
```

## Results (test split, held out until the version was fixed)

SCNet-Max, 60 questions × 3 runs:

| Kind | pass@1 | 95% CI | all 3 right |
|---|---|---|---|
| Docs Q&A (answerable / unanswerable) | 97% / 100% | [92%, 100%] | 96% / 100% |
| Dynamic calls | 93% | [80%, 100%] | 80% |
| Impact 1 / 2 / 3 hops / unions | 100% / 94% / 100% / 100% | | 100% / 83% / 100% / 100% |
| Non-existent symbols | 100% | | 100% |
| Regression | 100% | | 100% |
| **All** | **98%** | **[95%, 100%]** | **95%** |

Paired against the previous version (v1): +8 points [+0, +18]. A second model family (DeepSeek V4.1 Flash) on the 16
impact questions: v2 16/16, v1 15/16, v2 using 38% fewer tokens.

## The PR report's test list

Ground truth: each repository's own test suite run under coverage with one context per test
(httpx: 1411 passed, 530 test functions; starlette: 1414 passed, 603 test functions). A test "covers" a function when
it executed a line of its body.

| Source of the list | Repository | Precision | Recall |
|---|---|---|---|
| Call graph, confirmed edges | httpx (held-out half) | 0.72 | 0.32 |
| Call graph, confirmed edges | starlette (not used while designing) | 0.88 | 0.11 |
| Call graph, + inferred edges | httpx / starlette | 0.35 / 0.45 | 0.62 / 0.28 |
| Coverage data | both | exact by construction | |

Mutation check on httpx (20 functions, `raise` inserted at the top of each):

| Tests run | Bugs caught | Time when nothing breaks |
|---|---|---|
| Listed from coverage | 20/20, same failures as the full suite | median 0.9 s |
| Listed from the call graph | 10/20 (10 functions had no static path) | |
| Full suite | 20/20 | 10.8 s |

## Caveats

- The evaluation set is built on one public repository whose docs and code the models may have seen in training;
  closed-book baselines were measured while building it, and the impact questions depend on static analysis the model
  cannot recall.
- Single-run comparisons have wide intervals (about ±9 points on 60 questions); differences below ~10 points need
  repeated runs.
- The mutation is the easiest kind of bug to catch; subtler logic errors depend on the tests' assertions.
