# RepoGraph: GraphRAG over a Python GitHub repository

[![ci](https://github.com/Atharvaj146/RepoRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Atharvaj146/RepoRAG/actions/workflows/ci.yml)
**Live demo: https://reporag-aj.streamlit.app/**

Paste a public GitHub URL. RepoGraph builds a **code knowledge graph** of the repo with Python's `ast`
(files, classes, functions; `CONTAINS` / `IMPORTS` / `CALLS` / `INHERITS` edges), embeds every symbol, and
answers questions like *"who calls X?"*, *"what breaks if I change Y?"* and *"how does a request get from A to
B?"* with **citations to the exact line** and the **subgraph** it used. Indexing makes zero LLM calls; each
answer is one call to a free OpenRouter model, cached on disk.

## Results

<!-- RESULTS:START -->
> **Finding:** on relationship questions (callers / impact / flow), Recall@5 goes from **35%** with vector-only RAG to **78%** with the code graph + router. On open-ended *explain* questions the graph hurts (41% → 29%).

Run [`results/2026-12-11-v1/`](results/2026-12-11-v1/) · code commit `04ddaee` · 36 hand-checked questions over 2 pinned repos (`psf/requests`, `pallets/click`) · 24 are relationship questions (callers / impact / flow).

**Retrieval: share of the gold symbols found in the top-k results** (zero LLM calls; deterministic)

| Mode | Recall@5 all | Recall@10 all | **Recall@5 relationship** | Recall@10 relationship | R@5 lookup | R@5 callers | R@5 impact | R@5 flow | R@5 explain | median retrieval |
|---|---|---|---|---|---|---|---|---|---|---|
| A · vector only | 47% | 61% | **35%** | 52% | 100% | 16% | 28% | 61% | 41% | 5 ms |
| B · hybrid (vector + BM25) | 48% | 65% | **43%** | 65% | 83% | 32% | 37% | 61% | 34% | 6 ms |
| C · hybrid + graph expansion | 61% | 79% | **59%** | 83% | 100% | 63% | 37% | 76% | 29% | 6 ms |
| D · C + router (full system) | 74% | 87% | **78%** | 94% | 100% | 85% | 70% | 80% | 29% | 7 ms |

Router accuracy (mode D strategy = question type): **86%** (5 misrouted: rq-f2: flow -> explain, rq-l3: lookup -> explain, rq-e2: explain -> callers, ck-f1: flow -> lookup, ck-e3: explain -> lookup).

**Answer correctness: LLM judge, 0 / 1 / 2 against the hand-checked reference** (10/36 questions; blind, order shuffled; same free model family judges)

| Mode | mean score all | fully correct (2) all | **mean score relationship** | lookup | callers | impact | flow | explain | median answer latency |
|---|---|---|---|---|---|---|---|---|---|
| A · vector only | 1.00 | 30% | **1.00** | – | 0.50 | 1.25 | 1.50 | – | 11 s |
| D · C + router (full system) | 1.90 | 90% | **1.90** | – | 2.00 | 1.75 | 2.00 | – | 17 s |

⚠️ **Partial run:** only 10 of 36 questions judged so far (rq-c1, rq-c2, rq-c3, rq-c4, rq-i1, rq-i2, rq-i3, rq-i4, rq-f1, rq-f2); the free tier allows ~50 LLM calls/day and the run resumes daily. These are not yet representative of all question types.
<!-- RESULTS:END -->

Every number above is produced by `python -m eval.report` from the files in `results/`; nothing is typed by hand.

## Architecture

```mermaid
flowchart LR
    U[GitHub URL] --> Z[codeload zip<br/>commit SHA pinned]
    Z --> P[ast parser]
    P --> G[(code graph<br/>networkx)]
    P --> E[fastembed<br/>bge-small, numpy]
    P --> K[BM25 over<br/>split identifiers]
    Q[question] --> R{rule router}
    E --> H[hybrid search<br/>RRF]
    K --> H
    Q --> S[symbol match]
    H --> X[seeds]
    S --> X
    R -->|lookup / callers / impact / flow / explain / overview| T[graph traversal<br/>on seeds]
    X --> T
    G --> T
    T --> C[numbered context<br/>+ graph facts, token budget]
    C --> L[1 LLM call<br/>free OpenRouter model, cached]
    L --> A[answer with path:line citations<br/>+ interactive subgraph]
```

| Stage | What happens |
|---|---|
| Ingest | Zip from `codeload.github.com` (no git), commit SHA resolved via git smart-HTTP, ≤300 non-test `.py` files, read in memory and never executed |
| Graph | One node per file / class / function / method with path, lines, signature, docstring, code. `CALLS` resolution handles imports and re-exports, `self`/`cls` via the MRO, `super()`, module aliases, and nested functions; `obj.m()` with an unknown receiver links to the single repo method named `m`, or to each of 2–4 candidates marked **guessed** |
| Index | One chunk per symbol. `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) in a numpy matrix, plus BM25 over identifiers split on `snake_case` / `CamelCase`, fused with reciprocal rank fusion |
| Retrieval | Modes **A** vector only · **B** hybrid · **C** hybrid + exact symbol match + 1-hop graph expansion · **D** C + router: `lookup` (definition + container), `callers` (reverse CALLS, 2 hops), `impact` (reverse CALLS, 3 hops, + subclasses / overrides / importers), `flow` (shortest CALLS path between two symbols, guessed edges cost more), `explain` (= C), `overview` (README + central modules) |
| Answer | Numbered context (~6k tokens) plus "graph facts" from static analysis. The model must cite `[n] path:line` and say *"Not found in this repo."* when the context doesn't support an answer |
| UI | Streamlit chat; citations link to GitHub at the exact line; pyvis subgraph (target in red, guessed calls dashed) |

## Evaluation method

- **Repos:** `psf/requests` @ `76dfda3` and `pallets/click` @ `656c391`, pinned in [`eval/common.py`](eval/common.py).
- **Questions:** [`eval/questions.jsonl`](eval/questions.jsonl), 36 questions (18 per repo) tagged lookup / callers /
  impact / flow / explain, each with gold symbols and the evidence (file:line).
- **Gold labels are independent of the graph.** Call sites were found by text search with
  [`eval/find_callers.py`](eval/find_callers.py) and confirmed by reading the code. Docstring examples are excluded, and
  calls the graph cannot resolve are included. Two examples: `SessionRedirectMixin.resolve_redirects` really calls
  `Session.send` through `self.send` in a mixin; `HTTPDigestAuth.handle_401` calls the *adapter's* `send`, not the
  session's.
- **Retrieval metric:** Recall@k = share of gold symbols in the top-k retrieved nodes
  ([`eval/run_retrieval.py`](eval/run_retrieval.py)). No LLM is involved, so the metric is deterministic.
- **Answer metric:** an LLM judge scores 0/1/2 against the reference. Answers from two modes are graded in one blind,
  shuffled call ([`eval/run_answers.py`](eval/run_answers.py)). The run is resumable across days because of the free-tier quota.
- **Frozen system.** The router misroutes listed above are reported, not fixed. Fixing them now would mean tuning on
  the test set.

## Limitations

- **Dynamic dispatch.** A call is resolved statically. `self.m()` inside a mixin that only the subclass defines,
  `getattr`, callbacks registered by decorators, and receivers whose method name exists in more than 4 classes all
  produce no edge. Example from the eval: mode D misses `resolve_redirects` as a caller of `Session.send`.
- **Regex router.** It misroutes some questions: symbol names that contain English words (`Parameter.process_value`
  triggers the *lookup* rule), and phrasings it doesn't know ("end up calling" is not recognised as *flow*).
  A misroute falls back to generic retrieval, never to an error.
- **Explain questions.** Graph expansion pushes call-graph neighbours ahead of semantically relevant code, so
  open-ended "how does X work" questions get no benefit from the graph.
- **Small eval.** 36 questions over 2 repos, written by the system's author after it was built, and judged by a free
  model of the same family that wrote the answers. Read the numbers as a sanity check of the mechanism, not a
  benchmark.
- **Scope.** Python only, ≤300 files, public repos. The public demo shares one free-tier key (~50 LLM requests per
  day), so each session is capped at 15 questions and answers are cached. Embedding runs on CPU: about 30 s per 600
  symbols on a laptop.

## Run locally

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use .venv/bin/activate elsewhere
pip install -r requirements-dev.txt
echo OPENROUTER_API_KEY=sk-or-... > .env                # free key from openrouter.ai (or GROQ_API_KEY)
streamlit run app.py

# CLI
python -m repograph ask https://github.com/psf/requests "What breaks if I change Session.send?"
python -m repograph ask https://github.com/psf/requests "Who calls merge_setting?" --retrieve-only

# Evaluation (retrieval: no LLM; answers: resumable, uses the free quota)
python -m eval.run_retrieval --name my-run
python -m eval.run_answers --name my-run --modes A D
python -m eval.report --name my-run                     # rewrites the results block above
```

Tests: `pytest -q && ruff check .`. They cover the parser, every edge type, the resolution edge cases (re-exports,
`super()`, aliases, nested functions, ambiguous calls), the retrieval strategies and HTML escaping, all on a tiny
fixture repo.

## Layout

```
repograph/  ingest.py  graph.py  index.py  retrieve.py  answer.py  llm.py  viz.py  repo.py  cli.py
app.py      Streamlit UI
eval/       questions.jsonl  find_callers.py  run_retrieval.py  run_answers.py  report.py
results/    one folder per run: config.json (commit, versions), per-question rows, summaries
tests/      unit tests + fixtures/tinyrepo
```
