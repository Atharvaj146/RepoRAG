# RepoGraph: GraphRAG over a Python GitHub repository

Paste a public GitHub URL, and RepoGraph builds a **code knowledge graph** (files, classes, functions;
`CONTAINS` / `IMPORTS` / `CALLS` / `INHERITS` edges) with Python's `ast`, embeds every symbol with
`fastembed`, and answers questions with **citations to the exact line** plus the **subgraph** it used.
Indexing makes zero LLM calls; answers use one call to a free OpenRouter model (cached on disk).

> Evaluation (vector-only vs hybrid vs graph) and architecture diagram: coming in Phase 3.

## Run locally

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use .venv/bin/activate elsewhere
pip install -r requirements-dev.txt
echo OPENROUTER_API_KEY=sk-or-... > .env              # free key from openrouter.ai
streamlit run app.py
# or the CLI:
python -m repograph ask https://github.com/psf/requests "What breaks if I change Session.send?"
python -m repograph ask https://github.com/psf/requests "Who calls merge_setting?" --retrieve-only
```

## Tests

```bash
pytest -q && ruff check .
```
