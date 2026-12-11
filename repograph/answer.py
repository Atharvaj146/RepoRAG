"""Build numbered context from retrieved nodes and generate a cited answer (one LLM call)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import llm
from .retrieve import Retrieved, Retriever

CONTEXT_CHAR_BUDGET = 24_000  # ~6k tokens
MAX_LINES_PRIMARY = 80
MAX_LINES_OTHER = 35

SYSTEM = """You answer questions about a Python code repository using ONLY the numbered context.
Rules:
- Cite every claim with the context number and location, e.g. [3] (`pkg/mod.py:42`).
- "Graph facts" come from static analysis of the whole repo (call/inheritance edges) and are reliable
  but may miss dynamic calls; say so when relevant.
- An edge marked "[guessed: dynamic dispatch]" is a likely call, not a certain one: keep that caveat in your answer.
- If the context does not contain the answer, reply exactly: "Not found in this repo." and stop.
- Be concise: short paragraphs or bullet lists; name functions as `module.Class.method`."""


@dataclass
class Citation:
    n: int
    node: str
    qname: str
    path: str
    start: int
    end: int
    url: str
    reason: str


@dataclass
class Answer:
    question: str
    text: str
    model: str
    retrieved: Retrieved
    citations: list[Citation]
    context: str
    seconds: float
    cited: list[int] = field(default_factory=list)


def _snippet(d: dict, max_lines: int) -> str:
    if d["kind"] == "file":
        defs = re.findall(r"^(?:class|def|async def) \w+", d["code"], flags=re.M)
        return (f'"""{d["docstring"]}"""\n' if d["docstring"] else "") + "top-level: " + ", ".join(defs[:40])
    lines = d["code"].splitlines()
    if d["kind"] == "class" and len(lines) > max_lines:
        head = d["code"].split("\n    def ", 1)[0].splitlines()[:max_lines // 2]
        sigs = re.findall(r"^\s+((?:async )?def \w+\(.*?\).*?):", d["code"], flags=re.M)
        return "\n".join(head) + "\n    # methods:\n" + "\n".join(f"    {s}: ..." for s in sigs)
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines]) + f"\n    # ... ({len(lines) - max_lines} more lines)"
    return d["code"]


def build_context(repo, r: Retrieved) -> tuple[str, list[Citation]]:
    G = repo.G
    parts, cites, used = [], [], 0
    if r.facts:
        facts = "Graph facts:\n" + "\n".join(f"- {f}" for f in r.facts)
        facts = facts[:CONTEXT_CHAR_BUDGET // 3]
        parts.append(facts)
        used += len(facts)
    for n in r.ranked:
        d = G.nodes[n]
        primary = n in r.targets or len(cites) < 3
        body = _snippet(d, MAX_LINES_PRIMARY if primary else MAX_LINES_OTHER)
        i = len(cites) + 1
        block = f"[{i}] {d['path']}:{d['start']}-{d['end']}  {d['qname']} ({d['kind']}; {r.reasons.get(n, '')})\n{body}"
        if used + len(block) > CONTEXT_CHAR_BUDGET and cites:
            break
        parts.append(block)
        used += len(block)
        cites.append(Citation(i, n, d["qname"], d["path"], d["start"], d["end"],
                              repo.github_link(d["path"], d["start"]), r.reasons.get(n, "")))
    return "\n\n".join(parts), cites


def answer(repo, retriever: Retriever, question: str, mode: str = "D", k: int = 12) -> Answer:
    t0 = time.time()
    r = retriever.retrieve(question, mode=mode, k=k)
    context, cites = build_context(repo, r)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Repository: {repo.url} (commit {repo.sha[:12]})\n"
                                    f"Question type: {r.strategy}\n\nContext:\n{context}\n\nQuestion: {question}"},
    ]
    text, model = llm.chat(messages)
    cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", text) if 0 < int(x) <= len(cites)})
    return Answer(question, text, model, r, cites, context, round(time.time() - t0, 2), cited)
