"""CLI:  python -m repograph index <github-url>
        python -m repograph ask <github-url> "question" [--mode A|B|C|D] [--retrieve-only]"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .retrieve import MODES, Retriever


def load_dotenv(path: Path = Path(".env")) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _progress(msg: str, frac: float) -> None:
    print(f"  [{frac:4.0%}] {msg}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="repograph")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("index", help="download + parse + embed a repo (no LLM calls)")
    pi.add_argument("url")
    pa = sub.add_parser("ask", help="ask a question about a repo")
    pa.add_argument("url")
    pa.add_argument("question")
    pa.add_argument("--mode", choices=MODES, default="D")
    pa.add_argument("-k", type=int, default=12)
    pa.add_argument("--retrieve-only", action="store_true", help="show retrieval, skip the LLM")
    pa.add_argument("--show-context", action="store_true")
    args = p.parse_args(argv)

    from .repo import load_or_index
    repo = load_or_index(args.url, _progress)
    if args.cmd == "index":
        print(f"Indexed {repo.key}: {repo.stats['n_files']} files, {repo.stats['stats']}, "
              f"{repo.stats['index_seconds']}s")
        return 0

    retriever = Retriever(repo)
    if args.retrieve_only:
        from .answer import build_context
        r = retriever.retrieve(args.question, mode=args.mode, k=args.k)
        print(f"strategy={r.strategy} targets={r.targets}")
        for f in r.facts:
            print(f"  fact: {f[:300]}")
        for i, n in enumerate(r.ranked, 1):
            d = repo.G.nodes[n]
            print(f"  [{i}] {d['qname']:60s} {d['path']}:{d['start']}  ({r.reasons.get(n, '')})")
        if args.show_context:
            print(build_context(repo, r)[0])
        return 0

    from .answer import answer
    from .llm import LLMError
    try:
        a = answer(repo, retriever, args.question, mode=args.mode, k=args.k)
    except LLMError as e:
        print(f"LLM error: {e}\n(Use --retrieve-only to inspect retrieval without an LLM.)", file=sys.stderr)
        return 2
    if args.show_context:
        print(a.context, "\n" + "-" * 80)
    print(a.text)
    print(f"\n-- strategy={a.retrieved.strategy} model={a.model} {a.seconds}s")
    for c in a.citations:
        if c.n in a.cited:
            print(f"  [{c.n}] {c.qname}  {c.url}")
    return 0
