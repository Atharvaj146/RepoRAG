"""Independent check for gold labels: find call sites of a name by TEXT search (not by RepoGraph's resolver).

    python eval/find_callers.py <github-url> <name> [<name> ...]

Prints every line containing `name(` with the enclosing function/method, so a human can confirm which
callers are real. Gold labels for callers/impact/flow questions were checked with this tool plus reading the
code, so they do not inherit the graph's resolution rules (or its mistakes).
"""

from __future__ import annotations

import ast
import re
import sys

from repograph.ingest import download_repo


def enclosing(tree: ast.Module, line: int, mod: str) -> str:
    best, best_span = mod, None

    def walk(node, prefix):
        nonlocal best, best_span
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}.{ch.name}"
                if ch.lineno <= line <= (ch.end_lineno or ch.lineno):
                    span = (ch.end_lineno or ch.lineno) - ch.lineno
                    if best_span is None or span <= best_span:
                        best, best_span = q, span
                walk(ch, q)
    walk(tree, mod)
    return best


def main(argv):
    from repograph.graph import module_name
    url, names = argv[0], argv[1:]
    src = download_repo(url)
    for name in names:
        pat = re.compile(rf"(?<![\w]){re.escape(name)}\s*\(")
        print(f"== call sites of {name}(")
        for path, code in sorted(src.files.items()):
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            for i, text in enumerate(code.splitlines(), 1):
                stripped = text.strip()
                if pat.search(text) and not stripped.startswith(("def ", "async def ", "class ", "#")):
                    print(f"  {enclosing(tree, i, module_name(path)):70s} {path}:{i}: {stripped[:90]}")


if __name__ == "__main__":
    main(sys.argv[1:])
