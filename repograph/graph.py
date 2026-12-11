"""Build a code knowledge graph from Python sources using `ast` + `networkx`.

Nodes (id -> attrs):
  file:<path>         kind=file      (qname = dotted module name)
  <module>.<Class>    kind=class
  <module>.<func>     kind=function  (also nested: <module>.<func>.<inner>)
  <Class>.<method>    kind=method

Edges (MultiDiGraph, key = edge type):
  CONTAINS  file->class/function, class->method, function->nested function
  IMPORTS   file->file, file->symbol
  CALLS     function/method/file -> function/method/class  (attr `how` = resolution rule)
  INHERITS  class->base class
"""

from __future__ import annotations

import ast
import builtins
import json
from collections import defaultdict, deque
from pathlib import Path

import networkx as nx

EDGE_TYPES = ("CONTAINS", "IMPORTS", "CALLS", "INHERITS")

# Method names so common on builtins that `obj.name()` must not be guessed as a repo method.
_BUILTIN_ATTRS = set()
for _t in (dict, list, str, set, bytes, tuple, int, float, frozenset, bytearray, object):
    _BUILTIN_ATTRS.update(n for n in dir(_t) if not n.startswith("__"))
# Common stdlib object methods (files, logging, re, json): never guessed, even if the repo defines one.
_BUILTIN_ATTRS.update({"read", "write", "flush", "seek", "readline", "readlines", "info", "debug",
                       "warning", "error", "exception", "log", "match", "search", "sub", "group",
                       "groups", "dumps", "loads", "dump", "load"})
MAX_AMBIGUOUS = 4  # `obj.m()` with 2..4 repo methods named m -> edge to each, how="ambiguous"
_BUILTIN_FUNCS = set(dir(builtins))


def module_name(path: str) -> str:
    p = path[:-3] if path.endswith(".py") else path
    parts = p.split("/")
    if parts[0] in ("src", "lib") and len(parts) > 1:
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1] or ["__init__"]
    return ".".join(parts)


def _dotted(expr: ast.AST) -> str | None:
    """`a.b.c` -> 'a.b.c'; None if not a pure Name/Attribute chain."""
    parts = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if isinstance(expr, ast.Name):
        parts.append(expr.id)
        return ".".join(reversed(parts))
    return None


def _signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases + node.keywords)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    sig = f"{prefix} {node.name}({ast.unparse(node.args)})"
    if node.returns is not None:
        sig += f" -> {ast.unparse(node.returns)}"
    return sig


class _Calls(ast.NodeVisitor):
    """Collect Call nodes in a scope without descending into nested defs/classes."""

    def __init__(self):
        self.calls: list[ast.Call] = []

    def visit_Call(self, node):
        self.calls.append(node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):  # nested scope: has its own node
        for d in node.decorator_list:
            self.visit(d)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        for d in node.decorator_list + node.bases:
            self.visit(d)


def _scope_calls(stmts: list[ast.stmt]) -> list[ast.Call]:
    v = _Calls()
    for s in stmts:
        v.visit(s)
    return v.calls


class GraphBuilder:
    def __init__(self, files: dict[str, str]):
        self.files = files
        self.G = nx.MultiDiGraph()
        self.modules: dict[str, str] = {}  # module -> path
        self.imports: dict[str, dict[str, str]] = defaultdict(dict)  # module -> alias -> qualified target
        self.scopes: list[tuple[str, str, str | None, list[ast.stmt]]] = []  # (node_id, module, class_id, body)
        self.class_bases: dict[str, list[ast.expr]] = {}
        self.class_module: dict[str, str] = {}
        self.methods_by_name: dict[str, list[str]] = defaultdict(list)

    # ---------- pass 1: nodes ----------
    def build(self) -> nx.MultiDiGraph:
        trees = {}
        for path in sorted(self.files):
            mod = module_name(path)
            self.modules[mod] = path
            src = self.files[path]
            fid = f"file:{path}"
            self.G.add_node(fid, kind="file", name=path.rsplit("/", 1)[-1], qname=mod, path=path,
                            start=1, end=src.count("\n") + 1, signature=f"module {mod}",
                            docstring="", code=src)
            try:
                tree = ast.parse(src)
            except (SyntaxError, ValueError):
                continue
            trees[path] = tree
            self.G.nodes[fid]["docstring"] = (ast.get_docstring(tree) or "")[:600]
            lines = src.splitlines()
            self._collect_imports(mod, path, tree)
            self._add_defs(tree.body, parent_id=fid, prefix=mod, module=mod, path=path, lines=lines,
                           class_id=None)
            module_stmts = [s for s in tree.body
                            if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            self.scopes.append((fid, mod, None, module_stmts))

        # ---------- pass 2: edges ----------
        for cid, bases in self.class_bases.items():
            mod = self.class_module[cid]
            for b in bases:
                target = self._resolve_expr(mod, b)
                if target and self.G.nodes[target]["kind"] == "class" and target != cid:
                    self.G.add_edge(cid, target, key="INHERITS", type="INHERITS")
        for mod, table in self.imports.items():
            fid = f"file:{self.modules[mod]}"
            for target in set(table.values()):
                t = self.resolve_qualified(target)
                if t and t != fid:
                    self.G.add_edge(fid, t, key="IMPORTS", type="IMPORTS")
        for node_id, mod, class_id, body in self.scopes:
            for call in _scope_calls(body):
                targets, how = self._resolve_call(node_id, mod, class_id, call.func)
                for target in targets:
                    if target != node_id and not self.G.has_edge(node_id, target, key="CALLS"):
                        self.G.add_edge(node_id, target, key="CALLS", type="CALLS", how=how,
                                        line=call.lineno)
        return self.G

    def _collect_imports(self, mod: str, path: str, tree: ast.Module):
        is_pkg = path.endswith("__init__.py")
        package = mod if is_pkg else mod.rpartition(".")[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        self.imports[mod][a.asname] = a.name
                    else:  # `import a.b` binds `a`
                        top = a.name.split(".")[0]
                        self.imports[mod].setdefault(top, top)
                        if a.name != top:
                            self.imports[mod].setdefault(a.name, a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base_parts = package.split(".") if package else []
                    if node.level > 1:
                        base_parts = base_parts[: len(base_parts) - (node.level - 1)]
                    base = ".".join(base_parts + ([node.module] if node.module else []))
                else:
                    base = node.module or ""
                for a in node.names:
                    if a.name == "*":
                        continue
                    self.imports[mod][a.asname or a.name] = f"{base}.{a.name}" if base else a.name

    def _add_defs(self, body, parent_id, prefix, module, path, lines, class_id):
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            qn = f"{prefix}.{node.name}"
            is_class = isinstance(node, ast.ClassDef)
            kind = "class" if is_class else ("method" if class_id else "function")
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end = node.end_lineno or node.lineno
            self.G.add_node(qn, kind=kind, name=node.name, qname=qn, path=path, start=start, end=end,
                            signature=_signature(node), docstring=(ast.get_docstring(node) or "")[:600],
                            code="\n".join(lines[start - 1:end]))
            self.G.add_edge(parent_id, qn, key="CONTAINS", type="CONTAINS")
            if is_class:
                self.class_bases[qn] = node.bases
                self.class_module[qn] = module
                self._add_defs(node.body, qn, qn, module, path, lines, class_id=qn)
            else:
                if kind == "method":
                    self.methods_by_name[node.name].append(qn)
                self.scopes.append((qn, module, class_id, node.body))
                self._add_defs(node.body, qn, qn, module, path, lines, class_id=None)

    # ---------- name resolution ----------
    def resolve_qualified(self, q: str, depth: int = 0) -> str | None:
        """Resolve a dotted name to a node id, following re-exports between repo modules."""
        if depth > 6 or not q:
            return None
        if q in self.G and self.G.nodes[q]["kind"] != "file":
            return q
        if q in self.modules:
            return f"file:{self.modules[q]}"
        parts = q.split(".")
        for i in range(len(parts) - 1, 0, -1):
            mod, rest = ".".join(parts[:i]), parts[i:]
            if mod not in self.modules:
                continue
            head = f"{mod}.{rest[0]}"
            if head in self.G:
                cand = ".".join([head] + rest[1:])
                return cand if cand in self.G else (head if len(rest) == 1 else self._member(head, rest[1:]))
            if rest[0] in self.imports.get(mod, {}):
                return self.resolve_qualified(".".join([self.imports[mod][rest[0]]] + rest[1:]), depth + 1)
            return None
        return None

    def _member(self, node_id: str, rest: list[str]) -> str | None:
        """Look up `node.rest...`, walking class bases for attributes."""
        cur = node_id
        for attr in rest:
            nxt = self._lookup_in_mro(cur, attr) if self.G.nodes[cur]["kind"] == "class" else None
            if nxt is None:
                cand = f"{cur}.{attr}"
                nxt = cand if cand in self.G else None
            if nxt is None:
                return None
            cur = nxt
        return cur

    def resolve_name(self, mod: str, name: str) -> str | None:
        local = f"{mod}.{name}"
        if local in self.G:
            return local
        if name in self.imports.get(mod, {}):
            return self.resolve_qualified(self.imports[mod][name])
        return None

    def _resolve_expr(self, mod: str, expr: ast.expr) -> str | None:
        d = _dotted(expr)
        if not d:
            return None
        head, _, tail = d.partition(".")
        base = self.resolve_name(mod, head)
        if base is None:
            # `import a.b` style: try the longest imported dotted prefix
            parts = d.split(".")
            for i in range(len(parts), 1, -1):
                pre = ".".join(parts[:i])
                if pre in self.imports.get(mod, {}):
                    return self.resolve_qualified(".".join([self.imports[mod][pre]] + parts[i:]))
            return None
        if not tail:
            return base
        if base.startswith("file:"):
            return self.resolve_qualified(f"{self.G.nodes[base]['qname']}.{tail}")
        return self._member(base, tail.split("."))

    def _lookup_in_mro(self, class_id: str, attr: str, skip_self: bool = False) -> str | None:
        seen, queue = set(), deque([class_id])
        while queue:
            c = queue.popleft()
            if c in seen:
                continue
            seen.add(c)
            if not (skip_self and c == class_id):
                cand = f"{c}.{attr}"
                if cand in self.G:
                    return cand
            queue.extend(t for _, t, k in self.G.out_edges(c, keys=True) if k == "INHERITS")
        return None

    def _as_callable(self, target: str) -> str:
        """Calling a class means calling its __init__ when it defines one."""
        if self.G.nodes[target]["kind"] == "class":
            init = self._lookup_in_mro(target, "__init__")
            return init or target
        return target

    def _resolve_call(self, scope_id, mod, class_id, func) -> tuple[list[str], str]:
        # f() : nested function, module-level def, or import
        if isinstance(func, ast.Name):
            nested = f"{scope_id}.{func.id}"
            if nested in self.G:
                return [nested], "local"
            t = self.resolve_name(mod, func.id)
            if t and not t.startswith("file:"):
                return [self._as_callable(t)], "name"
            return [], ""
        if not isinstance(func, ast.Attribute):
            return [], ""
        attr = func.attr
        # self.m() / cls.m()
        if class_id and isinstance(func.value, ast.Name) and func.value.id in ("self", "cls"):
            t = self._lookup_in_mro(class_id, attr)
            if t:
                return [t], "self"
        # super().m()
        if (class_id and isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name)
                and func.value.func.id == "super"):
            t = self._lookup_in_mro(class_id, attr, skip_self=True)
            if t:
                return [t], "super"
        # mod.f(), Class.m(), pkg.mod.f()
        if isinstance(func.value, (ast.Name, ast.Attribute)) and not (
                isinstance(func.value, ast.Name) and func.value.id in ("self", "cls")):
            t = self._resolve_expr(mod, func)
            if t and not t.startswith("file:"):
                return [self._as_callable(t)], "attr"
        # obj.m(): receiver type unknown. Guess from the repo's methods named m (non-builtin names only).
        if attr not in _BUILTIN_ATTRS and not attr.startswith("__"):
            cands = [c for c in self.methods_by_name.get(attr, []) if c != scope_id]
            if len(cands) == 1:
                return cands, "unique"
            if 1 < len(cands) <= MAX_AMBIGUOUS:
                return cands, "ambiguous"
        return [], ""


def build_graph(files: dict[str, str]) -> nx.MultiDiGraph:
    return GraphBuilder(files).build()


def save_graph(G: nx.MultiDiGraph, path: Path, meta: dict) -> None:
    data = nx.node_link_data(G, edges="edges")
    data["graph"] = meta
    path.write_text(json.dumps(data), encoding="utf-8")


def load_graph(path: Path) -> nx.MultiDiGraph:
    data = json.loads(path.read_text(encoding="utf-8"))
    G = nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")
    G.graph.update(data.get("graph", {}))
    return G


def graph_stats(G: nx.MultiDiGraph) -> dict:
    kinds = defaultdict(int)
    for _, d in G.nodes(data=True):
        kinds[d["kind"]] += 1
    edges = defaultdict(int)
    for _, _, k in G.edges(keys=True):
        edges[k] += 1
    return {"nodes": dict(kinds), "edges": dict(edges)}
