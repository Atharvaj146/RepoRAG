"""Retrieval strategies.

Ablation modes:
  A  vector only
  B  hybrid (vector + BM25, RRF)
  C  hybrid + exact symbol match + generic 1-hop graph expansion
  D  C + rule router (lookup / callers / impact / flow / explain / overview)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import networkx as nx

from .index import _STOP

STRATEGIES = ("lookup", "callers", "impact", "flow", "explain", "overview")
MODES = ("A", "B", "C", "D")

_RULES = [
    ("overview", r"\boverview\b|\barchitecture\b|\bstructure\b|\bhigh[- ]level\b|\bsummar"
                 r"|what does (this|the) (repo|project|library|package|codebase|code)\b"
                 r"|\bmain (modules|components|parts)\b|\bwhat is this (repo|project)"),
    ("flow", r"\bflows?\b|\bpath (from|between)\b|\bcall (chain|path|sequence)\b|\bfrom .+ to \b"
             r"|\bget(s)? to\b|\breach(es)?\b|\bsequence of\b|\bend[- ]to[- ]end\b|\btrace\b"
             r"|\bstep by step\b|\bgoes through\b|\bhappens when\b"),
    ("impact", r"\bbreaks?\b|\bimpact|\baffect|\bif i (change|modify|remove|rename|delete|edit)\b"
               r"|\bdepends? on\b|\bdependents?\b|\bripple\b|\bconsequences?\b"),
    ("callers", r"\bwho calls\b|\bwhat calls\b|\bcallers?\b|\bcalled (by|from)\b|\bcall sites?\b"
                r"|\bwhere (is|are) .+ (used|called|invoked)\b|\busages?\b|\binvokes?\b|\bwhich .+ (call|use)s?\b"),
    ("lookup", r"\bwhere (is|are)\b|\bwhich (file|module|class)\b|\bdefined\b|\bdefinition\b"
               r"|\blocated?\b|\bsignature\b|\bwhat arguments\b|\bparameters?\b"),
]


def route(question: str) -> str:
    q = question.lower()
    for name, pattern in _RULES:
        if re.search(pattern, q):
            return name
    return "explain"


@dataclass
class Retrieved:
    mode: str
    strategy: str
    ranked: list[str]                                   # node ids, best first
    reasons: dict[str, str] = field(default_factory=dict)
    targets: list[str] = field(default_factory=list)    # symbols named in the question
    mentions: list[list[str]] = field(default_factory=list)  # candidates per mention
    facts: list[str] = field(default_factory=list)      # graph facts given to the LLM
    edges: list[tuple[str, str, str]] = field(default_factory=list)  # (u, v, type) to visualize


# ---------------- symbol matching ----------------
_MENTION = re.compile(r"`([^`]+)`|([A-Za-z_][\w.]*\w)(\(\))?")


def _strong(tok: str, backticked: bool, called: bool) -> bool:
    return (backticked or called or "_" in tok or "." in tok
            or any(c.isupper() for c in tok[1:]) or (tok[:1].isupper() and len(tok) > 2))


def match_symbols(G: nx.MultiDiGraph, question: str, by_name: dict[str, list[str]],
                  prefer: dict[str, float]) -> list[list[str]]:
    """One group of candidate nodes per symbol mentioned in the question (best candidate first)."""
    strong, weak = [], []
    for m in _MENTION.finditer(question):
        tok = (m.group(1) or m.group(2)).strip().rstrip("()").strip(".")
        if not tok or tok.lower() in _STOP or len(tok) < 3:
            continue
        (strong if _strong(tok, bool(m.group(1)), bool(m.group(3))) else weak).append(tok)
    groups: list[list[str]] = []
    seen: set[str] = set()
    for tok in strong + weak:
        parts = tok.split(".")
        all_c = by_name.get(parts[-1], [])

        def q(n):
            return G.nodes[n]["qname"]
        if len(parts) > 1:
            # 1) exact component suffix: `Session.send` -> *.Session.send (not SessionRedirectMixin.send)
            cands = [n for n in all_c if q(n) == tok or q(n).endswith("." + tok)]
            # 2) package-level alias: `requests.get` -> shortest requests.*.get
            if not cands:
                cands = sorted((n for n in all_c if q(n).startswith(parts[0] + ".")), key=lambda n: len(q(n)))
            cands = cands or list(all_c)
        else:
            cands = list(all_c)
        # Prefer definitions that also rank well in hybrid search; functions/classes before methods.
        cands.sort(key=lambda n: (-prefer.get(n, 0.0), G.nodes[n]["kind"] == "method", len(q(n))))
        group = [c for c in cands[:3] if c not in seen]
        if group:
            groups.append(group)
            seen.update(group)
            if tok in weak:
                break  # one weak (plain lowercase word) match is enough
    return groups


def _name_table(G: nx.MultiDiGraph) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    for n, d in G.nodes(data=True):
        if d["kind"] != "file":
            table.setdefault(d["name"], []).append(n)
        else:
            table.setdefault(d["qname"].split(".")[-1], []).append(n)
    return table


# ---------------- graph helpers ----------------
def _nbrs(G, n, etype, reverse=False):
    edges = G.in_edges(n, keys=True) if reverse else G.out_edges(n, keys=True)
    return [(u if reverse else v) for u, v, k in edges if k == etype]


def _parent(G, n):
    ps = _nbrs(G, n, "CONTAINS", reverse=True)
    return ps[0] if ps else None


def _loc(G, n):
    d = G.nodes[n]
    return f"{d['qname']} ({d['path']}:{d['start']})"


def _bfs(G, start, etypes, reverse, max_depth):
    """Return {node: depth} reached from start along etypes (reverse = follow incoming)."""
    seen = {start: 0}
    frontier = [start]
    for depth in range(1, max_depth + 1):
        nxt = []
        for n in frontier:
            for et in etypes:
                for m in _nbrs(G, n, et, reverse):
                    if m not in seen:
                        seen[m] = depth
                        nxt.append(m)
        frontier = nxt
    seen.pop(start)
    return seen


class Retriever:
    def __init__(self, repo):
        self.repo = repo
        self.G = repo.G
        self.by_name = _name_table(self.G)

    # Seed scores are rank-based so graph-expanded nodes can interleave with them.
    @staticmethod
    def _rank_scores(hits):
        return {n: 1.0 / (1 + r) for r, (n, _) in enumerate(hits)}

    def retrieve(self, question: str, mode: str = "D", k: int = 12) -> Retrieved:
        idx = self.repo.index
        if mode == "A":
            hits = idx.vector_search(question, 50)
            return Retrieved(mode, "vector", [n for n, _ in hits][:k], {n: "vector hit" for n, _ in hits[:k]})
        hits = idx.hybrid_search(question, 50)
        if mode == "B":
            return Retrieved(mode, "hybrid", [n for n, _ in hits][:k], {n: "hybrid hit" for n, _ in hits[:k]})

        scores = self._rank_scores(hits)
        mentions = match_symbols(self.G, question, self.by_name, scores)
        # best candidate of each mention first, then the alternatives
        targets = [g[0] for g in mentions] + [n for g in mentions for n in g[1:]]
        strategy = route(question) if mode == "D" else "explain"
        if strategy in ("lookup", "callers", "impact", "flow") and not targets:
            strategy = "explain"
        r = Retrieved(mode, strategy, [], targets=targets, mentions=mentions)
        fn = getattr(self, f"_s_{strategy}")
        fn(r, question, hits, scores)
        # Fill the rest of the budget with hybrid hits.
        for n, _ in hits:
            if len(r.ranked) >= k:
                break
            if n not in r.ranked:
                r.ranked.append(n)
                r.reasons.setdefault(n, "hybrid hit")
        r.ranked = r.ranked[:k]
        return r

    def _add(self, r, n, reason):
        if n not in r.ranked:
            r.ranked.append(n)
            r.reasons[n] = reason

    # ---------------- strategies ----------------
    def _s_explain(self, r, q, hits, scores):
        """Seeds = symbol matches + hybrid top hits; add 1-hop CALLS/INHERITS/CONTAINS neighbors."""
        G = self.G
        seed_scores = dict(scores)
        for t in r.targets:
            seed_scores[t] = 1.5
        seeds = sorted(seed_scores, key=lambda n: -seed_scores[n])[:6]
        cand = dict((n, s) for n, s in seed_scores.items())
        why = {n: ("named in question" if n in r.targets else "hybrid hit") for n in seed_scores}
        weights = [("CALLS", False, 0.6, "called by"), ("CALLS", True, 0.5, "calls"),
                   ("INHERITS", False, 0.5, "base of"), ("INHERITS", True, 0.4, "subclass of"),
                   ("CONTAINS", True, 0.4, "contains")]
        for s in seeds:
            for et, rev, w, label in weights:
                for m in _nbrs(G, s, et, rev)[:8]:
                    sc = seed_scores[s] * w
                    if sc > cand.get(m, 0):
                        cand[m] = sc
                        why[m] = f"{label} {G.nodes[s]['name']}"
                    r.edges.append((m, s, et) if rev else (s, m, et))
        for n in sorted(cand, key=lambda n: -cand[n]):
            self._add(r, n, why[n])
        for t in r.targets[:2]:
            callees = [_loc(G, m) for m in _nbrs(G, t, "CALLS")][:10]
            callers = [_loc(G, m) for m in _nbrs(G, t, "CALLS", True)][:10]
            if callees:
                r.facts.append(f"{G.nodes[t]['qname']} calls: " + "; ".join(callees))
            if callers:
                r.facts.append(f"{G.nodes[t]['qname']} is called by: " + "; ".join(callers))

    def _s_lookup(self, r, q, hits, scores):
        G = self.G
        for t in r.targets:
            self._add(r, t, "definition")
            d = G.nodes[t]
            r.facts.append(f"{d['qname']} is a {d['kind']} defined at {d['path']}:{d['start']}-{d['end']}")
        for t in r.targets[:2]:
            p = _parent(G, t)
            if p:
                self._add(r, p, f"contains {G.nodes[t]['name']}")
                r.edges.append((p, t, "CONTAINS"))

    def _callers(self, r, depth, label):
        G = self.G
        for t in r.targets[:2]:
            self._add(r, t, "target")
            # Callers of the target, and of the base-class method it may override/be dispatched as.
            reached = _bfs(G, t, ["CALLS"], reverse=True, max_depth=depth)
            for m, dist in sorted(reached.items(), key=lambda x: x[1]):
                self._add(r, m, f"{'direct' if dist == 1 else f'{dist}-hop'} caller of {G.nodes[t]['name']}")
            for u, v, k in G.in_edges(list(reached) + [t], keys=True):
                if k == "CALLS" and u in reached:
                    r.edges.append((u, v, "CALLS"))
            guessed = {u for u, _, k, d in G.in_edges(t, keys=True, data=True)
                       if k == "CALLS" and d.get("how") == "ambiguous"}
            direct = [_loc(G, m) + (" [guessed: dynamic dispatch]" if m in guessed else "")
                      for m, dd in reached.items() if dd == 1]
            r.facts.append(f"Static analysis: {G.nodes[t]['qname']} is called directly by "
                           f"{len(direct)} function(s): " + ("; ".join(direct[:25]) or "none found"))
            indirect = [_loc(G, m) for m, dd in reached.items() if dd > 1]
            if indirect:
                r.facts.append(f"{label} (indirect callers, up to {depth} hops): " + "; ".join(indirect[:25]))

    def _s_callers(self, r, q, hits, scores):
        self._callers(r, depth=2, label="Callers")

    def _s_impact(self, r, q, hits, scores):
        G = self.G
        self._callers(r, depth=3, label="Transitively affected")
        for t in r.targets[:2]:
            d = G.nodes[t]
            if d["kind"] == "class":
                subs = _bfs(G, t, ["INHERITS"], reverse=True, max_depth=3)
                for s in subs:
                    self._add(r, s, f"subclass of {d['name']}")
                    r.edges.append((s, t, "INHERITS"))
                if subs:
                    r.facts.append(f"Subclasses of {d['qname']}: " + "; ".join(_loc(G, s) for s in subs))
            if d["kind"] == "method":  # overrides in subclasses
                cls = _parent(G, t)
                for s in _bfs(G, cls, ["INHERITS"], reverse=True, max_depth=3) if cls else []:
                    o = f"{s}.{d['name']}"
                    if o in G:
                        self._add(r, o, f"overrides {d['name']}")
                        r.facts.append(f"{G.nodes[o]['qname']} overrides {d['qname']}")
            if d["kind"] == "file":
                imp = _nbrs(G, t, "IMPORTS", reverse=True)
                for m in imp:
                    self._add(r, m, f"imports {d['name']}")
                r.facts.append(f"Files importing {d['path']}: " + "; ".join(G.nodes[m]["path"] for m in imp))

    def _s_flow(self, r, q, hits, scores):
        G = self.G
        # Resolved edges cost 1; guessed (ambiguous dynamic-dispatch) edges cost 3.
        calls = nx.DiGraph()
        for u, v, k, d in G.edges(keys=True, data=True):
            if k == "CALLS":
                calls.add_edge(u, v, w=3 if d.get("how") == "ambiguous" else 1)
        path = None
        if len(r.mentions) >= 2:
            a, b = r.mentions[0][0], r.mentions[1][0]
            for s, t in ((a, b), (b, a)):
                if s in calls and t in calls and nx.has_path(calls, s, t):
                    path = nx.shortest_path(calls, s, t, weight="w")
                    break
        if path:
            for i, n in enumerate(path):
                self._add(r, n, f"step {i + 1} of call path")
            hops = []
            for u, v in zip(path, path[1:], strict=False):
                r.edges.append((u, v, "CALLS"))
                hops.append(" (guessed: dynamic dispatch)" if calls.edges[u, v]["w"] > 1 else "")
            r.facts.append("Call path found by static analysis: " + _loc(G, path[0]) + "".join(
                f" -> {_loc(G, n)}{h}" for n, h in zip(path[1:], hops, strict=False)))
            return
        if len(r.mentions) >= 2:
            r.facts.append(f"No static call path between {G.nodes[r.mentions[0][0]]['qname']} and "
                           f"{G.nodes[r.mentions[1][0]]['qname']} (it may go through dynamic dispatch, "
                           "callbacks or config).")
        # Forward call tree from the entry point, 2 levels.
        t = r.mentions[0][0]
        self._add(r, t, "entry point")
        lines = []
        for c1 in _nbrs(G, t, "CALLS")[:10]:
            self._add(r, c1, f"called by {G.nodes[t]['name']}")
            r.edges.append((t, c1, "CALLS"))
            sub = _nbrs(G, c1, "CALLS")[:6]
            lines.append(f"{G.nodes[t]['name']} -> {_loc(G, c1)}"
                         + (" -> [" + ", ".join(G.nodes[c]["name"] for c in sub) + "]" if sub else ""))
            for c2 in sub:
                r.edges.append((c1, c2, "CALLS"))
        if lines:
            r.facts.append(f"Call tree from {G.nodes[t]['qname']}:\n  " + "\n  ".join(lines))
        if len(r.mentions) >= 2:  # and who reaches the other end
            b = r.mentions[1][0]
            self._add(r, b, "end point")
            for m in _nbrs(G, b, "CALLS", reverse=True)[:6]:
                self._add(r, m, f"calls {G.nodes[b]['name']}")
                r.edges.append((m, b, "CALLS"))
        for c1 in _nbrs(G, t, "CALLS")[:10]:
            for c2 in _nbrs(G, c1, "CALLS")[:4]:
                self._add(r, c2, f"called by {G.nodes[c1]['name']}")

    def _s_overview(self, r, q, hits, scores):
        G = self.G
        files = [n for n, d in G.nodes(data=True) if d["kind"] == "file"]

        def weight(f):
            return (len(_nbrs(G, f, "IMPORTS", reverse=True)) * 2 + len(_nbrs(G, f, "CONTAINS")))
        top_files = sorted(files, key=lambda f: -weight(f))[:6]
        for f in top_files:
            self._add(r, f, "central module")
        classes = [n for n, d in G.nodes(data=True) if d["kind"] == "class"]
        top_cls = sorted(classes, key=lambda c: -G.in_degree(c))[:4]
        for c in top_cls:
            self._add(r, c, "most-referenced class")
        tree = sorted(G.nodes[f]["path"] for f in files)
        r.facts.append("Module tree (" + str(len(tree)) + " files): " + ", ".join(tree[:80]))
        if self.repo.readme:
            r.facts.append("README excerpt:\n" + self.repo.readme[:3000])
