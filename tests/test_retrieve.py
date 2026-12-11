"""Retrieval tests with BM25 only (no embedding model download)."""

from types import SimpleNamespace

import numpy as np
import pytest

from repograph.graph import build_graph
from repograph.index import HybridIndex, chunk_text, rrf, tokenize
from repograph.retrieve import Retriever, route

from .test_graph import load_fixture


class BM25OnlyIndex(HybridIndex):
    def vector_search(self, query, k=50):
        return []


@pytest.fixture(scope="module")
def retriever():
    G = build_graph(load_fixture())
    ids = [n for n, d in G.nodes(data=True) if d["kind"] != "file" or d["docstring"]]
    index = BM25OnlyIndex(ids, [chunk_text(G.nodes[n]) for n in ids], np.zeros((len(ids), 4)))
    repo = SimpleNamespace(G=G, index=index, readme="# Shop\nA tiny shop.", url="u", sha="s" * 40)
    return Retriever(repo)


def test_tokenize():
    assert tokenize("OrderService.place_order") == ["orderservice", "order", "service", "place_order",
                                                    "place", "order"]


def test_rrf():
    fused = rrf([[("a", 0), ("b", 0)], [("b", 0), ("c", 0)]])
    assert fused[0][0] == "b"


@pytest.mark.parametrize("q,strategy", [
    ("Where is fmt_price defined?", "lookup"),
    ("Who calls BaseRepo.save?", "callers"),
    ("What breaks if I change Order.total?", "impact"),
    ("How does a call flow from main to fmt_price?", "flow"),
    ("Give me an overview of this repo", "overview"),
    ("How are prices formatted?", "explain"),
])
def test_router(q, strategy):
    assert route(q) == strategy


def test_callers(retriever):
    r = retriever.retrieve("Who calls BaseRepo.save?", mode="D")
    assert r.strategy == "callers"
    assert r.ranked[0] == "shop.base.BaseRepo.save"
    assert "shop.service.OrderRepo.save" in r.ranked[:3]
    assert any("called directly by 2" in f for f in r.facts)
    assert any("OrderService.place" in f and "guessed" in f for f in r.facts)


def test_impact_includes_transitive_callers(retriever):
    r = retriever.retrieve("What breaks if I change `fmt_price`?", mode="D")
    assert r.strategy == "impact"
    top = r.ranked[:6]
    assert "shop.service.OrderService.describe.inner" in top
    assert "shop.cli.main" in top
    assert "shop.service.OrderService.describe" in top  # 2 hops


def test_flow_path(retriever):
    r = retriever.retrieve("How does the flow go from shop.cli.main to fmt_price?", mode="D")
    assert r.strategy == "flow"
    assert r.ranked[0] == "shop.cli.main"
    assert "shop.utils.fmt_price" in r.ranked[:4]
    assert any("Call path" in f for f in r.facts)


def test_lookup(retriever):
    r = retriever.retrieve("Where is OrderRepo defined?", mode="D")
    assert r.ranked[0] == "shop.service.OrderRepo"
    assert any("shop/service.py:8" in f for f in r.facts)


def test_overview(retriever):
    r = retriever.retrieve("Give me an overview of the architecture", mode="D")
    assert r.strategy == "overview"
    assert any("README" in f for f in r.facts)


def test_mode_c_expands_graph(retriever):
    r = retriever.retrieve("What does `OrderRepo.save` do?", mode="C")
    assert r.strategy == "explain"
    assert "shop.base.BaseRepo.save" in r.ranked[:5]  # its callee, reached via the graph


def test_unknown_target_falls_back_to_explain(retriever):
    assert retriever.retrieve("who calls NoSuchThing?", mode="D").strategy == "explain"
