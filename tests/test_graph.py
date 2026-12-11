from pathlib import Path

import pytest

from repograph.graph import build_graph, graph_stats, load_graph, module_name, save_graph
from repograph.ingest import parse_github_url, select_py_files

FIXTURE = Path(__file__).parent / "fixtures" / "tinyrepo"


def load_fixture() -> dict[str, str]:
    return {p.relative_to(FIXTURE).as_posix(): p.read_text() for p in FIXTURE.rglob("*.py")}


@pytest.fixture(scope="module")
def G():
    return build_graph(load_fixture())


def has(G, u, v, etype):
    return G.has_edge(u, v, key=etype)


def test_module_name():
    assert module_name("shop/__init__.py") == "shop"
    assert module_name("src/pkg/mod.py") == "pkg.mod"
    assert module_name("top.py") == "top"


def test_nodes_and_attributes(G):
    d = G.nodes["shop.service.OrderService.place"]
    assert d["kind"] == "method"
    assert d["path"] == "shop/service.py"
    assert d["start"] == 17 and d["end"] == 21
    assert d["signature"] == "def place(self, items)"
    assert d["docstring"].startswith("Create an order")
    assert "self.describe(order)" in d["code"]
    assert G.nodes["shop.service.OrderService"]["kind"] == "class"
    assert G.nodes["shop.utils.fmt_price"]["kind"] == "function"
    assert G.nodes["file:shop/service.py"]["qname"] == "shop.service"
    # nested function gets its own node
    assert G.nodes["shop.service.OrderService.describe.inner"]["kind"] == "function"


def test_syntax_error_file_is_kept_without_symbols(G):
    assert "file:shop/broken.py" in G
    assert not list(G.successors("file:shop/broken.py"))


def test_contains(G):
    assert has(G, "file:shop/service.py", "shop.service.OrderService", "CONTAINS")
    assert has(G, "shop.service.OrderService", "shop.service.OrderService.place", "CONTAINS")
    assert has(G, "shop.service.OrderService.describe", "shop.service.OrderService.describe.inner", "CONTAINS")


def test_inherits(G):
    assert has(G, "shop.service.OrderRepo", "shop.base.BaseRepo", "INHERITS")


def test_imports(G):
    assert has(G, "file:shop/service.py", "shop.base.BaseRepo", "IMPORTS")
    assert has(G, "file:shop/service.py", "file:shop/utils.py", "IMPORTS")
    # re-export through the package __init__
    assert has(G, "file:shop/cli.py", "shop.service.OrderService", "IMPORTS")


@pytest.mark.parametrize("caller,callee,how", [
    ("shop.base.BaseRepo.save", "shop.base.BaseRepo._write", "self"),
    ("shop.service.OrderRepo.save", "shop.base.BaseRepo.save", "super"),
    ("shop.service.OrderService.place", "shop.models.Order.__init__", "name"),     # class call -> __init__
    ("shop.service.OrderService.place", "shop.service.OrderService.describe", "self"),
    ("shop.service.OrderService.describe", "shop.service.OrderService.describe.inner", "local"),
    ("shop.service.OrderService.describe.inner", "shop.utils.fmt_price", "attr"),  # `from . import utils`
    ("shop.service.OrderService.describe.inner", "shop.models.Order.total", "unique"),
    ("shop.service.OrderService.audit", "shop.utils.helper", "attr"),              # `import shop.utils as u`
    ("shop.service.OrderService.audit", "shop.log.Logger.persist_log", "unique"),
    ("shop.service.OrderService.__init__", "shop.service.OrderRepo", "name"),      # no __init__ -> class
    ("shop.cli.main", "shop.service.OrderService.__init__", "name"),               # via package re-export
    ("shop.cli.main", "shop.utils.fmt_price", "name"),                             # aliased re-export
    ("shop.cli.main", "shop.service.OrderService.place", "unique"),
])
def test_calls(G, caller, callee, how):
    assert has(G, caller, callee, "CALLS"), f"missing {caller} -> {callee}"
    assert G.edges[caller, callee, "CALLS"]["how"] == how


def test_ambiguous_method_links_all_candidates(G):
    # `self.repo.save(order)`: receiver type unknown, two repo methods named `save` -> both, marked ambiguous
    for callee in ("shop.base.BaseRepo.save", "shop.service.OrderRepo.save"):
        assert G.edges["shop.service.OrderService.place", callee, "CALLS"]["how"] == "ambiguous"
    # builtins are never resolved
    assert not any("print" in v for _, v in G.out_edges("shop.cli.main"))


def test_roundtrip(tmp_path, G):
    save_graph(G, tmp_path / "g.json", {"sha": "abc"})
    G2 = load_graph(tmp_path / "g.json")
    assert G2.graph["sha"] == "abc"
    assert graph_stats(G2) == graph_stats(G)
    assert G2.has_edge("shop.base.BaseRepo.save", "shop.base.BaseRepo._write", key="CALLS")


def test_parse_github_url():
    assert parse_github_url("https://github.com/psf/requests") == ("psf", "requests", "HEAD")
    assert parse_github_url("https://github.com/psf/requests.git") == ("psf", "requests", "HEAD")
    assert parse_github_url("github.com/a/b/tree/v1.2") == ("a", "b", "v1.2")
    with pytest.raises(ValueError):
        parse_github_url("https://gitlab.com/a/b")


def test_select_py_files():
    paths = ["pkg/a.py", "tests/test_a.py", "pkg/test_b.py", "docs/conf.py", "setup.py",
             "pkg/sub/c.py", "README.md", ".github/x.py"]
    assert select_py_files(paths) == ["pkg/a.py", "pkg/sub/c.py"]


def test_unsafe_paths_are_skipped():
    assert select_py_files(["pkg/<script>.py", "pkg/../x.py", "pkg/ok_1.py"]) == ["pkg/ok_1.py"]


def test_subgraph_html_escapes_untrusted_text():
    from repograph.viz import subgraph_html
    evil = 'def f(x="</script><script>alert(1)</script>"):\n    pass\n'
    G = build_graph({"pkg/m.py": evil})
    html_out = subgraph_html(G, ["pkg.m.f", "file:pkg/m.py"], [], ["pkg.m.f"], {})
    assert "<script>alert(1)" not in html_out
