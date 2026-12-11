"""Interactive subgraph (pyvis / vis.js) of the nodes used to answer a question."""

from __future__ import annotations

import html

from pyvis.network import Network

KIND_COLOR = {"file": "#9aa5b1", "class": "#f0a14a", "function": "#4a90d9", "method": "#3bb5a0"}
EDGE_COLOR = {"CALLS": "#4a90d9", "INHERITS": "#e8590c", "CONTAINS": "#c4c9cf", "IMPORTS": "#adb5bd"}


def subgraph_edges(G, nodes: list[str], extra: list[tuple[str, str, str]]) -> list[tuple[str, str, str, bool]]:
    """Edges among `nodes` (+ retrieval path edges): (u, v, type, guessed)."""
    keep = set(nodes)
    out: dict[tuple[str, str, str], bool] = {}
    for u, v, k, d in G.edges(keep, keys=True, data=True):
        if v in keep and k in ("CALLS", "INHERITS", "CONTAINS"):
            out[(u, v, k)] = d.get("how") == "ambiguous"
    for u, v, k in extra:
        if u in keep and v in keep and (u, v, k) not in out:
            d = G.get_edge_data(u, v, key=k) or {}
            out[(u, v, k)] = d.get("how") == "ambiguous"
    return [(u, v, k, g) for (u, v, k), g in out.items()]


def subgraph_html(G, nodes: list[str], extra_edges, targets: list[str], numbers: dict[str, int],
                  height: int = 460) -> str:
    net = Network(height=f"{height}px", width="100%", directed=True, cdn_resources="remote",
                  bgcolor="#ffffff", font_color="#1f2933")
    # Node ids are ints and every string is HTML-escaped: names/paths/signatures come from an untrusted repo.
    ids = {n: i for i, n in enumerate(nodes)}
    for n in nodes:
        d = G.nodes[n]
        label = d["name"] if d["kind"] != "method" else ".".join(d["qname"].split(".")[-2:])
        if n in numbers:
            label = f"[{numbers[n]}] {label}"
        tip = f"{d['qname']}\n{d['path']}:{d['start']}\n{d['signature'][:200]}"
        is_target = n in targets
        net.add_node(ids[n], label=html.escape(label), title=html.escape(tip), color={
            "background": KIND_COLOR.get(d["kind"], "#999"),
            "border": "#c92a2a" if is_target else KIND_COLOR.get(d["kind"], "#999")},
            borderWidth=4 if is_target else 1, size=22 if is_target else 14,
            shape="box" if d["kind"] in ("class", "file") else "dot")
    for u, v, k, guessed in subgraph_edges(G, nodes, extra_edges):
        net.add_edge(ids[u], ids[v], color=EDGE_COLOR[k], dashes=guessed or k == "CONTAINS",
                     title=k + (" (guessed)" if guessed else ""), width=2 if k == "CALLS" else 1)
    net.set_options("""{"physics": {"solver": "forceAtlas2Based",
      "forceAtlas2Based": {"gravitationalConstant": -60, "springLength": 110},
      "stabilization": {"iterations": 150}},
      "edges": {"arrows": {"to": {"enabled": true, "scaleFactor": 0.6}}, "smooth": {"type": "dynamic"}},
      "interaction": {"hover": true, "navigationButtons": false}}""")
    # Re-fit once physics settles and whenever the frame is resized (e.g. its tab becomes visible).
    fit = """<script>
(function () {
  function fit() { try { network.fit({animation: false}); } catch (e) {} }
  try { network.once("stabilizationIterationsDone", fit); } catch (e) {}
  window.addEventListener("resize", fit);
  setTimeout(fit, 400); setTimeout(fit, 1500);
})();
</script></body>"""
    return net.generate_html(notebook=False).replace("</body>", fit, 1)
