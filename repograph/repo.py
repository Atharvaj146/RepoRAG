"""Index a GitHub repo (zero LLM calls) and load it back from disk."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass

import networkx as nx
import numpy as np

from .graph import build_graph, graph_stats, load_graph, save_graph
from .index import EMBED_MODEL, HybridIndex, chunk_text, embed_passages
from .ingest import DATA_DIR, download_repo, parse_github_url, resolve_sha

INDEX_VERSION = 2
Progress = Callable[[str, float], None]


@dataclass
class Repo:
    key: str
    url: str
    sha: str
    G: nx.MultiDiGraph
    index: HybridIndex
    readme: str
    stats: dict

    def github_link(self, path: str, line: int | None = None) -> str:
        base = f"{self.url}/blob/{self.sha}/{path}"
        return f"{base}#L{line}" if line else base


def _indexable(G: nx.MultiDiGraph) -> list[str]:
    return [n for n, d in G.nodes(data=True) if d["kind"] != "file" or d["docstring"]]


def load_or_index(url: str, progress: Progress | None = None) -> Repo:
    progress = progress or (lambda msg, frac: None)
    owner, name, ref = parse_github_url(url)
    progress("Resolving commit", 0.02)
    sha = resolve_sha(owner, name, ref)
    key = f"{owner}__{name}@{sha[:12]}"
    out = DATA_DIR / key
    meta_path = out / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text())["version"] == INDEX_VERSION:
        progress("Loading cached index", 0.5)
        return _load(out)

    t0 = time.time()
    progress("Downloading zip", 0.05)
    src = download_repo(url, sha)
    if not src.files:
        raise ValueError("No Python files found in this repo.")
    progress(f"Parsing {len(src.files)} Python files", 0.2)
    G = build_graph(src.files)
    ids = _indexable(G)
    progress(f"Embedding {len(ids)} symbols (CPU)", 0.35)
    vecs = embed_passages([chunk_text(G.nodes[n]) for n in ids])

    meta = {"version": INDEX_VERSION, "key": key, "url": src.url, "sha": sha,
            "embed_model": EMBED_MODEL, "n_files": len(src.files), "index_seconds": 0.0,
            "stats": graph_stats(G)}
    out.mkdir(parents=True, exist_ok=True)
    save_graph(G, out / "graph.json", meta)
    np.save(out / "vectors.npy", vecs)
    (out / "ids.json").write_text(json.dumps(ids))
    meta["index_seconds"] = round(time.time() - t0, 1)
    meta_path.write_text(json.dumps(meta, indent=2))
    progress("Done", 1.0)
    return _load(out)


def _load(out) -> Repo:
    meta = json.loads((out / "meta.json").read_text())
    G = load_graph(out / "graph.json")
    ids = json.loads((out / "ids.json").read_text())
    vecs = np.load(out / "vectors.npy")
    index = HybridIndex(ids, [chunk_text(G.nodes[n]) for n in ids], vecs)
    readme = json.loads((out / "source.json").read_text(encoding="utf-8")).get("readme", "")
    return Repo(meta["key"], meta["url"], meta["sha"], G, index, readme, meta)
