"""Vector (fastembed, numpy) + keyword (BM25) index over code symbols, fused with RRF."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CACHE_DIR = os.environ.get("FASTEMBED_CACHE_PATH",
                           str(Path(__file__).resolve().parent.parent / ".cache" / "fastembed"))
EMBED_CHARS = 1200  # embedded prefix: name, signature, docstring, start of body (CPU cost ~ tokens)
RRF_K = 60

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STOP = {"self", "the", "a", "an", "of", "to", "in", "is", "and", "or", "for", "def", "return",
         "if", "else", "none", "true", "false", "import", "from", "class", "what", "where", "how",
         "does", "do", "which", "who", "are", "it", "this", "that", "with", "on", "be", "by", "as",
         "not", "cls", "args", "kwargs"}


def tokenize(text: str) -> list[str]:
    """Identifier-aware tokens: `getUserName`/`get_user_name` -> get, user, name (+ whole ident)."""
    out = []
    for ident in _IDENT.findall(text):
        low = ident.lower()
        parts = [p.lower() for chunk in ident.split("_") for p in _CAMEL.findall(chunk)]
        if len(parts) > 1 and low not in _STOP:
            out.append(low)
        out.extend(p for p in parts if p not in _STOP and len(p) > 1)
    return out


def chunk_text(d: dict) -> str:
    """Text embedded for one node: qualified name, path, signature, docstring, code."""
    if d["kind"] == "file":
        body = d["docstring"] or ""
    elif d["kind"] == "class":
        # Header + method signatures, not every method body (those are their own chunks).
        body = d["code"].split("\n    def ", 1)[0]
        sigs = re.findall(r"^\s+(?:async )?def (\w+\(.*?\))", d["code"], flags=re.M)
        body += "\nmethods: " + ", ".join(sigs)
    else:
        body = d["code"]
    return f"{d['qname']} ({d['kind']}) in {d['path']}\n{d['signature']}\n{d['docstring']}\n{body}"


@lru_cache(maxsize=1)
def get_embedder():
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from fastembed import TextEmbedding
    return TextEmbedding(EMBED_MODEL, cache_dir=CACHE_DIR)


def embed_passages(texts: list[str]) -> np.ndarray:
    # Sort by length so each batch pads to similar lengths (~2.5x faster on CPU), then restore order.
    texts = [t[:EMBED_CHARS] for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = list(get_embedder().passage_embed([texts[i] for i in order], batch_size=16))
    vecs = np.empty((len(texts), len(out[0])), dtype=np.float32)
    for pos, i in enumerate(order):
        vecs[i] = out[pos]
    return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)


def embed_query(text: str) -> np.ndarray:
    v = np.array(list(get_embedder().query_embed([text]))[0], dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


class HybridIndex:
    def __init__(self, ids: list[str], texts: list[str], vectors: np.ndarray):
        self.ids = ids
        self.vectors = vectors
        self.bm25 = BM25Okapi([tokenize(t) or ["_empty_"] for t in texts])

    def vector_search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        sims = self.vectors @ embed_query(query)
        top = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in top]

    def bm25_search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        toks = tokenize(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]

    def hybrid_search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        return rrf([self.vector_search(query, k), self.bm25_search(query, k)])[:k]


def rrf(rankings: list[list[tuple[str, float]]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])
