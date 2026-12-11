"""Retrieval ablation A-D: Recall@5/@10 of gold symbols, router accuracy, retrieval latency. Zero LLM calls.

    python -m eval.run_retrieval [--name NAME]

Writes results/<NAME>/{config.json, retrieval.jsonl, retrieval_summary.json}.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from statistics import mean, median

from repograph.index import EMBED_MODEL, embed_query
from repograph.retrieve import MODES

from .common import RELATIONSHIP, RESULTS, TYPES, load_questions, load_repos, run_metadata

K = 10


def recall(ranked: list[str], gold: list[str], k: int) -> float:
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def summarize(rows: list[dict]) -> dict:
    out = {}
    for mode in MODES:
        mr = [r for r in rows if r["mode"] == mode]
        groups = {"all": mr, "relationship": [r for r in mr if r["type"] in RELATIONSHIP]}
        groups.update({t: [r for r in mr if r["type"] == t] for t in TYPES})
        out[mode] = {g: {"n": len(rs), "recall@5": round(mean(r["recall@5"] for r in rs), 4),
                         "recall@10": round(mean(r["recall@10"] for r in rs), 4)}
                     for g, rs in groups.items() if rs}
        out[mode]["latency_ms_median"] = round(median(r["ms"] for r in mr), 1)
        out[mode]["latency_ms_p95"] = round(sorted(r["ms"] for r in mr)[int(0.95 * (len(mr) - 1))], 1)
    d = [r for r in rows if r["mode"] == "D"]
    out["router_accuracy"] = round(mean(r["strategy"] == r["type"] for r in d), 4)
    out["router_confusions"] = [f"{r['id']}: {r['type']} -> {r['strategy']}" for r in d if r["strategy"] != r["type"]]
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=datetime.now().strftime("%Y%m%d-%H%M") + "-retrieval")
    args = p.parse_args(argv)

    repos = load_repos()
    embed_query("warm up")  # load the ONNX model before timing
    rows = []
    for q in load_questions():
        repo, retriever = repos[q["repo"]]
        for mode in MODES:
            t0 = time.perf_counter()
            r = retriever.retrieve(q["question"], mode=mode, k=K)
            ms = (time.perf_counter() - t0) * 1000
            rows.append({"id": q["id"], "repo": q["repo"], "type": q["type"], "mode": mode,
                         "strategy": r.strategy, "recall@5": recall(r.ranked, q["gold"], 5),
                         "recall@10": recall(r.ranked, q["gold"], 10), "ms": round(ms, 1),
                         "ranked": r.ranked, "missed@10": [g for g in q["gold"] if g not in r.ranked[:K]]})

    out = RESULTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    config = run_metadata() | {"kind": "retrieval", "k": K, "modes": list(MODES), "embed_model": EMBED_MODEL,
                               "n_questions": len(load_questions()),
                               "started": datetime.now(UTC).isoformat(timespec="seconds")}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    with open(out / "retrieval.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarize(rows)
    (out / "retrieval_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved {out}")
    for mode in MODES:
        s = summary[mode]
        print(f"{mode}: R@5 all={s['all']['recall@5']:.3f} rel={s['relationship']['recall@5']:.3f} | "
              + " ".join(f"{t}={s[t]['recall@5']:.2f}" for t in TYPES) + f" | {s['latency_ms_median']}ms")
    print("router accuracy:", summary["router_accuracy"], summary["router_confusions"])


if __name__ == "__main__":
    main()
