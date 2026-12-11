"""Render results/<run>/ into the README results block (between RESULTS markers). No numbers are typed by hand.

    python -m eval.report --name NAME
"""

from __future__ import annotations

import argparse
import json
import sys

from .common import RESULTS, ROOT, TYPES

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
MODE_NAMES = {"A": "A · vector only", "B": "B · hybrid (vector + BM25)", "C": "C · hybrid + graph expansion",
              "D": "D · C + router (full system)"}


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def render(name: str) -> str:
    run = RESULTS / name
    cfg = json.loads((run / "config.json").read_text())
    r = json.loads((run / "retrieval_summary.json").read_text())
    n_q = cfg["n_questions"]
    n_rel = r["D"]["relationship"]["n"]
    a_rel, d_rel = r["A"]["relationship"]["recall@5"], r["D"]["relationship"]["recall@5"]
    a_exp, d_exp = r["A"]["explain"]["recall@5"], r["D"]["explain"]["recall@5"]
    verdict = "hurts" if d_exp < a_exp - 0.02 else "helps" if d_exp > a_exp + 0.02 else "makes no difference"
    lines = [
        f"> **Finding:** on relationship questions (callers / impact / flow), Recall@5 goes from **{pct(a_rel)}** "
        f"with vector-only RAG to **{pct(d_rel)}** with the code graph + router. On open-ended *explain* "
        f"questions the graph {verdict} ({pct(a_exp)} → {pct(d_exp)}).",
        "",
        f"Run [`results/{name}/`](results/{name}/) · code commit `{cfg['git_commit'][:7]}` · {n_q} hand-checked "
        f"questions over 2 pinned repos (`psf/requests`, `pallets/click`) · {n_rel} are relationship questions "
        "(callers / impact / flow).",
        "",
        "**Retrieval: share of the gold symbols found in the top-k results** (zero LLM calls; deterministic)",
        "",
        "| Mode | Recall@5 all | Recall@10 all | **Recall@5 relationship** | Recall@10 relationship | "
        + " | ".join(f"R@5 {t}" for t in TYPES) + " | median retrieval |",
        "|---|---|---|---|---|" + "---|" * len(TYPES) + "---|",
    ]
    for m in "ABCD":
        s = r[m]
        lines.append(f"| {MODE_NAMES[m]} | {pct(s['all']['recall@5'])} | {pct(s['all']['recall@10'])} | "
                     f"**{pct(s['relationship']['recall@5'])}** | {pct(s['relationship']['recall@10'])} | "
                     + " | ".join(pct(s[t]["recall@5"]) for t in TYPES) + f" | {s['latency_ms_median']:.0f} ms |")
    lines += ["", f"Router accuracy (mode D strategy = question type): **{pct(r['router_accuracy'])}** "
                  f"({len(r['router_confusions'])} misrouted: {', '.join(r['router_confusions'])})."]

    ans_path = run / "answers_summary.json"
    if ans_path.exists():
        a = json.loads(ans_path.read_text())
        modes = list(a["modes"])
        n_done = a["n_questions_done"]
        lines += ["", f"**Answer correctness: LLM judge, 0 / 1 / 2 against the hand-checked reference** "
                      f"({n_done}/{n_q} questions; blind, order shuffled; same free model family judges)", "",
                  "| Mode | mean score all | fully correct (2) all | **mean score relationship** | "
                  + " | ".join(f"{t}" for t in TYPES) + " | median answer latency |",
                  "|---|---|---|---|" + "---|" * len(TYPES) + "---|"]
        for m in modes:
            s = a["modes"][m]
            lat = s.get("answer_latency_s_median")
            lines.append(f"| {MODE_NAMES[m]} | {s['all']['mean_score']:.2f} | {pct(s['all']['pct_correct(2)'])} | "
                         f"**{s['relationship']['mean_score']:.2f}** | "
                         + " | ".join(f"{s[t]['mean_score']:.2f}" if t in s else "–" for t in TYPES)
                         + f" | {f'{lat:.0f} s' if lat else '–'} |")
        if n_done < n_q:
            ids = [json.loads(x)["id"] for x in (run / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
            lines += ["", f"⚠️ **Partial run:** only {n_done} of {n_q} questions judged so far "
                          f"({', '.join(ids)}); the free tier allows ~50 LLM calls/day and the run resumes daily. "
                          "These are not yet representative of all question types."]
    else:
        lines += ["", "_Answer-correctness run not finished yet (free-tier daily quota)._"]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    args = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    block = render(args.name)
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START in text:
        head, rest = text.split(START, 1)
        text = head + START + "\n" + block + "\n" + END + rest.split(END, 1)[1]
    readme.write_text(text, encoding="utf-8")
    print(block)


if __name__ == "__main__":
    main()
