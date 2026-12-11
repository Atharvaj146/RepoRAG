"""Answer correctness (LLM judge, 0/1/2) for selected modes. Resumable: every LLM call is cached on disk,
and the run stops cleanly when the daily free quota is hit; re-run the same command later to continue.

    python -m eval.run_answers --name NAME [--modes A D]

Writes results/<NAME>/{answers.jsonl, answers_summary.json, answers_config.json}.
One judge call grades both modes' answers for a question (blind, order shuffled per question).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from statistics import mean, median

from repograph import llm
from repograph.answer import answer

from .common import RELATIONSHIP, RESULTS, TYPES, load_questions, load_repos, run_metadata

JUDGE_SYSTEM = """You grade answers to questions about a Python code repository.
You get the question, a REFERENCE written by a human who verified it against the source code (the relevant
symbols and evidence), and several candidate answers. Grade each candidate independently:
  2 = correct: the main claim matches the reference and it names the key symbols/steps, no important false claims
  1 = partially correct: some right symbols or steps, but misses important ones or contains a notable error
  0 = wrong, mostly unsupported, or says "not found" although the reference has an answer
Extra correct detail beyond the reference is fine. Do not reward length or confidence.
Keep each reason under 25 words. Reply with JSON only: {"answer_1": {"score": 0, "reason": "..."}, "answer_2": {"score": 0, "reason": "..."}}"""


def judge(q: dict, answers: list[str]) -> list[dict]:
    ref = f"Relevant symbols: {', '.join(q['gold'])}\nEvidence: {q['evidence']}"
    cands = "\n\n".join(f"### answer_{i + 1}\n{a}" for i, a in enumerate(answers))
    text, model = llm.chat([{"role": "system", "content": JUDGE_SYSTEM},
                            {"role": "user", "content": f"Question: {q['question']}\n\nREFERENCE:\n{ref}\n\n{cands}"}],
                           max_tokens=3000)
    m = re.search(r"\{.*\}", text, flags=re.S)
    data = json.loads(m.group(0)) if m else {}
    out = []
    for i in range(len(answers)):
        g = data.get(f"answer_{i + 1}", {})
        score = g.get("score")
        out.append({"score": int(score) if str(score) in ("0", "1", "2") else None,
                    "reason": str(g.get("reason", ""))[:300], "judge_model": model})
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--modes", nargs="+", default=["A", "D"])
    p.add_argument("--pause", type=float, default=3.5, help="seconds between uncached calls (free tier: 20/min)")
    args = p.parse_args(argv)

    out = RESULTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "answers.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    (out / "answers_config.json").write_text(json.dumps(run_metadata() | {
        "kind": "answers", "modes": args.modes, "judge": "same free OpenRouter model list, blind + shuffled",
        "updated": datetime.now(UTC).isoformat(timespec="seconds")}, indent=2))

    repos = load_repos()
    calls = 0
    try:
        for q in load_questions():
            if q["id"] in done:
                continue
            repo, retriever = repos[q["repo"]]
            rec = {"id": q["id"], "repo": q["repo"], "type": q["type"], "modes": {}}
            for mode in args.modes:
                a = answer(repo, retriever, q["question"], mode=mode)
                cached = llm.LAST_CACHED
                calls += not cached
                rec["modes"][mode] = {"text": a.text, "model": a.model, "seconds": a.seconds, "cached": cached,
                                      "strategy": a.retrieved.strategy}
                if not cached:
                    time.sleep(args.pause)
            # Blind judging: order of modes shuffled deterministically per question.
            order = sorted(args.modes, key=lambda m: hashlib.md5(f"{q['id']}{m}".encode()).hexdigest())
            grades = judge(q, [rec["modes"][m]["text"] for m in order])
            calls += not llm.LAST_CACHED
            for m, g in zip(order, grades, strict=True):
                rec["modes"][m] |= g
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            done[q["id"]] = rec
            print(f"{q['id']:7s} " + "  ".join(f"{m}={rec['modes'][m]['score']}" for m in args.modes), flush=True)
            if not llm.LAST_CACHED:
                time.sleep(args.pause)
    except llm.LLMError as e:  # daily quota, or every model failing: keep what is done, resume later
        print(f"STOPPED: {str(e)[:500]}\nRe-run the same command later to resume ({len(done)}/36 done).")
    print(f"uncached LLM calls this run: {calls}")

    rows = list(done.values())
    summary = {"n_questions_done": len(rows), "modes": {}}
    for m in args.modes:
        scored = [r for r in rows if r["modes"][m].get("score") is not None]
        groups = {"all": scored, "relationship": [r for r in scored if r["type"] in RELATIONSHIP]}
        groups.update({t: [r for r in scored if r["type"] == t] for t in TYPES})
        uncached = [r["modes"][m]["seconds"] for r in rows if not r["modes"][m]["cached"]]
        summary["modes"][m] = {
            g: {"n": len(rs), "mean_score": round(mean(r["modes"][m]["score"] for r in rs), 3),
                "pct_correct(2)": round(mean(r["modes"][m]["score"] == 2 for r in rs), 3)}
            for g, rs in groups.items() if rs}
        if uncached:
            summary["modes"][m]["answer_latency_s_median"] = round(median(uncached), 1)
    (out / "answers_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({m: summary["modes"][m].get("all") for m in args.modes}))


if __name__ == "__main__":
    main()
