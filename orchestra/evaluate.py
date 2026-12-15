"""Evaluation: compound questions (2-3 parts, some with a part the docs cannot answer) built from
rag-eval-es's gold set. Dev questions come only from dev base questions (odd ids), test only from
test ones (even ids), so tuning never sees test material.

Systems compared on the same index:
  single-pass        one search for the whole question, k=5, up to 3 cited sentences (rag-eval-es style)
  single-pass-big    same with k=10 and up to 6 sentences (does more budget alone fix it?)
  multi-agent        planner -> parallel researchers -> writer, no reviewer
  multi-agent+review the full system: reviewer sends weak parts back once, drops unverifiable ones
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

from rageval import grounding
from rageval.generate import ABSTAIN, extractive
from rageval.pipeline import ROOT as RAG_ROOT

from .graph import build, run
from .roles import Planner, Researcher, Reviewer, Writer

OUT = Path(__file__).resolve().parents[1] / "evals" / "output"
JOIN2 = ["{a} Además, {b}", "{a} Y también {b}", "{a} Por otro lado, {b}"]
JOIN3 = "{a} {b} Además, {c}"


def _low(q: str) -> str:
    return q[0] + q[1].lower() + q[2:] if q.startswith("¿") else q[0].lower() + q[1:]


def compound_set(split: str) -> list[dict]:
    base = [json.loads(l) for l in open(RAG_ROOT / "data" / "qa_gold.jsonl", encoding="utf-8")]
    par = 1 if split == "dev" else 0
    ans = [b for b in base if b["id"].startswith("q") and int(b["id"][1:]) % 2 == par]
    una = [b for b in base if b["id"].startswith("u") and int(b["id"][1:]) % 2 == par]
    items = []
    for i in range(0, 16, 2):                      # 8 pairs of answerable parts
        a, b = ans[i], ans[i + 1]
        items.append([a, b])
    for i in range(0, 12, 3):                      # 4 triples
        items.append([ans[(i + 3) % 20], ans[(i + 8) % 20], ans[(i + 13) % 20]])
    for j, u in enumerate(una + una[:1]):          # 4 pairs with an unanswerable part
        items.append([ans[(5 * j + 2) % 20], u])
    out = []
    for n, parts in enumerate(items):
        if len(parts) == 2:
            q = JOIN2[n % 3].format(a=parts[0]["question"], b=_low(parts[1]["question"]))
        else:
            q = JOIN3.format(a=parts[0]["question"], b=parts[1]["question"], c=_low(parts[2]["question"]))
        out.append({"id": f"{split}-{n:02d}", "question": q,
                    "parts": [{"id": p["id"], "gold": p["gold"], "expect": p["expect"]} for p in parts]})
    return out


def score(item: dict, answer: str, pages: list[str], sources: list[str], ms: float, calls: int) -> dict:
    ansp = [p for p in item["parts"] if p["gold"]]
    unp = [p for p in item["parts"] if not p["gold"]]
    page_hit = [any(g in pages for g in p["gold"]) for p in ansp]
    term_hit = [p["expect"].lower() in answer.lower() for p in ansp]
    whole_abstain = answer.strip() == ABSTAIN
    claims = "\n\n".join(x for x in answer.split("\n\n") if ABSTAIN not in x)   # refusals make no claim
    g = grounding.check(claims, sources) if sources and claims.strip() else {"grounded_ratio": 1.0}
    return {"id": item["id"], "parts_found": sum(page_hit) / len(ansp), "terms_found": sum(term_hit) / len(ansp),
            "all_parts_found": all(page_hit), "unanswerable_flagged": (ABSTAIN in answer) if unp else None,
            "whole_abstain": whole_abstain, "grounded": g["grounded_ratio"], "ms": ms, "calls": calls}


def single_pass(index, q: str, k: int, sents: int):
    t0 = time.perf_counter()
    hits = index.search(q, k=k)
    srcs = [index.read(h["id"])["text"] for h in hits]
    ans = extractive(q, srcs, dense=index.embedder, max_sentences=sents)
    if ans != ABSTAIN and grounding.check(ans, srcs)["verdict"] != "pass":
        ans = ABSTAIN
    cited = [hits[n - 1]["page"] for n in sorted({int(x) for x in re.findall(r"\[(\d+)\]", ans)}) if n <= len(hits)]
    return ans, cited, srcs, (time.perf_counter() - t0) * 1000, 1


def summarize(rows: list[dict]) -> dict:
    un = [r["unanswerable_flagged"] for r in rows if r["unanswerable_flagged"] is not None]
    return {"n": len(rows),
            "parts_found": round(statistics.mean(r["parts_found"] for r in rows), 3),
            "all_parts_found": round(statistics.mean(r["all_parts_found"] for r in rows), 3),
            "expected_terms": round(statistics.mean(r["terms_found"] for r in rows), 3),
            "unanswerable_part_flagged": round(sum(un) / len(un), 3) if un else None,
            "whole_answer_refused": round(statistics.mean(r["whole_abstain"] for r in rows), 3),
            "grounded": round(statistics.mean(r["grounded"] for r in rows), 3),
            "p50_ms": round(statistics.median(r["ms"] for r in rows), 1),
            "agent_calls": round(statistics.mean(r["calls"] for r in rows), 2)}


def eval_system(name: str, index, items, min_cov=0.1, sents=2, revisions=1, trace_dir=None) -> tuple[dict, list]:
    rows = []
    if name.startswith("single-pass"):
        k, s = (10, 6) if name.endswith("big") else (5, 3)
        for it in items:
            a, pages, srcs, ms, calls = single_pass(index, it["question"], k, s)
            rows.append(score(it, a, pages, srcs, ms, calls))
    else:
        app = build(index, researcher=Researcher(index, min_coverage=min_cov), writer=Writer(index, max_sentences=sents),
                    max_revisions=revisions if name.endswith("review") else 0)
        for it in items:
            r = run(app, index, it["question"], trace_dir)
            calls = sum(1 for a in r["agents"] if a in ("planner", "researcher", "writer", "reviewer"))
            rows.append(score(it, r["answer"], r["pages"], r["sources"], r["ms"], calls))
    return summarize(rows), rows


def main():
    from docagent.index import get_index
    index = get_index()
    dev, test = compound_set("dev"), compound_set("test")
    OUT.mkdir(parents=True, exist_ok=True)
    # tune the multi-agent knobs on dev only
    best, best_cfg = None, None
    for mc in (0.05, 0.1, 0.2, 0.3):
        for s in (1, 2, 3):
            m, _ = eval_system("multi-agent+review", index, dev, mc, s)
            util = m["parts_found"] + m["expected_terms"] + (m["unanswerable_part_flagged"] or 0) + m["grounded"]
            if best is None or util > best:
                best, best_cfg = util, (mc, s)
    mc, s = best_cfg
    res = {"tuned_on_dev": {"min_coverage": mc, "max_sentences_per_part": s}, "dev": {}, "test": {}}
    trace = OUT / "traces_test"
    if (trace / "runs.jsonl").exists():
        (trace / "runs.jsonl").unlink()
    for split, items in (("dev", dev), ("test", test)):
        for name in ("single-pass", "single-pass-big", "multi-agent", "multi-agent+review"):
            m, rows = eval_system(name, index, items, mc, s, trace_dir=trace if (split == "test" and name == "multi-agent+review") else None)
            res[split][name] = m
    (OUT / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    (OUT / "compound_test.jsonl").write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in test) + "\n")
    L = ["# agent-orchestra evaluation", "", f"Tuned on dev: min_coverage={mc}, max_sentences_per_part={s}. "
         f"{len(test)} compound test questions (8 pairs, 4 triples, 4 with a part the docs cannot answer).", "",
         "| system | parts found (gold page cited) | all parts found | expected terms | unanswerable part flagged | whole answer refused | grounded | p50 ms | agent calls |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, m in res["test"].items():
        L.append(f"| {name} | {m['parts_found']} | {m['all_parts_found']} | {m['expected_terms']} | {m['unanswerable_part_flagged']} | "
                 f"{m['whole_answer_refused']} | {m['grounded']} | {m['p50_ms']} | {m['agent_calls']} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
