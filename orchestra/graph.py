"""Supervisor-led orchestration with LangGraph.

            ┌──────────── supervisor ◄───────────────────────────────┐
            │   (reads shared state, picks the next agent, enforces    │
            │    a step budget and at most one revision round)         │
            ▼                                                          │
   planner ─┘   researcher × N (parallel fan-out with Send) ──────────┤
                writer ───────────────────────────────────────────────┤
                reviewer ─────────────────────────────────────────────┘
                finalize ─► END   (drops any part the reviewer could not verify)

Agents never call each other; they only read and write the shared state, and the supervisor is
the single place where control flow is decided. That keeps every run explainable from its trace.
"""
from __future__ import annotations

import json
import operator
import time
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from rageval.generate import ABSTAIN

from .roles import Planner, Researcher, Reviewer, Writer


def merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    question: str
    plan: list[str]
    findings: Annotated[dict, merge]
    targets: list[list]            # [sub, broaden] pairs for the next research fan-out
    parts: dict
    answer: str
    source_ids: list[str]
    review: dict
    revisions: int
    steps: int
    next: str
    stop_reason: str
    trace: Annotated[list, operator.add]


def build(index, planner=None, researcher=None, writer=None, reviewer=None, max_steps: int = 12,
          max_revisions: int = 1):
    planner = planner or Planner()
    researcher = researcher or Researcher(index)
    writer = writer or Writer(index)
    reviewer = reviewer or Reviewer(index)

    def ev(agent, **kw):
        return {"agent": agent, "t": round(time.perf_counter(), 4), **kw}

    def supervisor(s: State) -> dict:
        steps = s.get("steps", 0) + 1
        if steps > max_steps:
            return {"steps": steps, "next": "finalize", "stop_reason": "step budget",
                    "trace": [ev("supervisor", decision="finalize", why="step budget")]}
        plan, findings = s.get("plan"), s.get("findings") or {}
        if not plan:
            nxt, why, upd = "planner", "no plan yet", {}
        elif missing := [p for p in plan if p not in findings]:
            nxt, why, upd = "research", f"{len(missing)} part(s) without evidence", {"targets": [[p, False] for p in missing]}
        elif s.get("answer") is None:
            nxt, why, upd = "writer", "evidence ready", {}
        elif s.get("review") is None:
            nxt, why, upd = "reviewer", "draft ready", {}
        else:
            retry = [p for p, v in s["review"].items() if not v["ok"] and v.get("retry")]
            if retry and s.get("revisions", 0) < max_revisions:
                nxt, why = "research", f"reviewer sent back {len(retry)} part(s)"
                upd = {"targets": [[p, True] for p in retry], "revisions": s.get("revisions", 0) + 1,
                       "answer": None, "review": None}
            else:
                nxt, why, upd = "finalize", "review done", {"stop_reason": "done"}
        return {"steps": steps, "next": nxt, **upd, "trace": [ev("supervisor", decision=nxt, why=why)]}

    def route(s: State):
        if s["next"] == "research":
            return [Send("researcher", {"sub": sub, "broaden": b}) for sub, b in s["targets"]]
        return s["next"]

    def plan_node(s: State) -> dict:
        plan = planner.plan(s["question"])
        return {"plan": plan, "trace": [ev("planner", plan=plan)]}

    def research_node(task: dict) -> dict:
        t0 = time.perf_counter()
        r = researcher.research(task["sub"], broaden=task["broaden"])
        return {"findings": {task["sub"]: r},
                "trace": [ev("researcher", sub=task["sub"], broaden=task["broaden"], found=r["found"],
                             pages=[h["page"] for h in r["hits"]], ms=round((time.perf_counter() - t0) * 1000, 1))]}

    def write_node(s: State) -> dict:
        answer, ids, parts = writer.write(s["plan"], s["findings"])
        return {"answer": answer, "source_ids": ids, "parts": parts, "trace": [ev("writer", n_sources=len(ids))]}

    def review_node(s: State) -> dict:
        v = reviewer.review(s["plan"], s["parts"], s["findings"])
        return {"review": v, "trace": [ev("reviewer", verdicts={k: (x["ok"], x["why"]) for k, x in v.items()})]}

    def finalize(s: State) -> dict:
        parts, review = dict(s.get("parts") or {}), s.get("review") or {}
        dropped = []
        for sub, v in review.items():
            if not v["ok"] and ABSTAIN not in parts.get(sub, ""):
                parts[sub] = f"{sub} {ABSTAIN}"; dropped.append(sub)
        plan = s.get("plan") or []
        answer = "\n\n".join(parts.get(p, f"{p} {ABSTAIN}") for p in plan) if parts else ABSTAIN
        return {"answer": answer, "parts": parts, "trace": [ev("finalize", dropped=dropped)]}

    g = StateGraph(State)
    for name, fn in (("supervisor", supervisor), ("planner", plan_node), ("researcher", research_node),
                     ("writer", write_node), ("reviewer", review_node), ("finalize", finalize)):
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route, ["planner", "researcher", "writer", "reviewer", "finalize"])
    for n in ("planner", "researcher", "writer", "reviewer"):
        g.add_edge(n, "supervisor")
    g.add_edge("finalize", END)
    return g.compile()


def run(app, index, question: str, trace_dir: Path | None = None) -> dict:
    t0 = time.perf_counter()
    s = app.invoke({"question": question, "findings": {}, "trace": [], "revisions": 0, "steps": 0},
                   {"recursion_limit": 60})
    out = {"id": uuid.uuid4().hex[:8], "question": question, "plan": s.get("plan"), "answer": s["answer"],
           "pages": list(dict.fromkeys(index.read(i)["page"] for n, i in enumerate(s.get("source_ids") or [], 1)
                                         if f"[{n}]" in s["answer"])),
           "sources": [index.read(i)["text"] for i in s.get("source_ids") or []],
           "review": s.get("review"), "revisions": s.get("revisions", 0), "steps": s.get("steps"),
           "stop_reason": s.get("stop_reason"), "ms": round((time.perf_counter() - t0) * 1000, 1),
           "agents": [e["agent"] for e in s["trace"]], "trace": s["trace"]}
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)
        with open(trace_dir / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in out.items() if k != "sources"}, ensure_ascii=False) + "\n")
    return out
