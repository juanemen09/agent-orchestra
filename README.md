# agent-orchestra

A supervisor-led multi-agent system for questions that have several parts. A **planner** splits the question, **researchers** run in parallel (one per part), a **writer** answers each part with citations, and a **reviewer** checks every part against its evidence and sends weak ones back for a second, broader search. The **supervisor** is the only place where control flow is decided, so every run can be explained from its trace.

It works over the same Spanish FastAPI documentation index as [rag-eval-es](https://github.com/juanemen09/rag-eval-es) and [DocAgent](https://github.com/juanemen09/docagent), which makes the comparison with single-pass RAG direct.

```
            ┌──────────── supervisor ◄─────────────────────────┐
            ▼        (step budget, at most one revision)        │
   planner ─┘   researcher × N  (parallel fan-out, LangGraph Send) ─┤
                writer ─────────────────────────────────────────┤
                reviewer ───────────────────────────────────────┘
                finalize ─► END  (drops any part the reviewer could not verify)
```

## Results

16 compound test questions (8 with two parts, 4 with three, 4 where one part is not in the docs), built from rag-eval-es's gold set. Dev and test come from disjoint base questions; the two knobs were tuned on dev only. Full numbers in [`evals/output/report.md`](evals/output/report.md), one JSON trace per test run in `evals/output/traces_test/`.

| System | Parts found (gold page cited) | All parts found | p50 latency |
|---|---|---|---|
| Single-pass RAG (k=5) | 57% | 31% | 9 ms |
| Single-pass with double budget (k=10) | 63% | 38% | 14 ms |
| Multi-agent, no reviewer | 81% | 56% | 27 ms |
| **Multi-agent + reviewer** | **87%** | **69%** | 25 ms |

Every claim in every system's answer passed the lexical groundedness check (refusals excluded).

### What the evaluation showed
- **Decomposition is what helps, not budget.** Doubling the single-pass budget moved "all parts found" from 31% to 38%; splitting the question moved it to 56%.
- **The reviewer earns its cost on test** (56% → 69% of questions fully answered) by sending weak parts back for a broader search. On dev it changed nothing, so its gain is real but small-sample.
- **Unanswerable parts are the weak spot.** The system flagged them on all dev questions but only 1 of 4 on test (it caught nothing for rate limiting, error reporting to a third-party service, or a pricing question). Detection relies on names the docs never mention; parts phrased with common words slip through. The same weakness shows in DocAgent.
- **Expected-term recall is low (26% on test).** Answers are extractive (copied sentences), so they often cite the right page without the exact API name. Dev could not separate 2 vs 3 sentences per part, so I kept the shorter answers.

## Run it

```bash
pip install -r requirements.txt
pytest -q                       # 6 tests
python -m orchestra.evaluate    # tunes on dev, reports on test, writes evals/output/
```

```python
from docagent.index import get_index
from orchestra.graph import build, run
idx = get_index()
r = run(build(idx), idx, "¿Cómo agrego CORS? Además, ¿cómo ejecuto una tarea después de responder?")
print(r["answer"]); print(r["agents"])   # supervisor, planner, researcher, researcher, writer, reviewer, ...
```

LLM planner: `build(idx, planner=LLMPlanner())` with `ANTHROPIC_API_KEY` and `ORCHESTRA_MODEL` set. It falls back to the heuristic planner on any error or malformed output. It is only tested with a stub client here.

## Layout

```
orchestra/roles.py      Planner, Researcher, Writer, Reviewer (deterministic defaults)
orchestra/graph.py      LangGraph supervisor, parallel fan-out with Send, budget, revision round, traces
orchestra/llm_roles.py  optional LLM planner with fallback
orchestra/evaluate.py   compound question builder, baselines, metrics, dev tuning
```

## Limits
- Small evaluation (16 test questions) on one documentation corpus; numbers show direction, not precision.
- Default roles are deterministic; an LLM writer would raise expected-term recall but needs the groundedness gate kept in front of it.
- The planner splits on question marks and connectors ("además", "y también", "por otro lado"); questions joined without them stay as one part.

MIT License.
