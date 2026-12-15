# AGENTS.md

- Code in `orchestra/`, tests in `tests/`, evaluation in `orchestra/evaluate.py`.
- Agents never call each other: they read and write the shared LangGraph state; only `supervisor` in `graph.py` decides what runs next. Keep it that way.
- Run `pytest -q` before committing and `python -m orchestra.evaluate` after changing any role; update the README table from `evals/output/report.md`.
- Tune only on the dev compound set; never pick settings by looking at test.
