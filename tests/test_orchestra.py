import pytest

from orchestra.evaluate import compound_set
from orchestra.graph import build, run
from orchestra.roles import Planner, Researcher


@pytest.fixture(scope="module")
def index():
    from docagent.index import get_index
    return get_index()


def test_planner_splits_compound_questions():
    p = Planner()
    assert len(p.plan("¿Cómo agrego CORS? Además, ¿cómo ejecuto tareas en segundo plano?")) == 2
    assert len(p.plan("¿Cómo pruebo mi API? ¿Cómo leo variables de entorno? Y también ¿cómo sirvo archivos estáticos?")) == 3
    one = p.plan("¿Cómo permito que un frontend en otro dominio llame a mi API?")
    assert one == ["¿Cómo permito que un frontend en otro dominio llame a mi API?"]
    assert all(not s.startswith("¿¿") for s in p.plan("¿Qué es X en FastAPI? Además, ¿cómo uso Y en mi app?"))


def test_end_to_end_answers_each_part_and_flags_unanswerable(index):
    app = build(index)
    r = run(app, index, "¿Cómo permito que un frontend en otro dominio llame a mi API desde el navegador? "
                        "Además, ¿cómo integro FastAPI con Apache Kafka para consumir mensajes?")
    assert "tutorial/cors.md" in r["pages"]
    assert "Kafka" in r["answer"] and "No encontré" in r["answer"]
    assert r["agents"].count("researcher") == 2 and r["stop_reason"] == "done"


def test_step_budget_stops_cleanly(index):
    r = run(build(index, max_steps=2), index, "¿Cómo agrego CORS? Además, ¿cómo uso BackgroundTasks?")
    assert r["stop_reason"] == "step budget" and r["answer"]


def test_reviewer_sends_weak_parts_back_once(index):
    app = build(index, researcher=Researcher(index, min_coverage=1.1))   # nothing is ever good enough
    r = run(app, index, "¿Cómo agrego CORS a mi aplicación?")
    broadened = [e for e in r["trace"] if e["agent"] == "researcher" and e["broaden"]]
    assert r["revisions"] == 1 and len(broadened) == 1 and "No encontré" in r["answer"]


def test_dev_and_test_sets_do_not_share_base_questions():
    ids = lambda s: {p["id"] for it in compound_set(s) for p in it["parts"]}
    assert not ids("dev") & ids("test")


def test_llm_planner_uses_model_output_and_falls_back():
    from types import SimpleNamespace
    from orchestra.llm_roles import LLMPlanner

    class Fake:
        def __init__(self, text):
            self.messages = SimpleNamespace(create=lambda **kw: SimpleNamespace(content=[SimpleNamespace(text=text)]))
    good = LLMPlanner(client=Fake('["¿Cómo agrego CORS?", "¿Cómo uso tareas en segundo plano?"]'), model="m")
    assert len(good.plan("x y z")) == 2
    bad = LLMPlanner(client=Fake("not json"), model="m")
    assert bad.plan("¿Cómo agrego CORS? Además, ¿cómo uso tareas en segundo plano?") == \
        ["¿Cómo agrego CORS?", "¿Cómo uso tareas en segundo plano?"]
