"""Optional LLM-backed planner (Anthropic Messages API). Swap it in with build(index, planner=LLMPlanner()).
Model id comes from ORCHESTRA_MODEL; falls back to the heuristic planner on any error or bad output."""
from __future__ import annotations

import json
import os

from .roles import Planner

PROMPT = """Divide la pregunta del usuario en sub-preguntas independientes, cada una respondible por separado.
No inventes partes nuevas. Responde SOLO con una lista JSON de strings.

Pregunta: {q}"""


class LLMPlanner(Planner):
    def __init__(self, client=None, model: str | None = None, max_parts: int = 4):
        super().__init__(max_parts)
        self.client, self.model = client, model or os.environ.get("ORCHESTRA_MODEL")

    def plan(self, question: str) -> list[str]:
        try:
            if self.client is None:
                import anthropic
                self.client = anthropic.Anthropic()
            r = self.client.messages.create(model=self.model, max_tokens=300,
                                            messages=[{"role": "user", "content": PROMPT.format(q=question)}])
            parts = json.loads(r.content[0].text)
            parts = [p.strip() for p in parts if isinstance(p, str) and len(p.split()) >= 3]
            return parts[: self.max_parts] or super().plan(question)
        except Exception:
            return super().plan(question)
