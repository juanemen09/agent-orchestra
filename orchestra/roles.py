"""The specialist agents. Each role is a small object with one job; the default versions are
deterministic so the whole system can be tested and evaluated offline. LLM versions of the planner
and writer can be swapped in (see llm_roles.py)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from rageval import grounding
from rageval.generate import ABSTAIN, extractive

SPLIT = re.compile(r"\?\s*|;\s*|\.\s+(?=[A-ZÁÉÍÓÚ¿])|\s+(?:además|también|por otro lado|y aparte),?\s+"
                   r"|,?\s+y\s+(?=(?:cómo|qué|cuál|cuándo|dónde|por qué|para qué)\b)", re.I)
LEAD = re.compile(r"^(?:y|e|además|también|por otro lado|aparte)[,\s]+", re.I)


@dataclass
class Planner:
    """Splits a compound question into self-contained sub-questions."""
    max_parts: int = 4

    def plan(self, question: str) -> list[str]:
        parts = []
        for p in SPLIT.split(question):
            p = LEAD.sub("", (p or "").strip(" ¿?,.;")).strip(" ¿?,.;")
            if len(p.split()) >= 3:
                parts.append(f"¿{p[0].upper()}{p[1:]}?")
        return parts[: self.max_parts] or [question]


@dataclass
class Researcher:
    """Finds evidence for one sub-question. On a second pass ('broaden') it searches deeper and
    also tries the query without its question words, which helps when phrasing is unusual."""
    index: object
    k: int = 3
    min_coverage: float = 0.1

    def research(self, sub: str, broaden: bool = False) -> dict:
        unknown = self.index.unknown_names(sub)
        hits = self.index.search(sub, k=self.k * (2 if broaden else 1))
        if broaden:
            alt = re.sub(r"^¿?\s*(cómo|qué|cuál|cuándo|dónde|por qué|para qué)\s+", "", sub, flags=re.I)
            seen = {h["id"] for h in hits}
            hits += [h for h in self.index.search(alt, k=self.k) if h["id"] not in seen]
            hits.sort(key=lambda h: -h["coverage"])
        found = bool(hits) and not unknown and hits[0]["coverage"] >= self.min_coverage
        return {"sub": sub, "found": found, "unknown_names": unknown, "broadened": broaden,
                "hits": [{k: h[k] for k in ("id", "page", "section", "coverage")} for h in hits[: self.k + 1]]}


@dataclass
class Writer:
    """Writes one cited paragraph per sub-question from the evidence the researchers kept."""
    index: object
    max_sentences: int = 2

    def write(self, plan: list[str], findings: dict) -> tuple[str, list[str], dict]:
        sources: list[str] = []         # global citation list; [n] -> sources[n-1]
        source_ids: list[str] = []
        parts: dict[str, str] = {}
        for sub in plan:
            f = findings.get(sub)
            if not f or not f["found"]:
                parts[sub] = f"{sub} {ABSTAIN}"
                continue
            local = [self.index.read(h["id"])["text"] for h in f["hits"]]
            text = extractive(sub, local, dense=self.index.embedder, max_sentences=self.max_sentences)
            if text == ABSTAIN:
                parts[sub] = f"{sub} {ABSTAIN}"
                continue
            # renumber local citations [i] to global ones
            mapping = {}
            for i, h in enumerate(f["hits"], start=1):
                if f"[{i}]" in text:
                    if h["id"] not in source_ids:
                        source_ids.append(h["id"]); sources.append(local[i - 1])
                    mapping[i] = source_ids.index(h["id"]) + 1
            text = re.sub(r"\[(\d+)\]", lambda m: f"[{mapping.get(int(m.group(1)), int(m.group(1)))}]", text)
            parts[sub] = text
        answer = "\n\n".join(parts[s] for s in plan)
        return answer, source_ids, parts


@dataclass
class Reviewer:
    """Checks each part: is it grounded in what it cites, and did research find strong evidence?
    Parts that fail go back to research once (broadened); unsupported sentences are dropped."""
    index: object
    threshold: float = 0.6

    def review(self, plan: list[str], parts: dict, findings: dict) -> dict:
        verdicts = {}
        for sub in plan:
            text, f = parts.get(sub, ""), findings.get(sub, {})
            if ABSTAIN in text:
                verdicts[sub] = {"ok": False, "why": "no evidence", "retry": not f.get("broadened", False)
                                 and not f.get("unknown_names")}
                continue
            cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
            local_ids = [h["id"] for h in f.get("hits", [])]
            # grounding against the part's own evidence (citation numbers already global; map back by text)
            g = grounding.check(re.sub(r"\[\d+\]", "[1]", text),
                                ["\n".join(self.index.read(i)["text"] for i in local_ids)], self.threshold)
            verdicts[sub] = {"ok": g["verdict"] == "pass", "why": f"grounded {g['grounded_ratio']}",
                             "retry": g["verdict"] != "pass" and not f.get("broadened", False), "citations": cited}
        return verdicts
