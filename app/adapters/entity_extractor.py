from __future__ import annotations

import re

from app.domain.interfaces import EntityExtractor
from app.domain.models import GraphEntity


class RegexEntityExtractor(EntityExtractor):
    """
    Lightweight extractor that favors precision over recall.
    Good enough for Phase 2 without requiring heavy NLP models.
    """

    _pattern = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\b")

    def extract(self, text: str) -> list[GraphEntity]:
        seen: set[str] = set()
        entities: list[GraphEntity] = []
        for match in self._pattern.findall(text):
            candidate = match.strip()
            if len(candidate) < 3:
                continue
            lowered = candidate.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            entities.append(GraphEntity(name=candidate, entity_type=self._infer_type(candidate), confidence=0.7))
        return entities

    def _infer_type(self, entity_name: str) -> str:
        tokens = entity_name.lower().split()
        if any(token in {"policy", "guideline"} for token in tokens):
            return "Policy"
        if any(token in {"department", "team", "hr", "finance"} for token in tokens):
            return "Department"
        if any(token in {"employee", "manager"} for token in tokens):
            return "Person"
        return "Concept"
