"""Decision log: every automatic choice is recorded with its evidence so the report can explain it."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List


@dataclass
class Decision:
    scope: str            # 'data' | 'profile' | 'evaluation' | model family | 'selection'
    title: str            # what was decided
    choice: str           # the value chosen
    evidence: str = ""    # numbers that led to it
    rule: str = ""        # the rule / threshold applied
    alternatives: str = ""  # what was not chosen
    level: str = "info"   # 'info' | 'warning'


class DecisionLog:
    def __init__(self):
        self.items: List[Decision] = []

    def add(self, scope, title, choice, evidence="", rule="", alternatives="", level="info"):
        self.items.append(Decision(scope, title, str(choice), evidence, rule, alternatives, level))

    def warn(self, scope, title, choice, evidence="", rule="", alternatives=""):
        self.add(scope, title, choice, evidence, rule, alternatives, level="warning")

    def scope(self, scope: str) -> List[Decision]:
        return [d for d in self.items if d.scope == scope]

    def warnings(self) -> List[Decision]:
        return [d for d in self.items if d.level == "warning"]

    def to_dicts(self) -> list:
        return [asdict(d) for d in self.items]
