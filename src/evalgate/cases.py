"""Eval cases: the unit of measurement for non-deterministic software."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class EvalCase:
    """One scenario an agent must handle.

    `reference` is whatever the judge needs to score an output: an exact
    string, a number, a rubric, a list of required facts — judge-defined.
    """

    id: str
    input: str
    reference: Any = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    @staticmethod
    def from_dict(d: dict) -> "EvalCase":
        if "id" not in d or "input" not in d:
            raise ValueError(f"case requires 'id' and 'input': {d}")
        return EvalCase(
            id=str(d["id"]),
            input=d["input"],
            reference=d.get("reference"),
            tags=tuple(d.get("tags", ())),
        )


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load cases from a JSONL file. Duplicate ids are an error —
    silent duplicates corrupt every aggregate downstream."""
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            case = EvalCase.from_dict(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
        if case.id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate case id '{case.id}'")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"{path}: no cases found")
    return cases


def by_tag(cases: list[EvalCase]) -> dict[str, list[EvalCase]]:
    out: dict[str, list[EvalCase]] = {}
    for case in cases:
        for tag in case.tags:
            out.setdefault(tag, []).append(case)
    return out


def iter_tagged(cases: list[EvalCase], tag: str) -> Iterator[EvalCase]:
    return (c for c in cases if tag in c.tags)
