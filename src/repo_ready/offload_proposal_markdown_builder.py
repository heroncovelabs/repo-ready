"""Render a deterministic Markdown offload proposal for one repository.

``build_offload_proposal`` takes a repository name, its visibility (a public
repo or a private repo) and a sequence of candidate task mappings::

    {
        "id": "T-1",
        "title": "Pin CI actions",
        "score": 90,                       # offload score, int in 0..100
        "estimated_hours": 2.5,            # optional, defaults to 0
        "verification": ["pytest -q"],     # non-empty, single-line commands
        "graded": True,                    # optional, defaults to False
    }

and returns a Markdown document with three sections:

* **Top offloadable tasks** - tasks scoring at least ``min_score``, ranked by
  score (descending), then estimated hours (ascending), then id, and cut to
  ``top_n`` rows.
* **Verification commands** - the de-duplicated commands of the listed tasks,
  in rank order.
* **Recommended Gamma pilot scope** - the first ``pilot_size`` Graded tasks
  among the listed tasks, with their combined estimated effort.

The document is signed "The Ormas team".  It never includes pricing, reserve
or margin details.  Identical inputs always produce identical output, and
malformed input raises ``TypeError`` or ``ValueError`` rather than being
silently dropped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SIGNATURE = "The Ormas team"
VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
DEFAULT_TOP_N = 5
DEFAULT_PILOT_SIZE = 3
DEFAULT_MIN_SCORE = 50
MAX_SCORE = 100


@dataclass(frozen=True)
class OffloadTask:
    """One validated candidate task."""

    task_id: str
    title: str
    score: int
    estimated_hours: float
    verification: tuple[str, ...]
    graded: bool


def build_offload_proposal(
    repo: str,
    visibility: str,
    tasks: Sequence[Mapping[str, Any]],
    *,
    top_n: int = DEFAULT_TOP_N,
    pilot_size: int = DEFAULT_PILOT_SIZE,
    min_score: int = DEFAULT_MIN_SCORE,
) -> str:
    """Return the Markdown offload proposal for ``repo``.

    ``visibility`` is ``"public"`` or ``"private"`` (case-insensitive).
    ``top_n`` and ``pilot_size`` must be positive integers and ``min_score``
    an integer in ``0..100``.

    Raises ``TypeError`` for wrongly typed arguments or task fields and
    ``ValueError`` for empty, out-of-range, multi-line or duplicate values.
    """
    repo_name = _single_line(repo, "repo")
    label = _visibility_label(visibility)
    _positive_int(top_n, "top_n")
    _positive_int(pilot_size, "pilot_size")
    _score(min_score, "min_score")
    candidates = parse_tasks(tasks)

    ranked = rank_tasks(task for task in candidates if task.score >= min_score)
    top = ranked[:top_n]
    pilot = [task for task in top if task.graded][:pilot_size]

    lines = [
        f"# Offload proposal: {repo_name}",
        "",
        f"Repository: {repo_name} ({label})",
        "",
        f"Tasks reviewed: {len(candidates)}. "
        f"Offloadable (score {min_score} or higher): {len(ranked)}. "
        f"Listed: {len(top)}.",
        "",
        "## Top offloadable tasks",
        "",
        *_task_table(top),
        "",
        "## Verification commands",
        "",
        *_verification_block(top),
        "",
        "## Recommended Gamma pilot scope",
        "",
        *_pilot_section(pilot),
        "",
        "---",
        "",
        SIGNATURE,
    ]
    return "\n".join(lines) + "\n"


def parse_tasks(tasks: Sequence[Mapping[str, Any]]) -> list[OffloadTask]:
    """Validate ``tasks`` and return them as :class:`OffloadTask` objects.

    Raises ``TypeError``/``ValueError`` as described in
    :func:`build_offload_proposal`; duplicate task ids are rejected.
    """
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise TypeError("tasks must be a sequence of mappings")
    parsed: list[OffloadTask] = []
    seen: set[str] = set()
    for index, item in enumerate(tasks):
        task = _parse_task(item, index)
        if task.task_id in seen:
            raise ValueError(f"duplicate task id: {task.task_id!r}")
        seen.add(task.task_id)
        parsed.append(task)
    return parsed


def rank_tasks(tasks: Iterable[OffloadTask]) -> list[OffloadTask]:
    """Sort tasks by score (desc), estimated hours (asc), then id."""
    return sorted(tasks, key=lambda task: (-task.score, task.estimated_hours, task.task_id))


def _parse_task(item: object, index: int) -> OffloadTask:
    if not isinstance(item, Mapping):
        raise TypeError(f"tasks[{index}] must be a mapping")
    where = f"tasks[{index}]"
    commands = item.get("verification")
    if isinstance(commands, (str, bytes)) or not isinstance(commands, Sequence):
        raise TypeError(f"{where}.verification must be a sequence of strings")
    if not commands:
        raise ValueError(f"{where}.verification must list at least one command")
    graded = item.get("graded", False)
    if not isinstance(graded, bool):
        raise TypeError(f"{where}.graded must be a bool")
    return OffloadTask(
        task_id=_single_line(item.get("id"), f"{where}.id"),
        title=_single_line(item.get("title"), f"{where}.title"),
        score=_score(item.get("score"), f"{where}.score"),
        estimated_hours=_hours(item.get("estimated_hours", 0), f"{where}.estimated_hours"),
        verification=tuple(
            _single_line(command, f"{where}.verification[{position}]")
            for position, command in enumerate(commands)
        ),
        graded=graded,
    )


def _task_table(tasks: list[OffloadTask]) -> list[str]:
    if not tasks:
        return ["No tasks met the offload threshold."]
    lines = [
        "| Rank | Task | Title | Score | Est. hours | Graded |",
        "| ---: | --- | --- | ---: | ---: | --- |",
    ]
    for rank, task in enumerate(tasks, start=1):
        lines.append(
            f"| {rank} | {_cell(task.task_id)} | {_cell(task.title)} | {task.score} "
            f"| {_format_hours(task.estimated_hours)} | {'yes' if task.graded else 'no'} |"
        )
    return lines


def _verification_block(tasks: list[OffloadTask]) -> list[str]:
    commands = list(dict.fromkeys(command for task in tasks for command in task.verification))
    if not commands:
        return ["No verification commands to run."]
    return ["```sh", *commands, "```"]


def _pilot_section(pilot: list[OffloadTask]) -> list[str]:
    if not pilot:
        return [
            "No Graded tasks are in scope yet. Add deterministic verification to a "
            "listed task to make it eligible for a Gamma pilot."
        ]
    total = sum(task.estimated_hours for task in pilot)
    noun = "task" if len(pilot) == 1 else "tasks"
    return [
        *(
            f"- {_cell(task.task_id)}: {_cell(task.title)} "
            f"({_format_hours(task.estimated_hours)} h)"
            for task in pilot
        ),
        "",
        f"Total estimated effort: {_format_hours(total)} h across "
        f"{len(pilot)} Graded {noun}.",
        "",
        "Each pilot task is accepted only when all of its verification commands pass.",
    ]


def _visibility_label(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("visibility must be a string")
    label = VISIBILITY_LABELS.get(value.strip().lower())
    if label is None:
        raise ValueError("visibility must be 'public' or 'private'")
    return label


def _single_line(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must not be empty")
    if "\n" in text or "\r" in text:
        raise ValueError(f"{name} must be a single line")
    return text


def _score(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= MAX_SCORE:
        raise ValueError(f"{name} must be between 0 and {MAX_SCORE}")
    return value


def _hours(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    hours = float(value)
    if not math.isfinite(hours) or hours < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
    return hours


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


def _format_hours(hours: float) -> str:
    return f"{hours:.1f}"


def _cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|")
