"""Stratify coding tasks into archetypes for balanced Graded eval sampling.

Inputs
------
Each :class:`EvalTask` describes one coding task drawn from a public repo or
a private repo: a unique id, the primary language, the number of changed
lines in its reference solution, and the verification category used to
grade it (for example ``unit`` or ``lint``).

Archetypes
----------
A task's archetype is the stratum key ``(language, size_band,
verification)``.  Size bands come from inclusive upper bounds on changed
lines (see :data:`DEFAULT_SIZE_BANDS`); anything above the last bound falls
into the open-ended ``xlarge`` band.

:func:`stratify` groups tasks by archetype.  :func:`balanced_sample` draws up
to ``per_stratum`` tasks from every archetype, ordering each stratum by a
SHA-256 digest of ``seed`` and the task id, so the same inputs and seed always
yield the same sample regardless of input order.  :func:`render_stratum_markdown`
renders a stable Markdown table.  Only the Python standard library is used.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_SIZE_BANDS",
    "OVERFLOW_BAND",
    "REPO_KINDS",
    "VERIFICATION_CATEGORIES",
    "EvalTask",
    "StratumKey",
    "StratumSummary",
    "balanced_sample",
    "render_stratum_markdown",
    "size_band",
    "stratify",
    "summarize_strata",
]

REPO_KINDS = ("public repo", "private repo")
VERIFICATION_CATEGORIES = (
    "build",
    "integration",
    "lint",
    "property",
    "snapshot",
    "type_check",
    "unit",
)
DEFAULT_SIZE_BANDS: tuple[tuple[str, int], ...] = (
    ("tiny", 10),
    ("small", 50),
    ("medium", 200),
    ("large", 1000),
)
OVERFLOW_BAND = "xlarge"
SIGNATURE = "The Ormas team"

_LANGUAGE_RE = re.compile(r"^[a-z0-9][a-z0-9+#._-]*$")


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must not be empty")
    return text


@dataclass(frozen=True)
class EvalTask:
    """One coding task. ``language`` and ``verification`` are normalized to lowercase."""

    task_id: str
    language: str
    changed_lines: int
    verification: str
    repo_kind: str = "public repo"

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _require_str("task_id", self.task_id))
        language = _require_str("language", self.language).lower()
        if not _LANGUAGE_RE.match(language):
            raise ValueError(f"language has invalid characters: {self.language!r}")
        object.__setattr__(self, "language", language)
        _require_int("changed_lines", self.changed_lines, 0)
        verification = _require_str("verification", self.verification).lower()
        if verification not in VERIFICATION_CATEGORIES:
            raise ValueError(
                f"verification must be one of {', '.join(VERIFICATION_CATEGORIES)}, "
                f"got {self.verification!r}"
            )
        object.__setattr__(self, "verification", verification)
        repo_kind = _require_str("repo_kind", self.repo_kind).lower()
        if repo_kind not in REPO_KINDS:
            raise ValueError(f"repo_kind must be 'public repo' or 'private repo', got {self.repo_kind!r}")
        object.__setattr__(self, "repo_kind", repo_kind)


@dataclass(frozen=True, order=True)
class StratumKey:
    """Archetype of a task: language, size band and verification category."""

    language: str
    size_band: str
    verification: str


@dataclass(frozen=True)
class StratumSummary:
    """Counts for one archetype, split by public repo and private repo tasks."""

    key: StratumKey
    total: int
    public_repo: int
    private_repo: int


def _validate_bands(bands: Sequence[tuple[str, int]]) -> tuple[tuple[str, int], ...]:
    if not bands:
        raise ValueError("bands must not be empty")
    names: set[str] = set()
    previous = -1
    for name, upper in bands:
        _require_str("band name", name)
        _require_int("band upper bound", upper, 0)
        if name == OVERFLOW_BAND:
            raise ValueError(f"band name {name!r} is reserved for the overflow band")
        if name in names:
            raise ValueError(f"duplicate band name: {name!r}")
        if upper <= previous:
            raise ValueError("band upper bounds must be strictly increasing")
        names.add(name)
        previous = upper
    return tuple(bands)


def size_band(changed_lines: int, bands: Sequence[tuple[str, int]] = DEFAULT_SIZE_BANDS) -> str:
    """Return the first band whose inclusive upper bound covers ``changed_lines``."""
    _require_int("changed_lines", changed_lines, 0)
    for name, upper in _validate_bands(bands):
        if changed_lines <= upper:
            return name
    return OVERFLOW_BAND


def _unique_tasks(tasks: Iterable[EvalTask]) -> list[EvalTask]:
    items = list(tasks)
    seen: set[str] = set()
    for task in items:
        if not isinstance(task, EvalTask):
            raise TypeError(f"tasks must contain EvalTask items, got {type(task).__name__}")
        if task.task_id in seen:
            raise ValueError(f"duplicate task_id: {task.task_id!r}")
        seen.add(task.task_id)
    return items


def stratify(
    tasks: Iterable[EvalTask],
    bands: Sequence[tuple[str, int]] = DEFAULT_SIZE_BANDS,
) -> dict[StratumKey, tuple[EvalTask, ...]]:
    """Group tasks by archetype; keys are sorted and each group is sorted by task id."""
    bands = _validate_bands(bands)
    groups: dict[StratumKey, list[EvalTask]] = {}
    for task in _unique_tasks(tasks):
        key = StratumKey(task.language, size_band(task.changed_lines, bands), task.verification)
        groups.setdefault(key, []).append(task)
    return {
        key: tuple(sorted(groups[key], key=lambda task: task.task_id))
        for key in sorted(groups)
    }


def _sample_order(seed: str, task_id: str) -> str:
    return hashlib.sha256(f"{seed}\x00{task_id}".encode("utf-8")).hexdigest()


def balanced_sample(
    tasks: Iterable[EvalTask],
    per_stratum: int,
    seed: str = "",
    bands: Sequence[tuple[str, int]] = DEFAULT_SIZE_BANDS,
) -> dict[StratumKey, tuple[EvalTask, ...]]:
    """Draw up to ``per_stratum`` tasks from every archetype, deterministically per ``seed``."""
    _require_int("per_stratum", per_stratum, 1)
    if not isinstance(seed, str):
        raise TypeError(f"seed must be a str, got {type(seed).__name__}")
    return {
        key: tuple(sorted(group, key=lambda task: _sample_order(seed, task.task_id))[:per_stratum])
        for key, group in stratify(tasks, bands).items()
    }


def summarize_strata(strata: Mapping[StratumKey, Sequence[EvalTask]]) -> list[StratumSummary]:
    """Summarize each archetype with public repo and private repo counts, sorted by key."""
    summaries = []
    for key in sorted(strata):
        group = strata[key]
        public = sum(1 for task in group if task.repo_kind == "public repo")
        summaries.append(StratumSummary(key, len(group), public, len(group) - public))
    return summaries


def render_stratum_markdown(strata: Mapping[StratumKey, Sequence[EvalTask]]) -> str:
    """Render a Markdown table of archetype counts, signed by the Ormas team."""
    lines = [
        "# Graded eval archetype strata",
        "",
        "| Language | Size band | Verification | Tasks | Public repo | Private repo |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    summaries = summarize_strata(strata)
    for s in summaries:
        lines.append(
            f"| {s.key.language} | {s.key.size_band} | {s.key.verification} "
            f"| {s.total} | {s.public_repo} | {s.private_repo} |"
        )
    if not summaries:
        lines.append("| _none_ | | | 0 | 0 | 0 |")
    lines.extend(["", f"Total tasks: {sum(s.total for s in summaries)}", "", f"— {SIGNATURE}", ""])
    return "\n".join(lines)
