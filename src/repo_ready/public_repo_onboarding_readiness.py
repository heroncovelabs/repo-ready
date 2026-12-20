"""Grade how ready a public repository is for outside contributors.

Each repository is described by a :class:`RepoFacts` record holding six
boolean facts, in the fixed order below:

==================  ===========================================
Fact                Present when the repository has ...
==================  ===========================================
``has_readme``      a README
``has_license``     a license
``has_contributing`` a CONTRIBUTING guide
``has_ci``          continuous integration
``has_tests``       a test suite
==================  ===========================================

Every present fact is worth :data:`POINTS_PER_FACT` (20) points, so a
repository with all six facts scores :data:`MAX_SCORE` (100).

:func:`grade_readiness` turns a repository's facts into a
:class:`ReadinessGrade`:

- ``score``: ``20 * present``;
- ``level``: :data:`READY` when ``score >= 80``, :data:`PARTIAL` when
  ``score >= 40`` and :data:`MISSING` otherwise;
- ``missing``: the sorted names of the absent facts.

:func:`grade_repositories` grades several repositories at once and returns
the :class:`ReadinessGrade` records sorted by repository name, so identical
inputs always produce identical output.

Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "FACT_NAMES",
    "LEVELS",
    "MAX_SCORE",
    "MISSING",
    "PARTIAL",
    "POINTS_PER_FACT",
    "READY",
    "RepoFacts",
    "ReadinessGrade",
    "grade_readiness",
    "grade_repositories",
    "level_for_score",
]

#: Name of every fact counted towards a repository's readiness score.
FACT_NAMES: tuple[str, ...] = (
    "has_readme",
    "has_license",
    "has_contributing",
    "has_ci",
    "has_tests",
)

#: Points awarded for each present fact.
POINTS_PER_FACT = 20

#: Highest achievable score.
MAX_SCORE = POINTS_PER_FACT * len(FACT_NAMES)

READY = "ready"
PARTIAL = "partial"
MISSING = "missing"

#: Every readiness level, from the most complete to the least.
LEVELS: tuple[str, ...] = (READY, PARTIAL, MISSING)

READY_THRESHOLD = 80
PARTIAL_THRESHOLD = 40

_FACT_FLAGS: tuple[str, ...] = (
    "has_readme",
    "has_license",
    "has_contributing",
    "has_ci",
    "has_tests",
)


def _require_name(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("name must be a string")
    if not value.strip():
        raise ValueError("name must be a non-empty string")
    return value


def _require_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a bool")
    return value


@dataclass(frozen=True)
class RepoFacts:
    """Boolean onboarding facts observed for one public repository.

    ``name`` must be a non-empty string and is kept as given (surrounding
    whitespace is not stripped), so sorting and reporting use the caller's
    exact identifier.  Every ``has_*`` field must be a real :class:`bool`.
    """

    name: str
    has_readme: bool
    has_license: bool
    has_contributing: bool
    has_ci: bool
    has_tests: bool

    def __post_init__(self) -> None:
        _require_name(self.name)
        for field in _FACT_FLAGS:
            _require_bool(getattr(self, field), field)

    def present_count(self) -> int:
        """Number of facts present (``0`` to ``5``)."""
        return sum(1 for field in _FACT_FLAGS if getattr(self, field))

    def missing_facts(self) -> tuple[str, ...]:
        """Sorted names of the absent facts."""
        return tuple(sorted(field for field in _FACT_FLAGS if not getattr(self, field)))


@dataclass(frozen=True)
class ReadinessGrade:
    """Outcome of grading one repository's :class:`RepoFacts`.

    ``name`` is the repository the grade belongs to, ``score`` is the
    presence-weighted score, ``level`` is one of :data:`LEVELS` and
    ``missing`` is the sorted list of absent fact names.
    """

    name: str
    score: int
    level: str
    missing: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "level": self.level,
            "missing": list(self.missing),
        }


def level_for_score(score: int) -> str:
    """Map a score to its readiness level.

    Returns :data:`READY` at 80 or more, :data:`PARTIAL` at 40 or more and
    :data:`MISSING` otherwise.  ``score`` must be an integer (booleans are
    rejected); any integer is accepted, so the 39/40 and 79/80 boundaries can
    be probed directly.
    """
    if isinstance(score, bool) or not isinstance(score, int):
        raise TypeError("score must be an int")
    if score >= READY_THRESHOLD:
        return READY
    if score >= PARTIAL_THRESHOLD:
        return PARTIAL
    return MISSING


def grade_readiness(facts: RepoFacts) -> ReadinessGrade:
    """Grade one repository's onboarding and CI readiness.

    ``score`` is :data:`POINTS_PER_FACT` times the number of present facts,
    ``level`` is ``"ready"`` at 80 points or more, ``"partial"`` at 40 or
    more and ``"missing"`` otherwise, and ``missing`` lists the absent fact
    names in sorted order.

    Raises ``TypeError`` when ``facts`` is not a :class:`RepoFacts` instance
    (a mapping is rejected as well).
    """
    if not isinstance(facts, RepoFacts):
        raise TypeError("facts must be a RepoFacts instance")
    score = POINTS_PER_FACT * facts.present_count()
    return ReadinessGrade(
        name=facts.name,
        score=score,
        level=level_for_score(score),
        missing=list(facts.missing_facts()),
    )


def grade_repositories(facts: Iterable[RepoFacts]) -> list[ReadinessGrade]:
    """Grade several repositories and return the grades sorted by name.

    ``facts`` may be any iterable of :class:`RepoFacts` instances; it is
    consumed once, so generators are accepted.  Repository names must be
    unique: a repeated name raises ``ValueError`` because the sorted result
    would otherwise order ties by input order.
    """
    items = list(facts)
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, RepoFacts):
            raise TypeError("facts must contain only RepoFacts instances")
        if item.name in seen:
            raise ValueError(f"duplicate repository name: {item.name!r}")
        seen.add(item.name)
    return sorted((grade_readiness(item) for item in items), key=lambda grade: grade.name)
