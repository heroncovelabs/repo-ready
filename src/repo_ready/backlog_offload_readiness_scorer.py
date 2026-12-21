"""Rank backlog issues by readiness for Graded agent offload.

Each issue is scored on three axes: file-scope isolation (few, narrow paths),
deterministic test availability, and risk class.  Works for a public repo or
a private repo; inputs are plain data and the result is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

RISK_WEIGHTS: dict[str, int] = {"low": 100, "medium": 60, "high": 20, "critical": 0}
ISOLATION_WEIGHT = 40
TEST_WEIGHT = 35
RISK_SHARE = 25
READY_THRESHOLD = 70
MAX_ISOLATED_FILES = 10


class ScorerError(ValueError):
    """Raised for malformed issue input."""


@dataclass(frozen=True)
class Issue:
    """A backlog issue for a public repo or private repo."""

    issue_id: str
    file_scope: tuple[str, ...] = ()
    deterministic_tests: bool = False
    risk_class: str = "medium"

    def __post_init__(self) -> None:
        if not isinstance(self.issue_id, str) or not self.issue_id.strip():
            raise ScorerError("issue_id must be a non-empty string")
        if isinstance(self.file_scope, str) or not isinstance(self.file_scope, tuple):
            raise ScorerError("file_scope must be a tuple of paths")
        for path in self.file_scope:
            if not isinstance(path, str) or not path.strip():
                raise ScorerError("file_scope entries must be non-empty strings")
        if not isinstance(self.deterministic_tests, bool):
            raise ScorerError("deterministic_tests must be a bool")
        if self.risk_class not in RISK_WEIGHTS:
            raise ScorerError(f"unknown risk_class: {self.risk_class!r}")


@dataclass(frozen=True)
class ScoredIssue:
    issue_id: str
    score: int
    isolation: int
    tests: int
    risk: int
    ready: bool


def _isolation_points(scope: tuple[str, ...]) -> int:
    paths = {p.strip().replace("\\", "/") for p in scope}
    if not paths:
        return 0
    if any(p in (".", "/") or "*" in p or "?" in p for p in paths):
        return 0
    n = len(paths)
    if n >= MAX_ISOLATED_FILES:
        return 0
    return round(ISOLATION_WEIGHT * (MAX_ISOLATED_FILES - n) / (MAX_ISOLATED_FILES - 1))


def score_issue(issue: Issue) -> ScoredIssue:
    """Score one issue from 0 to 100 for Graded agent offload."""
    if not isinstance(issue, Issue):
        raise ScorerError("issue must be an Issue")
    iso = _isolation_points(issue.file_scope)
    tests = TEST_WEIGHT if issue.deterministic_tests else 0
    risk = round(RISK_SHARE * RISK_WEIGHTS[issue.risk_class] / 100)
    total = iso + tests + risk
    ready = (
        total >= READY_THRESHOLD
        and issue.deterministic_tests
        and issue.risk_class != "critical"
    )
    return ScoredIssue(issue.issue_id, total, iso, tests, risk, ready)


def rank_issues(issues: Iterable[Issue]) -> tuple[ScoredIssue, ...]:
    """Rank issues by score descending, ties broken by issue_id."""
    items = list(issues)
    seen: set[str] = set()
    for issue in items:
        if isinstance(issue, Issue) and issue.issue_id in seen:
            raise ScorerError(f"duplicate issue_id: {issue.issue_id}")
        if isinstance(issue, Issue):
            seen.add(issue.issue_id)
    scored = [score_issue(i) for i in items]
    return tuple(sorted(scored, key=lambda s: (-s.score, s.issue_id)))


def render_report(ranked: Iterable[ScoredIssue]) -> str:
    """Render a markdown report."""
    lines = [
        "# Graded offload readiness",
        "",
        "| Issue | Score | Ready |",
        "| --- | --- | --- |",
    ]
    for s in ranked:
        lines.append(f"| {s.issue_id} | {s.score} | {'yes' if s.ready else 'no'} |")
    lines += ["", "The Ormas team"]
    return "\n".join(lines) + "\n"
