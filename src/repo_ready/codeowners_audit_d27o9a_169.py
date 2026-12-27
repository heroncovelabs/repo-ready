"""CODEOWNERS coverage report built on :mod:`repo_ready.codeowners`.

``build_report`` audits a ``CODEOWNERS`` file against a list of repository
paths and returns a :class:`CodeownersReport` with deterministic per-owner
file counts and a coverage percentage.  Parsing, precedence, and the
invalid-owner / shadowed-rule checks are delegated to the ``codeowners``
module so both entry points agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .codeowners import CodeownersAudit, CodeownersIssue, audit_codeowners, resolve_owners
from .models import repo_path


@dataclass(frozen=True)
class CodeownersReport:
    """Summary of a CODEOWNERS audit.

    ``owner_counts`` maps each owner to the number of owned files it is
    effective for (sorted by owner); ``coverage_percent`` is the share of
    tracked paths with an effective owner, rounded to two decimals.
    """

    audit: CodeownersAudit
    owner_counts: dict[str, int] = field(default_factory=dict)
    coverage_percent: float = 100.0

    @property
    def unowned(self) -> tuple[str, ...]:
        return self.audit.unowned

    @property
    def issues(self) -> tuple[CodeownersIssue, ...]:
        return self.audit.issues

    @property
    def dead_rules(self) -> tuple[CodeownersIssue, ...]:
        """Return the shadowed-rule issues (rules that never take effect)."""
        return tuple(issue for issue in self.audit.issues if issue.kind == "shadowed")

    @property
    def invalid_owners(self) -> tuple[CodeownersIssue, ...]:
        """Return the invalid-owner issues."""
        return tuple(issue for issue in self.audit.issues if issue.kind == "invalid-owner")


def build_report(content: str, tracked_paths: list[str] | tuple[str, ...]) -> CodeownersReport:
    """Audit ``content`` against ``tracked_paths`` and summarise the result."""
    audit = audit_codeowners(content, tracked_paths)
    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(audit.rules, repo_path(path)):
            counts[owner] = counts.get(owner, 0) + 1
    owner_counts = {owner: counts[owner] for owner in sorted(counts)}
    coverage_percent = round(float(audit.coverage) * 100, 2)
    return CodeownersReport(audit, owner_counts, coverage_percent)


def owner_file_counts(content: str, tracked_paths: list[str] | tuple[str, ...]) -> dict[str, int]:
    """Return ``{owner: file_count}`` sorted by owner."""
    return build_report(content, tracked_paths).owner_counts


def coverage_percent(content: str, tracked_paths: list[str] | tuple[str, ...]) -> float:
    """Return the percentage of tracked paths with an effective owner."""
    return build_report(content, tracked_paths).coverage_percent
