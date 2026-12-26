"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Public surface:

- :func:`parse_rules` parses ``CODEOWNERS`` text into ordered rules.  A ``#``
  token starts an inline comment: everything from it to the end of the line
  is neither a pattern nor an owner.  Full-line comments and blank lines are
  skipped.
- :func:`match_pattern` tells whether a gitignore-style pattern matches a
  repository path.  Patterns containing a ``/`` (other than a trailing one)
  are anchored at the root; others match at any depth.
- :func:`effective_owners` applies *last match wins* precedence.  Rules with
  an invalid owner token are skipped, and a winning rule with no owners leaves
  the path unowned.
- :func:`audit_coverage` reports unowned paths, shadowed (dead) rules, invalid
  owner handles, per-owner file counts and the coverage percentage.

The matching and validation primitives live in :mod:`repo_ready.codeowners`;
this module adds the rule-level API and the coverage report.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from . import codeowners as _core
from .codeowners import CodeownersRule, is_valid_owner
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "audit_coverage",
    "effective_owners",
    "is_valid_owner",
    "match_pattern",
    "parse_rules",
]


def parse_rules(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order (inline comments removed)."""
    return _core.parse_codeowners(content)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    return _core._matches(pattern, repo_path(path))


def effective_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under last-match-wins precedence.

    Returns ``()`` when no valid rule matches or the winning rule lists no owners.
    """
    return _core.resolve_owners(rules, path)


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owner_counts`` maps each owner to the number of files it owns (a file
    with several owners counts for each of them), sorted by owner name.
    ``coverage_percent`` is the owned share of tracked files, rounded to two
    decimals; it is ``100.0`` when there are no tracked files.
    ``issues`` holds ``(line, kind, message)`` tuples with kind
    ``"invalid-owner"`` or ``"shadowed"`` (a dead rule), sorted by line.
    """

    total_files: int
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float
    issues: tuple[tuple[int, str, str], ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def audit_coverage(content: str, tracked_paths: Iterable[str]) -> CoverageReport:
    """Audit CODEOWNERS ``content`` against ``tracked_paths``."""
    audit = _core.audit_codeowners(content, tracked_paths)
    counts: Counter[str] = Counter()
    for path in audit.owned:
        for owner in effective_owners(audit.rules, path):
            counts[owner] += 1
    total = audit.total
    percent = round(100 * len(audit.owned) / total, 2) if total else 100.0
    return CoverageReport(
        total_files=total,
        owned=audit.owned,
        unowned=audit.unowned,
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=percent,
        issues=tuple((i.line, i.kind, i.message) for i in audit.issues),
    )
