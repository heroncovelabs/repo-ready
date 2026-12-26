"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing and path matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs, and GitHub's *last match wins* precedence).  On top of that,
:func:`audit_coverage` resolves the effective owners of every file and
reports:

- files no rule assigns an owner to;
- dead rules: valid rules that never take effect, either because they match
  no file (``"unmatched"``) or because later rules override every file they
  match (``"shadowed"``);
- owner handles that are not ``@user``, ``@org/team``, or an email address
  (as on GitHub, such lines are ignored when resolving);
- per-owner file counts and the coverage percentage.

All collections in the report are sorted so the result is deterministic.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "effective_owners",
    "is_valid_owner",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that owns no file.

    ``reason`` is ``"unmatched"`` or ``"shadowed"``; for shadowed rules
    ``shadowed_by`` lists the line numbers of the overriding rules.
    """

    rule: CodeownersRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner handle and the line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file (sorted) to its effective owners,
    ``()`` when unowned.  ``owner_counts`` maps each owner (sorted) to the
    number of files it owns.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def owned(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * self.owned / self.total, 2)


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each de-duplicated path (sorted) to its effective owners."""
    valid = _valid_rules(rules)
    return {
        path: (rule.owners if (rule := _winner(valid, path)) else ())
        for path in sorted(set(map(repo_path, paths)))
    }


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository's file list."""
    rules = parse_codeowners(content)
    valid = _valid_rules(rules)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: _winner(valid, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)
    counts = Counter(owner for found in owners.values() for owner in found)

    dead_rules = []
    for rule in valid:
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(overriding)))

    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=dict(sorted(counts.items())),
    )


def _valid_rules(rules: Iterable[CodeownersRule]) -> tuple[CodeownersRule, ...]:
    return tuple(rule for rule in rules if not rule.invalid_owners)


def _winner(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None
