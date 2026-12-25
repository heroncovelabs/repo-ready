"""Audit how completely a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
root-anchored vs. any-depth patterns, directory prefixes, ``*``/``?``/``**``
globs).  On top of that, :func:`audit_coverage` resolves the effective owners
of every file with GitHub's *last match wins* precedence and reports:

- unowned files (no valid rule matches, or the winning rule has no owners);
- dead rules: valid rules that never win for any file, either because later
  rules override every file they match (``"shadowed"``) or because they match
  no file at all (``"unmatched"``);
- invalid owner handles, one entry per malformed token;
- per-owner file counts and the coverage percentage.

As on GitHub, a rule with an invalid owner is ignored when resolving owners.
All results are sorted so the same input always yields the same report.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_file_owners",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    (listed by line in ``shadowed_by``) win for all of them, and
    ``"unmatched"`` when it matches no file.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not ``@user``, ``@org/team``, or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file (sorted) to its effective owners,
    ``()`` for unowned files.  ``owner_counts`` maps each owner (sorted) to the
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


def resolve_file_owners(
    rules: Sequence[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each de-duplicated path (sorted) to its effective owners."""
    winners = _winners(rules, _normalize(paths))
    return {path: rule.owners if rule else () for path, rule in winners.items()}


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository's file list."""
    rules = parse_codeowners(content)
    files = _normalize(paths)
    winners = _winners(rules, files)
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    counts = Counter(owner for file_owners in owners.values() for owner in file_owners)
    return CoverageReport(
        owners=owners,
        unowned=tuple(path for path, file_owners in owners.items() if not file_owners),
        dead_rules=_dead_rules(rules, files, winners),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        owner_counts=dict(sorted(counts.items())),
    )


def _normalize(paths: Iterable[str]) -> list[str]:
    return sorted(set(map(repo_path, paths)))


def _winners(
    rules: Sequence[CodeownersRule], files: list[str]
) -> dict[str, CodeownersRule | None]:
    valid = [rule for rule in rules if not rule.invalid_owners]
    return {
        path: next((rule for rule in reversed(valid) if rule.matches(path)), None)
        for path in files
    }


def _dead_rules(
    rules: Sequence[CodeownersRule],
    files: list[str],
    winners: dict[str, CodeownersRule | None],
) -> tuple[DeadRule, ...]:
    dead = []
    winning = {rule for rule in winners.values() if rule}
    for rule in rules:
        if rule.invalid_owners or rule in winning:
            continue
        matched = [path for path in files if rule.matches(path)]
        if matched:
            # A valid rule matching ``path`` guarantees a winner for it.
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))
        else:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
    return tuple(dead)
