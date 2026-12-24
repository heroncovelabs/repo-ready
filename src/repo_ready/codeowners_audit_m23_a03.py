"""Audit how completely a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs).  On top of that, :func:`audit_coverage` resolves the effective owners
of every file with GitHub's *last match wins* precedence and reports:

- unowned files (no valid rule matches, or the winning rule has no owners);
- dead rules: valid rules that never win for any file, either because they
  match nothing (``"unmatched"``) or because later rules always override them
  (``"shadowed"``);
- invalid owner handles (as on GitHub, such lines are ignored when resolving);
- per-owner file counts and the coverage percentage.

All results are sorted so the same input always yields the same report.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path

__all__ = [
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "effective_owners",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` or ``"shadowed"``; for shadowed rules
    ``overridden_by`` lists the sorted line numbers of the winning rules.
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not ``@user``, ``@org/team``, or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, in sorted order, to its
    effective owners.  ``owner_counts`` pairs each owner with the number of
    files it owns, sorted by descending count and then by owner.
    """

    owners: Mapping[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Share of owned files as a percentage rounded to two decimals.

        A repository without files is fully covered (``100.0``).
        """
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def effective_owners(
    rules: Iterable[CodeownersRule], files: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each file (normalized, de-duplicated, sorted) to its owners."""
    return {
        path: rule.owners if rule else ()
        for path, rule in _winning_rules(tuple(rules), files).items()
    }


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files`` list."""
    rules = parse_codeowners(content)
    winners = _winning_rules(rules, files)
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in winners if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))

    counts = Counter(owner for path_owners in owners.values() for owner in set(path_owners))
    return CoverageReport(
        owners=owners,
        unowned=tuple(path for path, path_owners in owners.items() if not path_owners),
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )


def _winning_rules(
    rules: tuple[CodeownersRule, ...], files: Iterable[str]
) -> dict[str, CodeownersRule | None]:
    """Return the last matching valid rule for each sorted, unique file."""
    return {
        path: next(
            (rule for rule in reversed(rules) if not rule.invalid_owners and rule.matches(path)),
            None,
        )
        for path in sorted(set(map(repo_path, files)))
    }
