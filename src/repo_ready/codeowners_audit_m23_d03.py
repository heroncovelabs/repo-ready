"""Audit ``CODEOWNERS`` coverage: effective owners, dead rules, and per-owner counts.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs).  On top of that, :func:`audit_ownership` resolves each tracked path's
effective owners with *last match wins* precedence and reports:

- unowned paths (no valid rule matches, or the winning rule lists no owners);
- dead rules, which never win for any path, either because they match no
  tracked path (``"unmatched"``) or because later rules override every path
  they match (``"shadowed"``);
- invalid owner handles.  As on GitHub, a line with an invalid owner is
  skipped entirely when resolving, so it is reported here and not as dead;
- per-owner file counts and the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path

__all__ = [
    "DeadRule",
    "InvalidOwner",
    "OwnershipReport",
    "audit_ownership",
    "effective_owners",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership; ``reason`` is ``"unmatched"`` or ``"shadowed"``.

    ``overridden_by`` lists the lines of the rules that win instead (empty for
    ``"unmatched"``).
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not ``@user``, ``@org/team``, or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; every collection is deterministically ordered.

    ``owners`` maps each de-duplicated tracked path (sorted) to its effective
    owners.  ``owner_counts`` pairs each owner with the number of files it owns,
    sorted by count descending, then owner name.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned paths as a percentage rounded to two decimals.

        An empty file list is fully covered (``100.0``).
        """
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def effective_owners(rules: Iterable[CodeownersRule], paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each de-duplicated path (sorted) to the owners of its last matching valid rule."""
    rules = tuple(rules)
    return {path: _owners_of(_winning_rule(rules, path)) for path in sorted(set(map(repo_path, paths)))}


def audit_ownership(content: str, tracked_paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, tracked_paths)))
    winners = {path: _winning_rule(rules, path) for path in paths}

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner) for rule in rules for owner in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))

    owners = {path: _owners_of(rule) for path, rule in winners.items()}
    counts = Counter(owner for path_owners in owners.values() for owner in dict.fromkeys(path_owners))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return OwnershipReport(
        owners=owners,
        unowned=tuple(path for path, path_owners in owners.items() if not path_owners),
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=owner_counts,
    )


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _owners_of(rule: CodeownersRule | None) -> tuple[str, ...]:
    return rule.owners if rule else ()
