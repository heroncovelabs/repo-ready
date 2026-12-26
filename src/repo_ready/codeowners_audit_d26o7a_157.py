"""Audit ``CODEOWNERS`` coverage for an explicit repository file list.

Builds on :mod:`repo_ready.codeowners`, which parses the file (comments,
directory prefixes, ``*``/``?``/``**`` globs, anchored vs unanchored patterns)
and matches paths.  :func:`audit_coverage` applies *last match wins* to every
file and reports:

- the effective owners of each file and the files left unowned;
- *dead* rules, valid rules that are the winning rule for no file, either
  because they match nothing (``"no-match"``) or because later rules override
  every file they match (``"shadowed"``);
- owner tokens that are not a ``@user``, ``@org/team``, or email address;
- per-owner file counts and the coverage percentage.

As on GitHub, a rule with any invalid owner is ignored when resolving.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never determines a file's owners.

    ``reason`` is ``"no-match"`` or ``"shadowed"``; ``shadowed_by`` lists the
    line numbers of the rules that win instead (empty for ``"no-match"``).
    """

    rule: CodeownersRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``owners`` maps each file to its effective owners (``()`` when unowned).
    ``owner_counts`` holds ``(owner, file_count)`` pairs sorted by owner.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, as a percentage rounded to 2 places.

        An empty file list is fully covered.
        """
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: winning_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in paths if not owners[path])
    counts = Counter(owner for path in paths for owner in set(owners[path]))

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners or rule in winners.values():
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "no-match"))
            continue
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
        owner_counts=tuple(sorted(counts.items())),
    )
