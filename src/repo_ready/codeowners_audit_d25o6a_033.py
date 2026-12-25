"""Ownership coverage report for a repository's ``CODEOWNERS`` file.

Builds on :mod:`repo_ready.codeowners`, which parses the file (comments,
directory prefixes, anchored and unanchored glob patterns) and matches paths.
:func:`audit_coverage` resolves the effective owners of every file with
GitHub's *last match wins* precedence and reports:

- files without an owner;
- dead rules, which never decide ownership of any file, either because no
  file matches them (``"unmatched"``) or because later rules override every
  file they match (``"shadowed"``);
- invalid owner handles (such lines are ignored when resolving, as on GitHub);
- per-owner file counts and the percentage of files that have an owner.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that wins for no file.

    ``reason`` is ``"unmatched"`` or ``"shadowed"``; for shadowed rules
    ``overridden_by`` lists the lines of the rules that win instead.
    """

    rule: CodeownersRule
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, in sorted order, to its effective
    owners (``()`` when unowned).  ``owner_counts`` lists ``(owner, files)``
    pairs by descending count, then owner name.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``."""
    rules = parse_codeowners(content)
    valid = [rule for rule in rules if not rule.invalid_owners]
    paths = sorted(set(map(repo_path, files)))

    winners: dict[str, CodeownersRule | None] = {
        path: next((rule for rule in reversed(valid) if rule.matches(path)), None)
        for path in paths
    }
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    dead_rules = []
    for rule in valid:
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(overriding)))

    counts = Counter(owner for path_owners in owners.values() for owner in set(path_owners))
    return CoverageReport(
        owners=owners,
        unowned=tuple(path for path, path_owners in owners.items() if not path_owners),
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )
