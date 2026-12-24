"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing and pattern matching come from :mod:`repo_ready.codeowners`, which
implements GitHub's semantics: comments and blank lines are ignored, a pattern
naming a directory owns everything beneath it, ``*``/``?``/``**`` globs are
supported, a pattern containing a ``/`` is anchored at the repository root
while one without matches at any depth, and the *last* matching rule wins.

:func:`audit_coverage` builds on that to report, for a list of files:

- the effective owners of every file and the files nobody owns;
- dead rules, which never decide ownership of any file, either because they
  match nothing (``"unmatched"``) or because later rules override them for
  every file they match (``"shadowed"``);
- owner tokens that are not a valid ``@user``, ``@org/team``, or email;
- per-owner file counts and the percentage of files with an owner.

All results are sorted so the same input always yields the same report.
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
    """A rule that never decides ownership of any audited file.

    ``reason`` is ``"unmatched"`` or ``"shadowed"``; for shadowed rules
    ``overridden_by`` lists the lines of the rules that win instead.
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps each audited file (sorted) to its effective owners, which
    are empty for unowned files.  ``owner_file_counts`` lists ``(owner,
    count)`` pairs by descending count, then owner name.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files in percent, rounded to 2 places.

        An empty file list counts as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def effective_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching rule.

    Rules with invalid owners are skipped, as on GitHub.  Returns ``()`` when
    no rule matches or the winning rule lists no owners.
    """
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _winning_rule(rules, path) for path in paths}
    owners = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, path_owners in owners if not path_owners)

    counts = Counter(owner for _, path_owners in owners for owner in path_owners)
    owner_file_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, paths, winners),
        invalid_owners=invalid_owners,
        owner_file_counts=owner_file_counts,
    )


def _dead_rules(
    rules: tuple[CodeownersRule, ...],
    paths: list[str],
    winners: dict[str, CodeownersRule | None],
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue  # reported as invalid owners; such rules never apply
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))
    return tuple(dead)


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None
