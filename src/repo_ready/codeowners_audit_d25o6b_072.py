"""Audit how completely a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners`, which
implements GitHub's rules: ``#`` comments, root-anchored vs. unanchored
patterns, directory prefixes, ``*``/``?``/``**`` globs, and *last match wins*
precedence (rules with an invalid owner are ignored when resolving, as on
GitHub).

:func:`audit_coverage` resolves the effective owners of every file and
reports unowned files, dead rules, invalid owner handles, deterministic
per-owner file counts, and the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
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
    "winning_rule",
]


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is won by a later rule, whose line
    numbers are listed in ``shadowed_by``.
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
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``file_owners`` maps each de-duplicated file (sorted by path) to its
    effective owners, ``()`` when unowned.  ``owner_counts`` lists how many
    files each owner owns, by descending count then owner name.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.file_owners)

    @property
    def owned(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Share of owned files as a percentage rounded to two decimals.

        A repository without files is reported as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * self.owned / self.total, 2)


def winning_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def effective_owners(
    rules: Sequence[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each de-duplicated path, in sorted order, to its effective owners."""
    resolved = {}
    for path in sorted(set(map(repo_path, paths))):
        rule = winning_rule(rules, path)
        resolved[path] = rule.owners if rule else ()
    return resolved


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository's file list."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))
    winners = {path: winning_rule(rules, path) for path in files}

    file_owners = tuple(
        (path, rule.owners if rule else ()) for path, rule in winners.items()
    )
    unowned = tuple(path for path, owners in file_owners if not owners)

    counts = Counter(owner for _, owners in file_owners for owner in owners)
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    return CoverageReport(
        file_owners=file_owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, files, winners),
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
    )


def _dead_rules(
    rules: Sequence[CodeownersRule],
    files: Sequence[str],
    winners: dict[str, CodeownersRule | None],
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", tuple(overriding)))
    return tuple(dead)
