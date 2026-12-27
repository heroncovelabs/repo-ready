"""Audit ``CODEOWNERS`` ownership coverage across a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners`, which
implements GitHub's rules: comments and blank lines are skipped, a pattern
without an inner ``/`` matches at any depth while others are anchored at the
root, directory prefixes own everything beneath them, ``*``/``?``/``**``
globs are supported, and the *last* matching rule wins.

:func:`audit_ownership` resolves the effective owners of every file and
reports unowned files, dead rules (never matching, or always overridden by a
later rule), invalid owner handles, per-owner file counts, and the coverage
percentage.  All collections are sorted so the report is deterministic.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "DeadRule",
    "InvalidOwner",
    "OwnershipReport",
    "audit_ownership",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is won by the later rules listed
    in ``shadowed_by`` (1-based line numbers).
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
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``owners`` maps each de-duplicated file (sorted) to its effective owners;
    ``owner_counts`` lists ``(owner, files)`` by descending count, then owner.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, rounded to two decimals (100 if empty)."""
        if not self.owners:
            return 100.0
        owned = self.total - len(self.unowned)
        return round(100 * owned / self.total, 2)


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipReport:
    """Resolve owners for ``files`` under ``CODEOWNERS`` text ``content``.

    As on GitHub, a rule containing an invalid owner is ignored when resolving
    ownership; it is reported in ``invalid_owners`` rather than as dead.
    """
    rules = parse_codeowners(content)
    valid_rules = [rule for rule in rules if not rule.invalid_owners]
    paths = sorted(set(map(repo_path, files)))

    winners: dict[str, CodeownersRule | None] = {}
    for path in paths:
        winners[path] = next((rule for rule in reversed(valid_rules) if rule.matches(path)), None)

    owners = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, path_owners in owners if not path_owners)
    counts = Counter(owner for _, path_owners in owners for owner in path_owners)

    return OwnershipReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(_dead_rules(valid_rules, paths, winners)),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.owners
            if not is_valid_owner(owner)
        ),
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )


def _dead_rules(
    rules: list[CodeownersRule],
    paths: list[str],
    winners: dict[str, CodeownersRule | None],
) -> Iterable[DeadRule]:
    for rule in rules:
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            yield DeadRule(rule.line, rule.pattern, "unmatched")
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            yield DeadRule(rule.line, rule.pattern, "shadowed", tuple(shadowed_by))
