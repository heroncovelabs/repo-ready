"""Audit ``CODEOWNERS`` coverage for a repository file list.

Parsing and pattern matching come from :mod:`repo_ready.codeowners`: comments
and blank lines are skipped, directory prefixes own everything beneath them,
``*``/``?``/``**`` globs are supported, and patterns containing a ``/`` are
anchored at the repository root.  This module resolves every file's effective
owners with *last match wins* precedence and reports:

- files no rule assigns an owner to;
- dead rules, i.e. rules that match files but are always overridden by later
  rules;
- owner handles that are not ``@user``, ``@org/team``, or an email address;
- per-owner file counts and the percentage of files with an owner.

As on GitHub, a line with an invalid owner is ignored when resolving.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule whose every matching file is owned by a later rule."""

    line: int
    pattern: str
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner handle on CODEOWNERS line ``line``."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``owners`` maps each de-duplicated file (sorted) to its effective owners.
    ``owner_counts`` is sorted by descending count, then owner handle.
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
        """Return the owned share of files as a percentage rounded to 2 places.

        A repository without files counts as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def winning_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule with valid owners matching ``path``, if any."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def effective_owners(rules: Sequence[CodeownersRule], paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each repository path (sorted, de-duplicated) to its owners."""
    resolved = {}
    for path in sorted(set(map(repo_path, paths))):
        rule = winning_rule(rules, path)
        resolved[path] = rule.owners if rule else ()
    return resolved


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against the repository's file list."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))
    winners = {path: winning_rule(rules, path) for path in files}

    owners = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, assigned in owners if not assigned)
    counts = Counter(owner for _, assigned in owners for owner in assigned)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if matched and all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule.line, rule.pattern, tuple(overriding)))

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    )

    return OwnershipReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )
