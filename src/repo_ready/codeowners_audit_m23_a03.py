"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
``\\#`` escapes, directory prefixes, ``*``/``?``/``**`` wildcards, anchored
vs. unanchored patterns).  On top of that, :func:`audit_coverage` resolves the
effective owners of every file with GitHub's *last match wins* precedence and
reports:

- files no rule assigns an owner to;
- dead rules that never decide ownership of any file, either because later
  rules override every file they match (``"shadowed"``) or because they match
  no file at all (``"unmatched"``);
- owner handles that are not ``@user``, ``@org/team``, or an email address
  (as on GitHub, a rule with such a handle is ignored when resolving);
- per-owner file counts and the percentage of files that have an owner.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CoverageAudit",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "effective_rule",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A rule that decides ownership of no file.

    ``reason`` is ``"shadowed"`` (every matching file is won by a later rule,
    listed in ``overridden_by``) or ``"unmatched"`` (no file matches).
    """

    rule: CodeownersRule
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team, or email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageAudit:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``owners`` maps each de-duplicated file to its effective owners (``()``
    when unowned).  ``owner_counts`` maps each owner to the number of files
    they own.  ``coverage_percent`` is the owned share of files rounded to two
    decimals, and ``100.0`` when there are no files.
    """

    rules: tuple[CodeownersRule, ...]
    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule with valid owners that matches ``path``, if any."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_coverage(content: str, files: Iterable[str]) -> CoverageAudit:
    """Audit ``CODEOWNERS`` text against the repository's ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, path_owners in owners.items() if not path_owners)
    counts = Counter(owner for path_owners in owners.values() for owner in set(path_owners))

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", overriding))

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    )

    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0
    return CoverageAudit(
        rules=rules,
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
