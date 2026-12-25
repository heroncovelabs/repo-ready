"""Audit how well a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
directory prefixes, anchored and unanchored globs, *last match wins*).  This
module resolves the effective owners of every file in a list and reports:

- unowned files, i.e. no valid rule matches or the winning rule has no owners;
- dead rules, i.e. valid rules that win for no file, either because later
  rules shadow every file they match or because they match nothing;
- invalid owner handles (rules holding one are ignored, as on GitHub);
- per-owner file counts and the percentage of files that have an owner.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``shadowed_by`` lists, sorted, the lines of the later rules that win for
    the files this rule matches; it is empty when the rule matches no file.
    """

    rule: CodeownersRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, sorted, to its effective owners.
    ``owner_counts`` is ordered by descending count, then owner name.
    ``coverage_percent`` is rounded to two decimals and ``100.0`` when there
    are no files.
    """

    owners: Mapping[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: Mapping[str, int]
    coverage_percent: float


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each de-duplicated path, sorted, to the owners of its winning rule."""
    rules = tuple(rules)
    result = {}
    for path in sorted(set(map(repo_path, paths))):
        rule = _winning_rule(rules, path)
        result[path] = rule.owners if rule else ()
    return result


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository's file list."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    owners: dict[str, tuple[str, ...]] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in files:
        rule = _winning_rule(rules, path)
        owners[path] = rule.owners if rule else ()
        if rule:
            winners[path] = rule

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    counts = Counter(owner for file_owners in owners.values() for owner in set(file_owners))
    owner_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    unowned = tuple(path for path in files if not owners[path])
    owned = len(files) - len(unowned)
    coverage_percent = round(100 * owned / len(files), 2) if files else 100.0

    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
        coverage_percent=coverage_percent,
    )


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None
