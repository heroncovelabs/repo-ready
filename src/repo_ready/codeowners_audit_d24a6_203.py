"""Audit how well a GitHub ``CODEOWNERS`` file covers a list of repository files.

Parsing, owner validation and pattern matching are those of
:mod:`repo_ready.codeowners`, so both modules agree on GitHub's semantics: the
last matching rule wins, and a line with an invalid owner is skipped when
resolving.  This module adds the effective owners of every file, dead-rule
detection, per-owner file counts and a coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "InvalidOwner",
    "ShadowedRule",
    "audit_coverage",
    "parse_codeowners",
    "path_matches",
]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not a user, team, or email address."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class ShadowedRule:
    """A dead rule; ``overridden_by`` lists the later lines that replace it."""

    line: int
    pattern: str
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``effective_owners`` holds ``(path, owners)`` pairs sorted by path, and
    ``owner_counts`` holds ``(owner, file_count)`` pairs sorted by owner for
    every owner of at least one file.  A file with several owners counts once
    for each.  ``coverage_percent`` is the share of owned files rounded to two
    decimals, and ``100.0`` when there are no files.
    """

    effective_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    shadowed: tuple[ShadowedRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def path_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` matches the repository-relative ``path``.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    return CodeownersRule(0, pattern, ()).matches(repo_path(path))


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Paths are normalized and de-duplicated.  A valid rule is shadowed when it
    never wins for any file it matches, or when a later valid rule repeats its
    pattern exactly.  A rule that merely matches no file is not reported.

    Raises ``TypeError`` if ``files`` is a single string, and ``ValueError`` for
    absolute paths or paths escaping the repository.
    """
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths = sorted(set(map(repo_path, files)))
    rules = parse_codeowners(content)
    valid = tuple(rule for rule in rules if not rule.invalid_owners)
    matches = {path: tuple(rule for rule in valid if rule.matches(path)) for path in paths}

    effective = tuple(
        (path, matched[-1].owners if matched else ()) for path, matched in matches.items()
    )
    unowned = tuple(path for path, owners in effective if not owners)
    counts = Counter(owner for _, owners in effective for owner in set(owners))
    percent = Fraction(100 * (len(paths) - len(unowned)), len(paths)) if paths else Fraction(100)

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    )

    return CoverageReport(
        effective_owners=effective,
        unowned=unowned,
        shadowed=_shadowed_rules(valid, matches.values()),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=float(round(percent, 2)),
    )


def _shadowed_rules(
    rules: tuple[CodeownersRule, ...],
    matches: Iterable[tuple[CodeownersRule, ...]],
) -> tuple[ShadowedRule, ...]:
    """Return the dead rules, given the matching rules of every file."""
    winning_lines: set[int] = set()
    overriding: dict[int, set[int]] = {}
    for matched in matches:
        if not matched:
            continue
        winner = matched[-1].line
        winning_lines.add(winner)
        for rule in matched[:-1]:
            overriding.setdefault(rule.line, set()).add(winner)

    # A repeated pattern is dead even when no file currently matches it.
    last_line = {rule.pattern: rule.line for rule in rules}
    for rule in rules:
        if last_line[rule.pattern] != rule.line:
            overriding.setdefault(rule.line, {last_line[rule.pattern]})

    return tuple(
        ShadowedRule(rule.line, rule.pattern, tuple(sorted(overriding[rule.line])))
        for rule in rules
        if rule.line in overriding and rule.line not in winning_lines
    )
