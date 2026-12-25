"""Audit which repository files a GitHub ``CODEOWNERS`` file leaves unowned.

Parsing, pattern matching and owner validation are those of
:mod:`repo_ready.codeowners`, so both modules always agree.  This module adds
resolution for a whole file list and ownership statistics.

As there, the last matching rule wins, a line with an invalid owner is skipped
when resolving, and a winning rule without owners leaves a path unowned.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CoverageReport",
    "InvalidOwner",
    "ShadowedRule",
    "CodeownersRule",
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_files",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token found on a 1-based ``line``."""

    line: int
    owner: str


@dataclass(frozen=True)
class ShadowedRule:
    """A dead rule: it matches files, but later rules win for all of them.

    ``overridden_by`` holds the sorted line numbers of the winning rules.
    """

    line: int
    pattern: str
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` pairs each file (sorted by path) with its effective owners.
    ``owner_counts`` pairs each effective owner (sorted by handle) with the
    number of files it owns; a file with several owners counts for each.
    ``coverage_percent`` is the share of owned files, rounded to two decimal
    places, and ``100.0`` when there are no files.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    shadowed: tuple[ShadowedRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def resolve_files(content: str, files: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Return the effective owners of every file, keyed by path in sorted order.

    Paths are normalized and de-duplicated; unowned files map to ``()``.

    Raises ``TypeError`` if ``files`` is a single string and ``ValueError`` for
    absolute paths or paths escaping the repository.
    """
    winners = _winners(parse_codeowners(content), _normalize(files))
    return {path: rule.owners if rule else () for path, rule in winners.items()}


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Rules matching no file are not reported as shadowed, and neither are rules
    with invalid owners, which are reported in ``invalid_owners`` instead (in
    line order, then token order).

    Raises the same errors as :func:`resolve_files`.
    """
    rules = parse_codeowners(content)
    paths = _normalize(files)
    winners = _winners(rules, paths)

    owners = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, names in owners if not names)
    counts = Counter(name for _, names in owners for name in set(names))
    share = Fraction(len(paths) - len(unowned), len(paths)) if paths else Fraction(1)

    shadowed = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [winners[path] for path in paths if rule.matches(path)]
        if matched and rule not in matched:
            lines = tuple(sorted({winner.line for winner in matched if winner}))
            shadowed.append(ShadowedRule(rule.line, rule.pattern, lines))

    return CoverageReport(
        owners=owners,
        unowned=unowned,
        shadowed=tuple(shadowed),
        invalid_owners=tuple(
            InvalidOwner(rule.line, token) for rule in rules for token in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=float(round(share * 100, 2)),
    )


def _normalize(files: Iterable[str]) -> list[str]:
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    return sorted({repo_path(path) for path in files})


def _winners(
    rules: tuple[CodeownersRule, ...], paths: list[str]
) -> dict[str, CodeownersRule | None]:
    valid = [rule for rule in reversed(rules) if not rule.invalid_owners]
    return {path: next((rule for rule in valid if rule.matches(path)), None) for path in paths}
