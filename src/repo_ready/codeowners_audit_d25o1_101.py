"""Audit how well a GitHub ``CODEOWNERS`` file covers a repository file list.

Parsing, pattern matching and owner validation are those of
:mod:`repo_ready.codeowners`: comments, anchored and unanchored patterns,
directory prefixes, glob wildcards and *last match wins* precedence, with lines
holding an invalid owner skipped.  This module adds per-file owner resolution,
per-owner file counts and a coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import CodeownersRule, parse_codeowners, resolve_owners
from .models import repo_path


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the 1-based line of the rule holding it."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners_by_path`` pairs every de-duplicated file with its effective owners
    (``()`` when unowned), sorted by path.  ``unowned`` is sorted.
    ``shadowed_rules`` and ``invalid_owners`` follow file order.
    ``owner_file_counts`` is sorted by owner.  ``coverage_percent`` is the share
    of owned files rounded to two decimals, ``100.0`` when there are no files.
    """

    owners_by_path: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    shadowed_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def resolve_file_owners(
    content: str, files: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each repository file to its effective owners, in path order.

    Paths are normalized and de-duplicated.  Raises ``TypeError`` when ``files``
    is a single string and ``ValueError`` for a path outside the repository.
    """
    return _resolve(parse_codeowners(content), _normalize(files))


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    A rule is shadowed (dead) when it matches at least one listed file but later
    rules override it for every file it matches.  A rule matching no listed file
    is not reported.  An owner repeated on one line counts each file once.

    Raises the same errors as :func:`resolve_file_owners`.
    """
    rules = parse_codeowners(content)
    paths = _normalize(files)
    owners_by_path = _resolve(rules, paths)
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)

    counts = Counter(
        owner for owners in owners_by_path.values() for owner in set(owners)
    )

    percent = Fraction(100)
    if paths:
        percent = Fraction(100 * (len(paths) - len(unowned)), len(paths))

    return CoverageReport(
        owners_by_path=tuple(owners_by_path.items()),
        unowned=unowned,
        shadowed_rules=_shadowed(rules, paths),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        owner_file_counts=tuple(sorted(counts.items())),
        coverage_percent=float(round(percent, 2)),
    )


def _normalize(files: Iterable[str]) -> tuple[str, ...]:
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    return tuple(sorted(set(map(repo_path, files))))


def _resolve(
    rules: tuple[CodeownersRule, ...], paths: tuple[str, ...]
) -> dict[str, tuple[str, ...]]:
    return {path: resolve_owners(rules, path) for path in paths}


def _shadowed(
    rules: tuple[CodeownersRule, ...], paths: tuple[str, ...]
) -> tuple[CodeownersRule, ...]:
    # Walk from the highest precedence down, claiming the files each rule wins.
    claimed: set[str] = set()
    shadowed = []
    for rule in reversed(rules):
        if rule.invalid_owners:
            continue
        matched = {path for path in paths if rule.matches(path)}
        if matched and matched <= claimed:
            shadowed.append(rule)
        claimed |= matched
    return tuple(reversed(shadowed))
