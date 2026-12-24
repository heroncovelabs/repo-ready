"""Audit ``CODEOWNERS`` coverage with per-owner file counts.

Parsing, pattern matching and owner validation are shared with
:mod:`repo_ready.codeowners`, so both modules agree on GitHub's semantics:
comments, anchored and unanchored patterns, directory prefixes, glob wildcards,
*last match wins*, and skipping any line that has an invalid owner.

This module adds effective-owner resolution for a whole file list, detection of
dead rules (shadowed or matching nothing), per-owner file counts and a coverage
percentage.  All results are ordered deterministically.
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
    "InvalidOwner",
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
    "pattern_matches",
    "resolve_file_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the 1-based line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``file_owners`` holds ``(path, owners)`` pairs sorted by path, with ``()``
    for unowned files.  ``shadowed_rules`` match at least one file but lose every
    match to later rules; ``unmatched_rules`` match no file at all.  Both are in
    line order, as is ``invalid_owners``.  ``owner_file_counts`` holds
    ``(owner, count)`` pairs sorted by owner.  ``coverage_percent`` is rounded
    to two decimals and is ``100.0`` for an empty file list.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    shadowed_rules: tuple[CodeownersRule, ...]
    unmatched_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    Raises ``ValueError`` for a path that is not a repository-relative file.
    """
    return CodeownersRule(1, pattern, ()).matches(_file_path(path))


def resolve_file_owners(
    content: str, files: Iterable[str]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return sorted ``(path, owners)`` pairs for the de-duplicated ``files``.

    Raises ``TypeError`` if ``files`` is a single string and ``ValueError`` for
    a path that is not a repository-relative file.
    """
    return audit_coverage(content, files).file_owners


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Paths are normalized and de-duplicated before counting.  A file is owned
    when the last valid rule matching it names at least one owner.  An owner
    repeated on one line is counted once per file.

    Raises ``TypeError`` if ``files`` is a single string and ``ValueError`` for
    a path that is not a repository-relative file.
    """
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths = sorted({_file_path(path) for path in files})
    rules = parse_codeowners(content)
    valid = [rule for rule in rules if not rule.invalid_owners]

    matched: set[int] = set()
    winning: set[int] = set()
    file_owners = []
    counts: Counter[str] = Counter()
    for path in paths:
        matches = [rule for rule in valid if rule.matches(path)]
        matched.update(rule.line for rule in matches)
        owners: tuple[str, ...] = ()
        if matches:
            winning.add(matches[-1].line)
            owners = matches[-1].owners
        file_owners.append((path, owners))
        counts.update(set(owners))

    unowned = tuple(path for path, owners in file_owners if not owners)
    percent = round(100 * (len(paths) - len(unowned)) / len(paths), 2) if paths else 100.0

    return CoverageReport(
        file_owners=tuple(file_owners),
        unowned=unowned,
        shadowed_rules=tuple(
            rule for rule in valid if rule.line in matched and rule.line not in winning
        ),
        unmatched_rules=tuple(rule for rule in valid if rule.line not in matched),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
        ),
        owner_file_counts=tuple(sorted(counts.items())),
        coverage_percent=percent,
    )


def _file_path(path: str) -> str:
    normalized = repo_path(path)
    if normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized
