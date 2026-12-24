"""Audit ``CODEOWNERS`` coverage for a list of repository files.

Parsing, pattern matching and owner syntax are those of
:mod:`repo_ready.codeowners`; this module adds effective-owner resolution for a
whole file list, dead-rule detection, per-owner file counts and a coverage
percentage.

As on GitHub, the last matching rule wins, a line with an invalid owner is
skipped when resolving, and a winning rule without owners leaves a file unowned.
A *dead* rule is a valid rule that matches at least one listed file but is
overridden by later rules for every file it matches.  Rules matching no listed
file are not reported.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersCoverage",
    "CodeownersRule",
    "DeadRule",
    "FileOwnership",
    "InvalidOwner",
    "audit_coverage",
    "is_valid_owner",
    "match_path",
    "parse_codeowners",
    "resolve_files",
]


@dataclass(frozen=True)
class FileOwnership:
    """Effective ownership of one file.

    ``line`` is the winning rule's line number, or ``None`` when no valid rule
    matches.  ``owners`` is empty when the file is unowned.
    """

    path: str
    owners: tuple[str, ...]
    line: int | None


@dataclass(frozen=True)
class DeadRule:
    """A shadowed rule and the sorted line numbers of the rules overriding it."""

    line: int
    pattern: str
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CodeownersCoverage:
    """Result of :func:`audit_coverage`.

    ``files`` and ``unowned`` are sorted by path, ``dead_rules`` and
    ``invalid_owners`` follow file order, and ``owner_counts`` holds
    ``(owner, file count)`` pairs sorted by owner.  A file with several owners
    counts once for each of them.  ``coverage_percent`` is the share of owned
    files rounded to two decimals, and ``100.0`` when there are no files.
    """

    files: tuple[FileOwnership, ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    Raises ``ValueError`` for an empty, absolute or escaping ``path``.
    """
    return CodeownersRule(1, pattern, ()).matches(_file_path(path))


def resolve_files(
    rules: Iterable[CodeownersRule], files: Iterable[str]
) -> tuple[FileOwnership, ...]:
    """Return the effective ownership of each file, de-duplicated and sorted.

    Raises ``TypeError`` when ``files`` is a single string, and ``ValueError``
    for an empty, absolute or escaping path.
    """
    ordered = tuple(rules)
    return tuple(_resolve(ordered, path) for path in _file_list(files))


def audit_coverage(content: str, files: Iterable[str]) -> CodeownersCoverage:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Raises the same errors as :func:`resolve_files`.
    """
    rules = parse_codeowners(content)
    resolved = resolve_files(rules, files)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        winners = {entry.line for entry in resolved if rule.matches(entry.path)}
        if winners and rule.line not in winners:
            # A matching valid rule guarantees every winner is a line number.
            shadowed_by = tuple(sorted(line for line in winners if line is not None))
            dead_rules.append(DeadRule(rule.line, rule.pattern, shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )
    counts = Counter(owner for entry in resolved for owner in set(entry.owners))
    unowned = tuple(entry.path for entry in resolved if not entry.owners)
    total = len(resolved)
    percent = round(100 * (total - len(unowned)) / total, 2) if total else 100.0

    return CodeownersCoverage(
        files=resolved,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=percent,
    )


def _file_path(path: str) -> str:
    normalized = repo_path(path)
    if normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


def _file_list(files: Iterable[str]) -> list[str]:
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    return sorted({_file_path(path) for path in files})


def _resolve(rules: tuple[CodeownersRule, ...], path: str) -> FileOwnership:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return FileOwnership(path, rule.owners, rule.line)
    return FileOwnership(path, (), None)
