"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing, pattern matching and owner validation follow
:mod:`repo_ready.codeowners`, so both audits agree on GitHub's semantics:

- ``#`` starts a comment;
- a trailing ``/`` matches everything beneath a directory;
- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- the last matching rule wins, and a rule without owners leaves paths unowned;
- a line with an invalid owner is skipped entirely when resolving.

This module adds effective ownership per file, per-owner file counts and a
coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that can never take effect because later rules override it.

    ``overridden_by`` holds the sorted line numbers of the overriding rules.
    """

    line: int
    pattern: str
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``ownership`` holds ``(path, owners)`` pairs sorted by path, with ``()`` for
    unowned paths.  ``owner_counts`` holds ``(owner, file count)`` pairs sorted
    by owner; a file with several owners counts once for each of them.
    ``coverage_percent`` is the share of files with an owner, rounded to two
    decimals, and ``100.0`` for an empty file list.
    """

    ownership: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    Raises ``ValueError`` for an absolute path or one escaping the repository.
    """
    return CodeownersRule(1, pattern, ()).matches(repo_path(path))


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Paths are normalized and de-duplicated.  A valid rule is dead when it
    matches listed files but wins for none of them, or when a later valid rule
    repeats its pattern.

    Raises ``TypeError`` if ``files`` is a single string, and ``ValueError`` for
    an absolute path or one escaping the repository.
    """
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths = sorted({repo_path(path) for path in files})
    rules = parse_codeowners(content)
    valid = tuple(rule for rule in rules if not rule.invalid_owners)

    matches = {rule: tuple(p for p in paths if rule.matches(p)) for rule in valid}
    winners: dict[str, CodeownersRule] = {}
    for rule in valid:
        for path in matches[rule]:
            winners[path] = rule

    ownership = tuple(
        (path, winners[path].owners if path in winners else ()) for path in paths
    )
    unowned = tuple(path for path, owners in ownership if not owners)
    counts = Counter(owner for _, owners in ownership for owner in set(owners))
    coverage = (
        round(100 * (len(paths) - len(unowned)) / len(paths), 2) if paths else 100.0
    )

    return CoverageReport(
        ownership=ownership,
        unowned=unowned,
        dead_rules=_dead_rules(valid, matches, winners),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _dead_rules(
    rules: tuple[CodeownersRule, ...],
    matches: dict[CodeownersRule, tuple[str, ...]],
    winners: dict[str, CodeownersRule],
) -> tuple[DeadRule, ...]:
    dead = []
    for index, rule in enumerate(rules):
        matched = matches[rule]
        if any(winners[path] is rule for path in matched):
            continue
        overriding = {winners[path].line for path in matched}
        overriding.update(
            later.line for later in rules[index + 1 :] if later.pattern == rule.pattern
        )
        if overriding:
            dead.append(DeadRule(rule.line, rule.pattern, tuple(sorted(overriding))))
    return tuple(dead)
