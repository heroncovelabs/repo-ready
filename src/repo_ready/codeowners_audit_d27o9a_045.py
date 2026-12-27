"""Audit how well a ``CODEOWNERS`` file covers a repository's files.

Parsing, path matching and owner validation are those of
:mod:`repo_ready.codeowners`: comments are skipped, the last matching rule
wins, a line with an invalid owner is ignored when resolving, and a rule
without owners leaves its paths unowned.  This module adds per-file effective
owners, dead-rule detection, per-owner file counts and a coverage percentage.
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
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "is_valid_owner",
    "match_path",
    "parse_codeowners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the 1-based line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A shadowed rule; ``overridden_by`` holds the later lines that beat it."""

    line: int
    pattern: str
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``file_owners`` pairs each de-duplicated path with its effective owners,
    sorted by path.  ``owner_counts`` pairs each effective owner with the number
    of files it owns, sorted by owner.  ``unowned`` is sorted by path, while
    ``dead_rules`` and ``invalid_owners`` follow file order.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files (0-100, two decimals).

        An empty file list counts as fully covered (``100.0``).
        """
        total = len(self.file_owners)
        if not total:
            return 100.0
        return float(round(Fraction(100 * (total - len(self.unowned)), total), 2))


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    Raises ``ValueError`` if ``path`` is not a repository-relative file path.
    """
    return CodeownersRule(1, pattern, ()).matches(_file_path(path))


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    A valid rule is dead when it can never take effect: either it matches some
    listed files but later rules win all of them, or a later valid rule repeats
    its exact pattern.  A rule that merely matches no listed file is not dead.

    Raises ``TypeError`` if ``files`` is a single string or holds a non-string,
    and ``ValueError`` for an empty, absolute or repository-escaping path.
    """
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths = sorted({_file_path(path) for path in files})
    rules = parse_codeowners(content)
    valid = tuple(rule for rule in rules if not rule.invalid_owners)

    matched: dict[int, list[str]] = {rule.line: [] for rule in valid}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        for rule in valid:
            if rule.matches(path):
                matched[rule.line].append(path)
                winners[path] = rule

    dead = []
    for index, rule in enumerate(valid):
        repeats = {later.line for later in valid[index + 1 :] if later.pattern == rule.pattern}
        hits = matched[rule.line]
        never_wins = bool(hits) and all(winners[path] is not rule for path in hits)
        if repeats or never_wins:
            overriding = repeats | {winners[path].line for path in hits}
            dead.append(DeadRule(rule.line, rule.pattern, tuple(sorted(overriding))))

    file_owners = tuple(
        (path, winners[path].owners if path in winners else ()) for path in paths
    )
    # A handle listed twice on one line still owns each file only once.
    counts = Counter(owner for _, owners in file_owners for owner in set(owners))

    return CoverageReport(
        file_owners=file_owners,
        unowned=tuple(path for path, owners in file_owners if not owners),
        dead_rules=tuple(dead),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items())),
    )


def _file_path(path: str) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be a string: {path!r}")
    normalized = repo_path(path)
    if normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized
