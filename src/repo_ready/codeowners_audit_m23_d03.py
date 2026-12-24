"""Audit how well a GitHub ``CODEOWNERS`` file covers a list of repository files.

Parsing, pattern matching and owner validation are those of
:mod:`repo_ready.codeowners`: comments are skipped, patterns may be anchored,
directory prefixes or globs, the last matching rule wins, and a line with an
invalid owner is ignored when resolving.

On top of that, :func:`audit_coverage` reports the effective owners of every
file, unowned files, dead rules, invalid owner handles, per-owner file counts
and the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that decides the ownership of none of the files.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    override it for all of them (their line numbers are in ``shadowed_by``),
    and ``"unmatched"`` when it matches no file at all.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not a user, team, or email address."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``file_owners`` pairs each de-duplicated file with its effective owners
    (``()`` when unowned), sorted by path.  ``owner_file_counts`` is sorted by
    owner handle.  ``dead_rules`` and ``invalid_owners`` follow file order.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]

    @property
    def unowned(self) -> tuple[str, ...]:
        """Return the files without an owner, sorted."""
        return tuple(path for path, owners in self.file_owners if not owners)

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files, rounded to two decimal places.

        An empty file list counts as fully covered (``100.0``).
        """
        total = len(self.file_owners)
        if not total:
            return 100.0
        owned = total - len(self.unowned)
        return float(round(Fraction(100 * owned, total), 2))


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against repository-relative ``files``.

    Raises ``TypeError`` if ``content`` is not a string, or ``files`` is a
    single string or holds a non-string.  Raises ``ValueError`` for a path that
    is empty, absolute, or escapes the repository.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = _normalize(files)
    rules = parse_codeowners(content)
    active = tuple(rule for rule in rules if not rule.invalid_owners)

    matched: dict[int, list[str]] = {rule.line: [] for rule in active}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        for rule in active:
            if rule.matches(path):
                matched[rule.line].append(path)
                winners[path] = rule

    file_owners = tuple(
        (path, winners[path].owners if path in winners else ()) for path in paths
    )
    counts = Counter(owner for _, owners in file_owners for owner in set(owners))

    winning_lines = {rule.line for rule in winners.values()}
    dead_rules = []
    for rule in active:
        if rule.line in winning_lines:
            continue
        shadowed_by = tuple(sorted({winners[path].line for path in matched[rule.line]}))
        reason = "shadowed" if shadowed_by else "unmatched"
        dead_rules.append(DeadRule(rule.line, rule.pattern, reason, shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, owner)
        for rule in rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    )
    return CoverageReport(
        file_owners, tuple(dead_rules), invalid_owners, tuple(sorted(counts.items()))
    )


def _normalize(files: Iterable[str]) -> tuple[str, ...]:
    if isinstance(files, (str, bytes)):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths = set()
    for path in files:
        if not isinstance(path, str):
            raise TypeError(f"file path must be a string: {path!r}")
        normalized = repo_path(path)
        if normalized == ".":
            raise ValueError(f"file path must name a file: {path!r}")
        paths.add(normalized)
    return tuple(sorted(paths))
