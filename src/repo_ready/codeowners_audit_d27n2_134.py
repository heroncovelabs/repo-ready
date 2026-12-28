"""Coverage auditor for GitHub ``CODEOWNERS`` files.

Builds on :mod:`repo_ready.codeowners` (parsing and pattern matching) and adds
a report over a repository file list:

- the effective owners of every file, using GitHub's *last match wins* rule
  (lines with an invalid owner token are skipped, as GitHub does);
- files that end up unowned, including files whose winning rule has no owners;
- per-owner file counts, sorted by owner;
- invalid owner handles, with their line numbers;
- dead rules: valid rules that match at least one file yet win for none of
  them because later rules always override them;
- the coverage percentage (owned files / all distinct files, 2 decimals).

File paths are normalised with :func:`repo_ready.models.repo_path` and
de-duplicated, so the report is deterministic for any input order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is neither a user, a team, nor an email address."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``resolved`` maps every distinct file (sorted) to its effective owners;
    ``owned`` and ``unowned`` partition those files.  ``owner_counts`` holds
    ``(owner, number of files)`` pairs sorted by owner; a file with several
    owners counts once for each of them.  ``dead_rules`` lists the 1-based line
    numbers of valid rules that match files but win for none.
    """

    rules: tuple[CodeownersRule, ...]
    resolved: tuple[tuple[str, tuple[str, ...]], ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    invalid_owners: tuple[InvalidOwner, ...]
    dead_rules: tuple[int, ...]

    @property
    def total(self) -> int:
        """Number of distinct files audited."""
        return len(self.resolved)

    @property
    def coverage_percent(self) -> float:
        """Percentage of files with an owner, rounded to 2 decimals.

        ``100.0`` when there are no files.
        """
        if not self.total:
            return 100.0
        return round(100 * len(self.owned) / self.total, 2)

    def count_for(self, owner: str) -> int:
        """Return how many files ``owner`` owns (``0`` when none)."""
        for name, count in self.owner_counts:
            if name == owner:
                return count
        return 0


def normalise_files(files: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated, normalised repository paths.

    Raises ``TypeError`` for a bare string or a non-string entry, and
    ``ValueError`` for an empty path (after stripping whitespace).
    """
    if isinstance(files, (str, bytes)):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths: set[str] = set()
    for item in files:
        if not isinstance(item, str):
            raise TypeError(f"file path must be a string, not {type(item).__name__}")
        stripped = item.strip()
        if not stripped:
            raise ValueError("file path must not be empty")
        normalised = repo_path(stripped)
        if normalised in ("", "."):
            raise ValueError(f"file path {item!r} does not name a file")
        paths.add(normalised)
    return tuple(sorted(paths))


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def find_invalid_owners(rules: Iterable[CodeownersRule]) -> tuple[InvalidOwner, ...]:
    """Return one :class:`InvalidOwner` per bad owner token, in file order."""
    return tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    ``content`` must be a string (``TypeError`` otherwise); ``files`` is an
    iterable of repository-relative paths, validated by :func:`normalise_files`.
    """
    if not isinstance(content, str):
        raise TypeError("CODEOWNERS content must be a string")
    rules = parse_codeowners(content)
    paths = normalise_files(files)

    resolved: list[tuple[str, tuple[str, ...]]] = []
    owned: list[str] = []
    unowned: list[str] = []
    counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        owners = rule.owners if rule else ()
        resolved.append((path, owners))
        if rule:
            winners[path] = rule
        if owners:
            owned.append(path)
            for owner in owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    dead: list[int] = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            dead.append(rule.line)

    return CoverageReport(
        rules=rules,
        resolved=tuple(resolved),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
        invalid_owners=find_invalid_owners(rules),
        dead_rules=tuple(dead),
    )
