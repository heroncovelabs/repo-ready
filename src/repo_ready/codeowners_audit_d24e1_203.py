"""Audit how completely a GitHub ``CODEOWNERS`` file covers a repository.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` maps every path to its effective owners, and
``audit_coverage`` reports unowned paths, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage.

Patterns follow the gitignore-style subset GitHub supports (case-sensitive):

- a pattern whose only ``/`` is a trailing one, or that has none, matches at
  any depth; any other ``/`` anchors it at the repository root;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; a ``**`` segment spans directories;
- a backslash escapes the next character, e.g. ``my\\ file.txt``.

The last matching rule wins, and a winning rule without owners leaves the path
unowned.  As on GitHub, lines with an invalid owner or with unsupported syntax
(``!`` negation, ``[ ]`` ranges, a leading ``\\#``) are skipped when resolving.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .codeowners import is_valid_owner
from .models import repo_path

__all__ = [
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "OwnerRule",
    "audit_coverage",
    "parse_codeowners",
    "resolve_owners",
]

_PATTERN_TOKEN_RE = re.compile(r"\s*((?:\\.|\S)+)")
_GLOB_TOKEN_RE = re.compile(r"\\.|\*+|\?|.")
_CATCH_ALL_PATTERNS = frozenset({"*", "**", "/**", "**/*", "/**/*"})


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def supported(self) -> bool:
        """Return ``True`` when GitHub supports the pattern's syntax."""
        return (
            not self.pattern.startswith(("!", "\\#"))
            and not any(char in self.pattern for char in "[]")
            and bool(self.pattern.strip("/"))
        )

    @property
    def effective(self) -> bool:
        """Return ``True`` when the rule takes part in owner resolution."""
        return self.supported and not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return self.supported and _compile(self.pattern).fullmatch(repo_path(path)) is not None


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the line it appears on."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership, and the later lines overriding it."""

    line: int
    pattern: str
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners_by_path`` holds ``(path, owners)`` pairs sorted by path, and
    ``unowned`` the sorted paths without owners.  ``owner_counts`` holds
    ``(owner, files)`` pairs sorted by owner; owners of effective rules that
    end up with no files are listed with ``0``, and a file with several owners
    counts once for each.  ``dead_rules``, ``unmatched_rules`` (rules matching
    no given path and not known to be shadowed), ``unsupported_rules`` and
    ``invalid_owners`` are in file order.
    """

    owners_by_path: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    dead_rules: tuple[DeadRule, ...]
    unmatched_rules: tuple[OwnerRule, ...]
    unsupported_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]

    @property
    def total_files(self) -> int:
        return len(self.owners_by_path)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share rounded to 2 decimals; ``100.0`` for no files.

        Rounding never reports ``100.0`` while a path is unowned, nor ``0.0``
        while one is owned.
        """
        if not self.unowned:
            return 100.0
        if not self.owned_files:
            return 0.0
        percent = round(100 * self.owned_files / self.total_files, 2)
        return min(max(percent, 0.01), 99.99)


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped, and an owner token starting with
    ``#`` begins a trailing comment.  Repeated owners on a line are collapsed;
    invalid owners and unsupported patterns are kept so they can be reported.
    """
    rules = []
    for number, raw in enumerate(content.removeprefix("\ufeff").splitlines(), start=1):
        match = _PATTERN_TOKEN_RE.match(raw)
        if match is None or match[1].startswith("#"):
            continue
        owners: list[str] = []
        for token in raw[match.end() :].split():
            if token.startswith("#"):
                break
            if token not in owners:
                owners.append(token)
        rules.append(OwnerRule(number, match[1], tuple(owners)))
    return tuple(rules)


def resolve_owners(
    rules: Iterable[OwnerRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each normalized path, in sorted order, to its effective owners.

    Unowned paths map to ``()``.  Raises ``ValueError`` for paths outside the
    repository.
    """
    effective = [rule for rule in rules if rule.effective]
    resolved = {}
    for path in _normalize(paths):
        matching = _matching_rules(effective, path)
        resolved[path] = matching[-1].owners if matching else ()
    return resolved


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    An effective rule is dead when later rules override it for every path it
    matches.  A rule matching none of ``paths`` is dead only if a later rule is
    equivalent or matches everything; otherwise it is reported as unmatched.
    Raises ``ValueError`` for paths outside the repository.
    """
    rules = parse_codeowners(content)
    effective = [rule for rule in rules if rule.effective]

    resolved: dict[str, tuple[str, ...]] = {}
    winning_lines: set[int] = set()
    overriders: dict[int, set[int]] = {}
    for path in _normalize(paths):
        matching = _matching_rules(effective, path)
        resolved[path] = matching[-1].owners if matching else ()
        if matching:
            winner = matching[-1].line
            winning_lines.add(winner)
            for rule in matching[:-1]:
                overriders.setdefault(rule.line, set()).add(winner)

    dead, unmatched = [], []
    for index, rule in enumerate(effective):
        if rule.line in winning_lines:
            continue
        lines = overriders.get(rule.line) or {
            later.line for later in effective[index + 1 :] if _covers(later, rule)
        }
        if lines:
            dead.append(DeadRule(rule.line, rule.pattern, tuple(sorted(lines))))
        else:
            unmatched.append(rule)

    counts = {owner: 0 for rule in effective for owner in rule.owners}
    for owners in resolved.values():
        for owner in owners:
            counts[owner] += 1

    return CoverageReport(
        owners_by_path=tuple(resolved.items()),
        unowned=tuple(path for path, owners in resolved.items() if not owners),
        owner_counts=tuple(sorted(counts.items())),
        dead_rules=tuple(dead),
        unmatched_rules=tuple(unmatched),
        unsupported_rules=tuple(rule for rule in rules if not rule.supported),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
    )


def _normalize(paths: Iterable[str]) -> list[str]:
    return sorted({repo_path(path) for path in paths})


def _matching_rules(effective: list[OwnerRule], path: str) -> list[OwnerRule]:
    return [rule for rule in effective if _compile(rule.pattern).fullmatch(path)]


def _covers(later: OwnerRule, earlier: OwnerRule) -> bool:
    """Whether ``later`` provably matches every path ``earlier`` can match."""
    return (
        later.pattern in _CATCH_ALL_PATTERNS
        or _compile(later.pattern).pattern == _compile(earlier.pattern).pattern
    )


@lru_cache(maxsize=4096)
def _compile(pattern: str) -> re.Pattern[str]:
    """Translate a supported pattern into a regex for whole file paths."""
    dir_only = pattern.endswith("/")
    body = pattern.removesuffix("/")
    anchored = "/" in body
    segments = body.removeprefix("/").split("/")

    out = [] if anchored else ["(?:.+/)?"]
    for index, segment in enumerate(segments[:-1]):
        if segment != "**":
            out.append(_translate(segment) + "/")
        elif index == 0 or segments[index - 1] != "**":
            out.append("(?:.+/)?")

    last = segments[-1]
    out.append(".+" if last == "**" else _translate(last))
    if dir_only:
        out.append("/.+")
    elif last != "**" and not (anchored and last == "*"):
        out.append("(?:/.+)?")
    return re.compile("".join(out), re.DOTALL)


def _translate(segment: str) -> str:
    """Translate one path segment; wildcards never cross ``/``."""
    out = []
    for token in _GLOB_TOKEN_RE.findall(segment):
        if token.startswith("*"):
            out.append("[^/]*")
        elif token == "?":
            out.append("[^/]")
        elif len(token) == 2:
            out.append(re.escape(token[1]))
        else:
            out.append(re.escape(token))
    return "".join(out)
