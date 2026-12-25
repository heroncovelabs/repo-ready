"""Audit how completely a GitHub ``CODEOWNERS`` file covers a repository.

``parse_rules`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_all`` maps every path of a file list to its effective owners, and
``audit_coverage`` reports unowned paths, shadowed rules, invalid owner handles,
per-owner file counts and the coverage percentage.  Nothing is read from disk.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  any other pattern is anchored at the repository root;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories;
- a backslash makes the next character literal, so ``\\ `` embeds a space.

The last matching rule wins, and a winning rule without owners leaves the path
unowned.  As on GitHub, a line with an invalid owner or with unsupported pattern
syntax (``!`` negation, ``[ ]`` ranges, a leading ``\\#``) is skipped entirely.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .codeowners import is_valid_owner
from .models import repo_path

__all__ = [
    "CoverageAudit",
    "InvalidOwner",
    "OwnerRule",
    "ShadowedRule",
    "audit_coverage",
    "parse_rules",
    "resolve_all",
]

_PATTERN_TOKEN_RE = re.compile(r"(?:\\.|\S)+")
_UNSUPPORTED_RE = re.compile(r"!|\\#|(?:\\.|[^\\\[])*\[")
_MATCH_ALL = frozenset({"*", "**", "/**", "**/*", "/**/*"})


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def supported(self) -> bool:
        """Return ``False`` when the pattern uses syntax GitHub rejects."""
        return not _UNSUPPORTED_RE.match(self.pattern)

    @property
    def effective(self) -> bool:
        """Return ``True`` when GitHub would apply the line at all."""
        return self.supported and not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return self.supported and _matches(self.pattern, _file_path(path))


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not ``@user``, ``@org/team`` or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class ShadowedRule:
    """A rule that can never win; ``overridden_by`` lists the winning lines."""

    line: int
    pattern: str
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageAudit:
    """Result of :func:`audit_coverage`.

    ``owned`` and ``unowned`` partition the de-duplicated paths, both sorted.
    ``owner_counts`` holds ``(owner, files)`` pairs sorted by owner; a file with
    several owners counts once for each.  Other tuples are in line order.
    """

    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    shadowed: tuple[ShadowedRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    unsupported: tuple[OwnerRule, ...]

    @property
    def total(self) -> int:
        """Return the number of distinct audited paths."""
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share in percent, rounded to two decimals.

        An empty file list is fully covered; ``100.0`` is never reported while
        a path is unowned.
        """
        if not self.unowned:
            return 100.0
        return min(round(100 * len(self.owned) / self.total, 2), 99.99)


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped, and an owner token starting with
    ``#`` begins a trailing comment.  Invalid lines are kept for reporting.
    """
    rules = []
    for number, raw in enumerate(content.removeprefix("\ufeff").splitlines(), start=1):
        text = raw.lstrip()
        token = _PATTERN_TOKEN_RE.match(text)
        if token is None or text.startswith("#"):
            continue
        owners = []
        for owner in text[token.end() :].split():
            if owner.startswith("#"):
                break
            owners.append(owner)
        rules.append(OwnerRule(number, token.group(), tuple(owners)))
    return tuple(rules)


def resolve_all(
    rules: Iterable[OwnerRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each distinct path, in sorted order, to its effective owners.

    Unowned paths map to ``()``.  Raises ``ValueError`` for a path outside the
    repository and ``TypeError`` when ``paths`` is a bare string.
    """
    ordered = tuple(rules)
    resolved = {}
    for path in _normalize_paths(paths):
        matching = _matching_rules(ordered, path)
        resolved[path] = matching[-1].owners if matching else ()
    return resolved


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageAudit:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``.

    A rule is shadowed when later rules win every path it matches.  A rule that
    matches no path is shadowed only if a later rule repeats its pattern or
    matches everything.  Skipped lines neither shadow nor are shadowed.

    Handles are case-insensitive on GitHub, so counts merge spellings that
    differ only by case under the one appearing first in the file.
    """
    rules = parse_rules(content)
    spelling: dict[str, str] = {}
    for rule in rules:
        if rule.effective:
            for owner in rule.owners:
                spelling.setdefault(owner.lower(), owner)

    owned, unowned = [], []
    counts: dict[str, int] = {}
    winning_lines: set[int] = set()
    overriders: dict[int, set[int]] = {}
    for path in _normalize_paths(paths):
        matching = _matching_rules(rules, path)
        if not matching:
            unowned.append(path)
            continue
        winner = matching[-1]
        winning_lines.add(winner.line)
        for rule in matching[:-1]:
            overriders.setdefault(rule.line, set()).add(winner.line)
        (owned if winner.owners else unowned).append(path)
        for key in {owner.lower() for owner in winner.owners}:
            counts[key] = counts.get(key, 0) + 1

    shadowed = []
    for index, rule in enumerate(rules):
        if not rule.effective or rule.line in winning_lines:
            continue
        lines = overriders.get(rule.line) or _covering_lines(rule, rules[index + 1 :])
        if lines:
            shadowed.append(ShadowedRule(rule.line, rule.pattern, tuple(sorted(lines))))

    return CoverageAudit(
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple((spelling[key], counts[key]) for key in sorted(counts)),
        shadowed=tuple(shadowed),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        unsupported=tuple(rule for rule in rules if not rule.supported),
    )


def _file_path(path: str) -> str:
    normalized = repo_path(path)
    if normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


def _normalize_paths(paths: Iterable[str]) -> list[str]:
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of paths, not a string")
    return sorted({_file_path(path) for path in paths})


def _matching_rules(rules: tuple[OwnerRule, ...], path: str) -> list[OwnerRule]:
    return [rule for rule in rules if rule.effective and _matches(rule.pattern, path)]


def _covering_lines(rule: OwnerRule, later: tuple[OwnerRule, ...]) -> set[int]:
    """Return the last later line that covers ``rule`` whatever the file list."""
    lines = [
        other.line
        for other in later
        if other.effective and (other.pattern == rule.pattern or other.pattern in _MATCH_ALL)
    ]
    return set(lines[-1:])


def _matches(pattern: str, path: str) -> bool:
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        return False
    regex = _compile(body, pattern.startswith("/") or "/" in body)
    if not dir_only and regex.fullmatch(path):
        return True
    if not dir_only and (body == "*" or body.endswith("/*")):
        return False
    parts = path.split("/")
    return any(regex.fullmatch("/".join(parts[:end])) for end in range(1, len(parts)))


@lru_cache(maxsize=1024)
def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    """Translate ``body``, a pattern without its outer slashes, to a regex."""
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        segment_start = i == 0 or body[i - 1] == "/"
        if segment_start and body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif segment_start and body[i:] == "**":
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            while body.startswith("*", i):
                i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            if body[i] == "\\" and i + 1 < len(body):
                i += 1
            out.append(re.escape(body[i]))
            i += 1
    return re.compile("".join(out), re.DOTALL)
