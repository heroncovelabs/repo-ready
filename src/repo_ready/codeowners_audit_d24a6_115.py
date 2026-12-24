"""Audit how completely a GitHub ``CODEOWNERS`` file covers a repository.

:func:`parse_codeowners` turns the text into ordered :class:`OwnerRule` entries,
:func:`resolve_owners` returns the effective owners of one path, and
:func:`audit_coverage` resolves a whole file list and reports unowned files,
dead rules, invalid lines, per-owner file counts and a coverage percentage.
Everything is pure and offline: the output depends only on the arguments.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern with a leading or inner ``/`` is anchored at the repository root;
  any other pattern matches at every depth;
- a trailing ``/`` matches a directory, i.e. every file beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment after a ``/`` (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``, while a ``**`` segment spans any number of
  directories;
- a backslash makes the next character literal, so ``my\\ file`` holds a space;
- matching is case-sensitive.

The last matching rule wins, and a winning rule without owners leaves the file
unowned.  As on GitHub, a line with an invalid owner or unsupported pattern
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
    "INVALID_OWNER",
    "INVALID_PATTERN",
    "SHADOWED",
    "UNMATCHED",
    "CoverageAudit",
    "DeadRule",
    "FileOwnership",
    "InvalidEntry",
    "OwnerRule",
    "audit_coverage",
    "parse_codeowners",
    "resolve_owners",
]

INVALID_OWNER = "invalid-owner"
INVALID_PATTERN = "invalid-pattern"
SHADOWED = "shadowed"
UNMATCHED = "unmatched"

_PATTERN_TOKEN = re.compile(r"(?:\\.|[^\s\\]|\\$)+")
_GLOB_TOKEN = re.compile(r"\\.|\*+|.", re.DOTALL)
_MATCH_ALL = frozenset({"*", "**", "/**", "**/*", "/**/*"})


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
    def is_active(self) -> bool:
        """Return ``True`` unless GitHub would skip this line as invalid."""
        return _pattern_is_valid(self.pattern) and not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository file ``path``.

        Unsupported patterns match nothing.
        """
        return _matches(self.pattern, _file_path(path))


@dataclass(frozen=True)
class FileOwnership:
    """Effective owners of ``path`` and the winning rule's line, if any."""

    path: str
    owners: tuple[str, ...]
    line: int | None

    def to_dict(self) -> dict[str, object]:
        return {"path": self.path, "owners": list(self.owners), "line": self.line}


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that decides the owners of no file.

    ``reason`` is ``"shadowed"`` when later rules override it, with their line
    numbers in ``overridden_by``, or ``"unmatched"`` when it matches no file.
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "line": self.line,
            "pattern": self.pattern,
            "reason": self.reason,
            "overridden_by": list(self.overridden_by),
        }


@dataclass(frozen=True)
class InvalidEntry:
    """An invalid token: ``kind`` is ``"invalid-owner"`` or ``"invalid-pattern"``."""

    line: int
    kind: str
    token: str

    def to_dict(self) -> dict[str, object]:
        return {"line": self.line, "kind": self.kind, "token": self.token}


@dataclass(frozen=True)
class CoverageAudit:
    """Result of :func:`audit_coverage`.

    ``files`` is sorted by path; ``dead_rules`` and ``invalid_entries`` are in
    file order.  ``owner_counts`` is sorted by owner and lists every owner of a
    valid rule, including those that end up with no files; a file with several
    owners counts once for each of them.
    """

    files: tuple[FileOwnership, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_entries: tuple[InvalidEntry, ...]
    owner_counts: dict[str, int]

    @property
    def unowned(self) -> tuple[str, ...]:
        """Return the sorted paths that have no effective owner."""
        return tuple(entry.path for entry in self.files if not entry.owners)

    @property
    def shadowed_rules(self) -> tuple[DeadRule, ...]:
        """Return the dead rules that later rules override."""
        return tuple(rule for rule in self.dead_rules if rule.reason == SHADOWED)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files as a percentage with two decimals.

        It is ``100.0`` only when no file is unowned, which includes an empty
        file list; rounding never hides an unowned file.
        """
        unowned = len(self.unowned)
        if not unowned:
            return 100.0
        total = len(self.files)
        return min(round(100 * (total - unowned) / total, 2), 99.99)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_files": len(self.files),
            "coverage_percent": self.coverage_percent,
            "owner_counts": dict(self.owner_counts),
            "unowned": list(self.unowned),
            "dead_rules": [rule.to_dict() for rule in self.dead_rules],
            "invalid_entries": [entry.to_dict() for entry in self.invalid_entries],
            "files": [entry.to_dict() for entry in self.files],
        }


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped, and an owner token starting with
    ``#`` begins a trailing comment.  Repeated owners on a line are collapsed.
    Invalid lines are kept so the audit can report them.
    """
    rules = []
    for number, raw in enumerate(content.removeprefix("\ufeff").splitlines(), start=1):
        line = raw.lstrip()
        match = _PATTERN_TOKEN.match(line)
        if match is None or line.startswith("#"):
            continue
        owners: list[str] = []
        for token in line[match.end() :].split():
            if token.startswith("#"):
                break
            if token not in owners:
                owners.append(token)
        rules.append(OwnerRule(number, match.group(), tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    Raises ``ValueError`` when ``path`` is not a repository-relative file path.
    """
    active = [rule for rule in rules if rule.is_active]
    winner = _winning_rule(active, _file_path(path))
    return winner.owners if winner else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageAudit:
    """Audit ``CODEOWNERS`` text against the repository files in ``paths``.

    Paths are normalized and de-duplicated, so their order does not matter.

    Raises:
        TypeError: ``paths`` is a bare string instead of a collection of paths.
        ValueError: a path is blank, absolute, or escapes the repository.
    """
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of paths, not a string")
    rules = parse_codeowners(content)
    active = [rule for rule in rules if rule.is_active]
    counts = {owner: 0 for owner in sorted({o for rule in active for o in rule.owners})}

    files = []
    winners: dict[str, int] = {}
    for path in sorted({_file_path(path) for path in paths}):
        winner = _winning_rule(active, path)
        if winner is None:
            files.append(FileOwnership(path, (), None))
            continue
        winners[path] = winner.line
        files.append(FileOwnership(path, winner.owners, winner.line))
        for owner in winner.owners:
            counts[owner] += 1

    return CoverageAudit(
        files=tuple(files),
        dead_rules=_find_dead_rules(active, winners),
        invalid_entries=_find_invalid_entries(rules),
        owner_counts=counts,
    )


def _find_dead_rules(active: list[OwnerRule], winners: dict[str, int]) -> tuple[DeadRule, ...]:
    """Return the ``active`` rules that win no path in ``winners``."""
    winning_lines = set(winners.values())
    dead = []
    for index, rule in enumerate(active):
        if rule.line in winning_lines:
            continue
        overriding = {
            line for path, line in winners.items() if _matches(rule.pattern, path)
        }
        if not overriding:
            # No listed file matches, but a later rule may still always win.
            overriding = {
                later.line
                for later in active[index + 1 :]
                if later.pattern in _MATCH_ALL
                or _compile(later.pattern) == _compile(rule.pattern)
            }
        reason = SHADOWED if overriding else UNMATCHED
        dead.append(DeadRule(rule.line, rule.pattern, reason, tuple(sorted(overriding))))
    return tuple(dead)


def _find_invalid_entries(rules: tuple[OwnerRule, ...]) -> tuple[InvalidEntry, ...]:
    entries = []
    for rule in rules:
        if not _pattern_is_valid(rule.pattern):
            entries.append(InvalidEntry(rule.line, INVALID_PATTERN, rule.pattern))
        entries.extend(
            InvalidEntry(rule.line, INVALID_OWNER, owner) for owner in rule.invalid_owners
        )
    return tuple(entries)


def _winning_rule(active: list[OwnerRule], path: str) -> OwnerRule | None:
    for rule in reversed(active):
        if _matches(rule.pattern, path):
            return rule
    return None


def _file_path(path: str) -> str:
    normalized = repo_path(path)
    if not path.strip() or normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


def _pattern_is_valid(pattern: str) -> bool:
    if pattern.startswith(("!", "\\#")) or not pattern.strip("/"):
        return False
    return not {"[", "]", "\\"}.intersection(_GLOB_TOKEN.findall(pattern))


def _matches(pattern: str, path: str) -> bool:
    return _pattern_is_valid(pattern) and _compile(pattern).fullmatch(path) is not None


@lru_cache(maxsize=1024)
def _compile(pattern: str) -> re.Pattern[str]:
    """Compile a valid ``pattern`` to a regex for full repository file paths."""
    directory_only = pattern.endswith("/")
    body = pattern.removesuffix("/")
    anchored = "/" in body
    *parents, last = body.removeprefix("/").split("/")

    out = [] if anchored else ["(?:.*/)?"]
    for segment in parents:
        out.append("(?:.*/)?" if segment == "**" else _translate(segment) + "/")
    out.append(".+" if last == "**" else _translate(last))
    if directory_only:
        out.append("/.+")
    elif not (anchored and last == "*"):
        out.append("(?:/.+)?")
    return re.compile("".join(out), re.DOTALL)


def _translate(segment: str) -> str:
    out = []
    for token in _GLOB_TOKEN.findall(segment):
        if token.startswith("*"):
            out.append("[^/]*")
        elif token == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(token[-1]))
    return "".join(out)
