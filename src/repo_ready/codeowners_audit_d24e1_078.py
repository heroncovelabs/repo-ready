"""Audit how completely a GitHub ``CODEOWNERS`` file covers a repository.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` maps each repository path to its effective owners, and
``audit_coverage`` reports unowned paths, dead rules, invalid rules, per-owner
file counts and the coverage percentage.  Everything is pure and offline: the
caller supplies the file text and the path list.

Pattern rules (matching is case-sensitive):

- a leading ``/``, or a ``/`` anywhere but the end, anchors the pattern at the
  repository root; any other pattern matches at every depth;
- a trailing ``/`` matches only directories, i.e. the files beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``, ``/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; a ``**`` segment spans any number of
  directories;
- a backslash makes the next character literal, so ``\\ `` is a space.

The last matching rule wins, and a winning rule without owners leaves the path
unowned.  As on GitHub, a line with an invalid owner is skipped entirely, as is
one using the unsupported ``!`` negation or a leading ``\\#`` escape.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .models import repo_path

__all__ = [
    "REASON_SHADOWED",
    "REASON_UNMATCHED",
    "CoverageAudit",
    "DeadRule",
    "InvalidOwner",
    "OwnerRule",
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
]

REASON_SHADOWED = "shadowed"
REASON_UNMATCHED = "unmatched"

_MAX_LOGIN_LENGTH = 39
_LOGIN = r"[A-Za-z0-9](?:[-_]?[A-Za-z0-9])*"
_HANDLE_RE = re.compile(rf"@({_LOGIN})(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)?")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_PATTERN_TOKEN_RE = re.compile(r"(?:\\.|\S)+")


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
    def has_valid_pattern(self) -> bool:
        """Return ``False`` for syntax that GitHub does not support."""
        return not self.pattern.startswith(("!", "\\#"))

    @property
    def is_valid(self) -> bool:
        """Return ``True`` when the rule takes part in owner resolution."""
        return self.has_valid_pattern and not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches ``path``."""
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the rule line it appears on."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that decides the owners of no audited path.

    ``reason`` is ``"shadowed"`` when the rule matches paths but later rules
    override every one of them (``overridden_by`` lists their line numbers),
    or ``"unmatched"`` when it matches no path at all.
    """

    rule: OwnerRule
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageAudit:
    """Result of :func:`audit_coverage`.

    ``effective_owners`` holds ``(path, owners)`` for every distinct path,
    sorted by path.  ``owner_counts`` holds ``(owner, files)`` for every owner
    named by a valid rule, including those with no files, sorted by owner
    ignoring case.  ``dead_rules``, ``invalid_owners`` and ``invalid_patterns``
    are in file order.
    """

    rules: tuple[OwnerRule, ...]
    effective_owners: tuple[tuple[str, tuple[str, ...]], ...]
    owner_counts: tuple[tuple[str, int], ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    invalid_patterns: tuple[OwnerRule, ...]

    @property
    def unowned(self) -> tuple[str, ...]:
        """Return the sorted paths that have no effective owner."""
        return tuple(path for path, owners in self.effective_owners if not owners)

    @property
    def total_files(self) -> int:
        return len(self.effective_owners)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files as a percentage to two decimals.

        An empty file list is ``100.0``; otherwise ``100.0`` is only reported
        when every file is owned, never as a result of rounding.
        """
        total, owned = self.total_files, self.owned_files
        if owned == total:
            return 100.0
        return min(round(100 * owned / total, 2), 99.99)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_files": self.total_files,
            "owned_files": self.owned_files,
            "coverage_percent": self.coverage_percent,
            "owner_counts": dict(self.owner_counts),
            "effective_owners": {
                path: list(owners) for path, owners in self.effective_owners
            },
            "unowned": list(self.unowned),
            "dead_rules": [
                {
                    "line": dead.rule.line,
                    "pattern": dead.rule.pattern,
                    "reason": dead.reason,
                    "overridden_by": list(dead.overridden_by),
                }
                for dead in self.dead_rules
            ],
            "invalid_owners": [
                {"line": item.line, "pattern": item.pattern, "owner": item.owner}
                for item in self.invalid_owners
            ],
            "invalid_patterns": [
                {"line": rule.line, "pattern": rule.pattern}
                for rule in self.invalid_patterns
            ],
        }


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    handle = _HANDLE_RE.fullmatch(token)
    if handle:
        return len(handle.group(1)) <= _MAX_LOGIN_LENGTH
    return _EMAIL_RE.fullmatch(token) is not None


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped, and an owner token starting with
    ``#`` begins a trailing comment.  Invalid rules are kept so that they can
    be reported.
    """
    rules: list[OwnerRule] = []
    for number, raw in enumerate(content.removeprefix("\ufeff").splitlines(), start=1):
        text = raw.lstrip()
        if not text or text.startswith("#"):
            continue
        token = _PATTERN_TOKEN_RE.match(text)
        assert token is not None  # text starts with a non-space character
        owners: list[str] = []
        for owner in text[token.end() :].split():
            if owner.startswith("#"):
                break
            owners.append(owner)
        rules.append(OwnerRule(number, token.group(), tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` matches the repository file ``path``.

    Raises ``ValueError`` when ``path`` is blank or outside the repository.
    """
    return _pattern_regex(pattern).fullmatch(_file_path(path)) is not None


def resolve_owners(
    rules: Iterable[OwnerRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each distinct path, in sorted order, to its effective owners.

    A path maps to ``()`` when no valid rule matches it or when the winning
    rule has no owners.

    Raises:
        TypeError: ``paths`` is a bare string.
        ValueError: a path is blank or outside the repository.
    """
    ordered = tuple(rules)
    resolved: dict[str, tuple[str, ...]] = {}
    for path in _file_paths(paths):
        matching = _matching_rules(ordered, path)
        resolved[path] = matching[-1].owners if matching else ()
    return resolved


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageAudit:
    """Audit ``CODEOWNERS`` text against the repository's file ``paths``.

    Handles are case-insensitive, so spellings of one owner that differ only
    in case share a count, reported under the first spelling in the file.  A
    file with several owners counts once for each of them.

    Raises:
        TypeError: ``paths`` is a bare string.
        ValueError: a path is blank or outside the repository.
    """
    rules = parse_codeowners(content)
    valid = tuple(rule for rule in rules if rule.is_valid)

    names: dict[str, str] = {}
    for rule in valid:
        for owner in rule.owners:
            names.setdefault(owner.lower(), owner)
    counts = dict.fromkeys(names, 0)

    effective: list[tuple[str, tuple[str, ...]]] = []
    winning_lines: set[int] = set()
    overriding: dict[int, set[int]] = {}
    for path in _file_paths(paths):
        matching = _matching_rules(valid, path)
        if not matching:
            effective.append((path, ()))
            continue
        *overridden, winner = matching
        effective.append((path, winner.owners))
        winning_lines.add(winner.line)
        for rule in overridden:
            overriding.setdefault(rule.line, set()).add(winner.line)
        for key in {owner.lower() for owner in winner.owners}:
            counts[key] += 1

    dead: list[DeadRule] = []
    for rule in valid:
        if rule.line in winning_lines:
            continue
        lines = tuple(sorted(overriding.get(rule.line, ())))
        reason = REASON_SHADOWED if lines else REASON_UNMATCHED
        dead.append(DeadRule(rule, reason, lines))

    return CoverageAudit(
        rules=rules,
        effective_owners=tuple(effective),
        owner_counts=tuple((names[key], counts[key]) for key in sorted(counts)),
        dead_rules=tuple(dead),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        invalid_patterns=tuple(rule for rule in rules if not rule.has_valid_pattern),
    )


def _matching_rules(rules: tuple[OwnerRule, ...], path: str) -> list[OwnerRule]:
    return [rule for rule in rules if rule.is_valid and rule.matches(path)]


def _file_paths(paths: Iterable[str]) -> list[str]:
    if isinstance(paths, (str, bytes)):
        raise TypeError("paths must be an iterable of strings, not a bare string")
    return sorted({_file_path(path) for path in paths})


def _file_path(path: str) -> str:
    normalized = repo_path(path)
    if not path.strip() or normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


@lru_cache(maxsize=1024)
def _pattern_regex(pattern: str) -> re.Pattern[str]:
    directory_only = pattern.endswith("/")
    body = pattern.removeprefix("/").removesuffix("/")
    if not body:
        return re.compile(r"(?!)")
    segments = body.split("/")
    anchored = pattern.startswith("/") or len(segments) > 1

    out = [] if anchored else ["(?:.*/)?"]
    *parents, last = segments
    previous = ""
    for segment in parents:
        if segment != "**":
            out.append(_segment_regex(segment) + "/")
        elif previous != "**":
            out.append("(?:.*/)?")
        previous = segment
    out.append(".+" if last == "**" else _segment_regex(last))

    if directory_only:
        out.append("/.+")
    elif last not in ("*", "**"):
        out.append("(?:/.+)?")
    return re.compile("".join(out), re.DOTALL)


def _segment_regex(segment: str) -> str:
    out: list[str] = []
    for token in re.findall(r"\\.|\*+|.", segment, re.DOTALL):
        if token.startswith("*"):
            out.append("[^/]*")
        elif token == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(token[-1]))
    return "".join(out)
