"""Audit a GitHub ``CODEOWNERS`` file against a repository file list.

:func:`parse_codeowners` turns the text into ordered :class:`OwnerRule`
records, :func:`resolve_owners` applies GitHub's *last match wins* precedence
to any list of repository paths, and :func:`audit_codeowners` reports unowned
files, dead rules, invalid lines, per-owner file counts and coverage.

This complements :mod:`repo_ready.codeowners` with per-owner statistics,
unmatched-rule detection, pattern validation and escaped spaces.

Patterns use the gitignore-style subset documented by GitHub:

- a pattern whose only ``/`` is a trailing one matches at any depth; any other
  ``/`` anchors it at the repository root;
- a trailing ``/`` matches only the files beneath a directory, and a pattern
  naming a directory also matches everything beneath it, except that a final
  ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``, while a ``**`` segment spans directories;
- a backslash makes the next character literal, so ``my\\ file`` has a space.

``!`` negation, ``[ ]`` ranges and ``\\#`` do not work in CODEOWNERS files. As on
GitHub, a line with an invalid pattern or owner is skipped as a whole, and a
valid pattern without owners makes the files it wins unowned.

Only the text passed in is inspected and every result is sorted, so output is
deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache

from .models import repo_path

__all__ = [
    "CodeownersAudit",
    "DeadRule",
    "FileOwnership",
    "InvalidLine",
    "OwnerCount",
    "OwnerRule",
    "audit_codeowners",
    "is_valid_owner",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
]

_MAX_LOGIN_LENGTH = 39

# A login is alphanumeric with single inner hyphens; enterprise-managed users
# additionally end in ``_shortcode``.
_LOGIN = r"[A-Za-z0-9](?:-?[A-Za-z0-9])*(?:_[A-Za-z0-9]+)?"
_HANDLE = re.compile(rf"@(?P<login>{_LOGIN})(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)?")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")

# Whitespace separates tokens unless it is escaped with a backslash.
_TOKEN = re.compile(r"(?:\\.|[^ \t])+")
_GLOB_PART = re.compile(r"\\(?P<escaped>.)|(?P<stars>\*+)|(?P<any>\?)|(?P<literal>.)", re.DOTALL)

# Normalized patterns that match every file in the repository.
_CATCH_ALL = frozenset({"*", "**", "/**", "**/*", "/**/*"})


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
    def pattern_error(self) -> str | None:
        """Return why GitHub rejects the pattern, or ``None`` when it is valid."""
        return _pattern_error(self.pattern)

    @property
    def is_valid(self) -> bool:
        """Return ``True`` when the line takes part in owner resolution."""
        return self.pattern_error is None and not self.invalid_owners


@dataclass(frozen=True)
class FileOwnership:
    """The effective owners of ``path``.

    ``rule_line`` is the line of the winning rule, or ``None`` when no valid
    rule matches. ``owners`` is empty for unowned files, including those won by
    a rule without owners.
    """

    path: str
    owners: tuple[str, ...]
    rule_line: int | None


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never decides ownership because later rules win.

    ``shadowed_by`` holds the sorted line numbers of the overriding rules.
    """

    line: int
    pattern: str
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidLine:
    """A skipped line: ``value`` is the offending owner token or pattern."""

    line: int
    value: str
    reason: str


@dataclass(frozen=True)
class OwnerCount:
    """The number of files owned by ``owner`` and their share of all files."""

    owner: str
    files: int
    percent: float


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``files`` and ``unowned`` are sorted by path, ``owner_counts`` by owner
    ignoring case, and everything else by line. ``unmatched_rules`` are valid
    rules that match no listed file and are not provably shadowed.
    """

    files: tuple[FileOwnership, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[OwnerCount, ...]
    dead_rules: tuple[DeadRule, ...]
    unmatched_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[InvalidLine, ...]
    invalid_patterns: tuple[InvalidLine, ...]

    @property
    def total_files(self) -> int:
        """Return the number of distinct audited files."""
        return len(self.files)

    @property
    def owned_files(self) -> int:
        """Return the number of files with at least one owner."""
        return len(self.files) - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files, ``100.0`` when there are none."""
        return _percent(self.owned_files, self.total_files) if self.files else 100.0

    @property
    def ok(self) -> bool:
        """Return ``True`` when nothing is unowned, dead or invalid."""
        return not (self.unowned or self.dead_rules or self.invalid_owners or self.invalid_patterns)

    def to_dict(self) -> dict[str, object]:
        """Return the audit, including its totals, as plain data."""
        return {
            **asdict(self),
            "total_files": self.total_files,
            "owned_files": self.owned_files,
            "coverage_percent": self.coverage_percent,
            "ok": self.ok,
        }


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for a well-formed ``@user``, ``@org/team`` or email.

    Only the syntax is checked; whether the account exists is not.
    """
    handle = _HANDLE.fullmatch(owner)
    if handle:
        return len(handle["login"]) <= _MAX_LOGIN_LENGTH
    return _EMAIL.fullmatch(owner) is not None


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines are skipped and a token starting with ``#`` comments out the
    rest of its line. Invalid patterns and owners are kept so that they can be
    reported; repeated owners on a line are collapsed.

    Raises:
        TypeError: When ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    rules = []
    for number, raw in enumerate(text.removeprefix("\ufeff").split("\n"), start=1):
        tokens = []
        for token in _TOKEN.findall(raw.removesuffix("\r")):
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(OwnerRule(number, tokens[0], tuple(dict.fromkeys(tokens[1:]))))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` matches the repository file ``path``.

    Raises:
        TypeError: When ``path`` is not a string.
        ValueError: When ``pattern`` is invalid or ``path`` is empty, absolute
            or outside the repository.
    """
    error = _pattern_error(pattern)
    if error:
        raise ValueError(f"invalid pattern {pattern!r}: {error}")
    return _compile(pattern).fullmatch(_file_path(path)) is not None


def resolve_owners(rules: Iterable[OwnerRule], paths: Iterable[str]) -> tuple[FileOwnership, ...]:
    """Resolve the effective owners of ``paths``; the last matching rule wins.

    Paths are normalized to repository-relative POSIX form, de-duplicated and
    sorted. Invalid rules are ignored.

    Raises:
        TypeError: When ``paths`` is a single string or holds a non-string.
        ValueError: When a path is empty, absolute or outside the repository.
    """
    valid = [rule for rule in rules if rule.is_valid]
    return tuple(_ownership(path, _matching(valid, path)) for path in _file_paths(paths))


def audit_codeowners(text: str, paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository files ``paths``.

    A rule is dead when it matches listed files but later rules win all of
    them. A rule matching no listed file is dead when a later rule has the same
    pattern or matches everything, and is reported as unmatched otherwise.

    Owners are counted ignoring case, as GitHub does, under their first
    spelling in the file. Every owner on a valid line is listed, even with zero
    files; a file with several owners counts once for each.

    Raises:
        TypeError: When ``text`` is not a string, or ``paths`` is a single
            string or holds a non-string.
        ValueError: When a path is empty, absolute or outside the repository.
    """
    rules = parse_codeowners(text)
    valid = [rule for rule in rules if rule.is_valid]

    files = []
    winning_lines: set[int] = set()
    overridden_by: dict[int, set[int]] = {}
    for path in _file_paths(paths):
        matching = _matching(valid, path)
        files.append(_ownership(path, matching))
        if matching:
            winner = matching[-1].line
            winning_lines.add(winner)
            for rule in matching[:-1]:
                overridden_by.setdefault(rule.line, set()).add(winner)

    dead, unmatched = [], []
    for index, rule in enumerate(valid):
        if rule.line in winning_lines:
            continue
        shadowed_by = overridden_by.get(rule.line) or _covering_lines(rule, valid[index + 1 :])
        if shadowed_by:
            dead.append(DeadRule(rule.line, rule.pattern, tuple(sorted(shadowed_by))))
        else:
            unmatched.append(rule)

    return CodeownersAudit(
        files=tuple(files),
        unowned=tuple(file.path for file in files if not file.owners),
        owner_counts=_count_owners(valid, files),
        dead_rules=tuple(dead),
        unmatched_rules=tuple(unmatched),
        invalid_owners=tuple(
            InvalidLine(rule.line, owner, "expected @user, @org/team or an email address")
            for rule in rules
            for owner in rule.invalid_owners
        ),
        invalid_patterns=tuple(
            InvalidLine(rule.line, rule.pattern, rule.pattern_error)
            for rule in rules
            if rule.pattern_error
        ),
    )


def _percent(part: int, whole: int) -> float:
    return round(100 * part / whole, 2)


def _file_path(path: str) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be a string: {path!r}")
    normalized = repo_path(path)
    if normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


def _file_paths(paths: Iterable[str]) -> list[str]:
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of strings, not a single string")
    return sorted({_file_path(path) for path in paths})


def _matching(rules: Sequence[OwnerRule], path: str) -> list[OwnerRule]:
    return [rule for rule in rules if _compile(rule.pattern).fullmatch(path)]


def _ownership(path: str, matching: Sequence[OwnerRule]) -> FileOwnership:
    if not matching:
        return FileOwnership(path, (), None)
    return FileOwnership(path, matching[-1].owners, matching[-1].line)


def _covering_lines(rule: OwnerRule, later: Sequence[OwnerRule]) -> set[int]:
    """Return the later lines that override ``rule`` whatever the file list."""
    return {
        other.line for other in later if other.pattern == rule.pattern or other.pattern in _CATCH_ALL
    }


def _count_owners(rules: Sequence[OwnerRule], files: Sequence[FileOwnership]) -> tuple[OwnerCount, ...]:
    spelling: dict[str, str] = {}
    for rule in rules:
        for owner in rule.owners:
            spelling.setdefault(owner.lower(), owner)
    counts = dict.fromkeys(spelling, 0)
    for file in files:
        for key in {owner.lower() for owner in file.owners}:
            counts[key] += 1
    return tuple(
        OwnerCount(spelling[key], counts[key], _percent(counts[key], len(files)) if files else 0.0)
        for key in sorted(counts)
    )


def _pattern_error(pattern: str) -> str | None:
    if pattern.startswith("!"):
        return "negation with ! is not supported"
    if pattern.startswith("\\#"):
        return "escaping a leading # is not supported"
    unescaped = re.sub(r"\\[^/]", "_", pattern)
    if "\\" in unescaped:
        return "a backslash must escape a character other than /"
    if "[" in unescaped or "]" in unescaped:
        return "[ ] character ranges are not supported"
    if "***" in unescaped:
        return "more than two consecutive * are not supported"
    segments = unescaped.removeprefix("/").removesuffix("/").split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        return "empty, . and .. path segments never match a file"
    return None


@lru_cache(maxsize=4096)
def _compile(pattern: str) -> re.Pattern[str]:
    """Translate a valid ``pattern`` into a regex for complete file paths."""
    directory_only = pattern.endswith("/")
    body = pattern.removesuffix("/")
    anchored = "/" in body
    *parents, last = body.removeprefix("/").split("/")

    regex = "" if anchored else "(?:.*/)?"
    previous = ""
    for segment in parents:
        if segment != "**":
            regex += _segment_regex(segment) + "/"
        elif previous != "**":
            regex += "(?:.*/)?"
        previous = segment
    regex += ".+" if last == "**" else _segment_regex(last)

    if directory_only:
        regex += "/.+"
    elif last not in ("*", "**"):
        regex += "(?:/.+)?"
    return re.compile(regex, re.DOTALL)


def _segment_regex(segment: str) -> str:
    out = []
    for part in _GLOB_PART.finditer(segment):
        if part["stars"]:
            out.append("[^/]*")
        elif part["any"]:
            out.append("[^/]")
        else:
            out.append(re.escape(part["escaped"] or part["literal"]))
    return "".join(out)
