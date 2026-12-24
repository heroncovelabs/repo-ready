"""Audit ``CODEOWNERS`` coverage: effective owners, dead rules and unowned files.

:func:`parse_codeowners` turns the file into ordered :class:`OwnerRule`
entries, :func:`pattern_matches` applies one pattern to one path,
:func:`resolve_owners` maps a list of files to their effective owners, and
:func:`audit_codeowners` combines them into a :class:`CoverageReport` with
per-owner file counts and a coverage percentage.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern without a ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches only what is beneath a directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``, while a ``**`` segment spans any number
  of directories;
- a backslash escapes the next character, so ``my\\ docs/`` contains a space.

The last matching rule wins, and a winning rule without owners leaves the file
unowned. As on GitHub, a line with an invalid owner or with unsupported pattern
syntax (``!`` negation, ``[ ]`` ranges, a leading ``\\#``) is skipped when
resolving. Matching is case-sensitive.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .codeowners import is_valid_owner
from .models import repo_path

__all__ = [
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "OwnerRule",
    "audit_codeowners",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
]

_PATTERN_TOKEN = re.compile(r"(?:\\.|\S)+")
_UNSUPPORTED = re.compile(r"!|\\#|(?:\\.|[^\\\[])*\[")
_GLOB_TOKEN = re.compile(r"\\(?P<escaped>.)|(?P<star>\*+)|(?P<any>\?)|(?P<literal>.)", re.DOTALL)

# Enterprise managed users have an ``_shortcode`` suffix; usernames have at most 39 characters.
_MANAGED_USER = re.compile(r"@(?=.{1,39}$)[A-Za-z0-9](?:-?[A-Za-z0-9])*_[A-Za-z0-9]+")

# Patterns that match every file, so any earlier rule is dead.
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
        return tuple(
            owner
            for owner in self.owners
            if not is_valid_owner(owner) and not _MANAGED_USER.fullmatch(owner)
        )

    @property
    def supported(self) -> bool:
        """Return ``True`` when GitHub supports the syntax of the pattern."""
        return not _UNSUPPORTED.match(self.pattern)

    @property
    def effective(self) -> bool:
        """Return ``True`` when the line is valid and takes part in resolution."""
        return self.supported and not self.invalid_owners


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner handle and the rule line it appears on."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that can never win; ``shadowed_by`` lists the overriding lines."""

    line: int
    pattern: str
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`.

    ``owners_by_file`` pairs each distinct file with its effective owners and
    ``owner_counts`` pairs each owner with the number of files it owns; both
    are sorted by name. A file with several owners counts once for each.
    ``unmatched_rules`` are effective rules that match none of the files and
    ``unsupported_rules`` are lines GitHub ignores because of their pattern.
    """

    rules: tuple[OwnerRule, ...]
    owners_by_file: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    dead_rules: tuple[DeadRule, ...]
    unmatched_rules: tuple[OwnerRule, ...]
    unsupported_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]

    @property
    def total(self) -> int:
        return len(self.owners_by_file)

    @property
    def owned(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files, from 0 to 100 with two decimals.

        It is 100 when there are no files, and never rounds up to 100 while a
        file is unowned.
        """
        if not self.unowned:
            return 100.0
        return min(round(100 * self.owned / self.total, 2), 99.99)


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped, and a token starting with ``#`` ends
    the line. Repeated owners on one line are kept once; invalid ones are kept
    verbatim so that the audit can report them.
    """
    rules = []
    for number, raw in enumerate(content.removeprefix("\ufeff").splitlines(), start=1):
        text = raw.lstrip()
        match = _PATTERN_TOKEN.match(text)
        if not match or text.startswith("#"):
            continue
        owners: dict[str, None] = {}
        for token in text[match.end() :].split():
            if token.startswith("#"):
                break
            owners[token] = None
        rules.append(OwnerRule(number, match.group(), tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` matches the repository file ``path``.

    A pattern with syntax GitHub does not support matches nothing.

    Raises:
        ValueError: When ``path`` is absolute or escapes the repository.
    """
    path = repo_path(path)
    return not _UNSUPPORTED.match(pattern) and _compile(pattern).fullmatch(path) is not None


def resolve_owners(
    rules: Iterable[OwnerRule], files: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each distinct file, in sorted order, to its effective owners.

    Unowned files map to ``()``.

    Raises:
        ValueError: When a file is absolute or escapes the repository.
    """
    ordered = tuple(rules)
    resolved = {}
    for path in sorted(set(map(repo_path, files))):
        matching = _matching_rules(ordered, path)
        resolved[path] = matching[-1].owners if matching else ()
    return resolved


def audit_codeowners(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``.

    A rule is dead when it matches files but later rules override it for all
    of them, or when a later rule repeats its pattern or matches everything.

    Raises:
        ValueError: When a file is absolute or escapes the repository.
    """
    rules = parse_codeowners(content)
    owners_by_file = resolve_owners(rules, files)

    # For each rule line, the lines that win the files the rule matches.
    winners: dict[int, set[int]] = {rule.line: set() for rule in rules}
    for path in owners_by_file:
        matching = _matching_rules(rules, path)
        for rule in matching:
            winners[rule.line].add(matching[-1].line)

    effective = [rule for rule in rules if rule.effective]
    dead = []
    for index, rule in enumerate(effective):
        overriding = winners[rule.line] or _covering_lines(rule, effective[index + 1 :])
        if overriding and rule.line not in overriding:
            dead.append(DeadRule(rule.line, rule.pattern, tuple(sorted(overriding))))

    counts = Counter(owner for owners in owners_by_file.values() for owner in owners)
    return CoverageReport(
        rules=rules,
        owners_by_file=tuple(owners_by_file.items()),
        unowned=tuple(path for path, owners in owners_by_file.items() if not owners),
        owner_counts=tuple(sorted(counts.items())),
        dead_rules=tuple(dead),
        unmatched_rules=tuple(rule for rule in effective if not winners[rule.line]),
        unsupported_rules=tuple(rule for rule in rules if not rule.supported),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
    )


def _matching_rules(rules: Sequence[OwnerRule], path: str) -> list[OwnerRule]:
    return [rule for rule in rules if rule.effective and _compile(rule.pattern).fullmatch(path)]


def _covering_lines(rule: OwnerRule, later: Sequence[OwnerRule]) -> set[int]:
    """Return the later lines that override ``rule`` whatever the files are."""
    regex = _compile(rule.pattern).pattern
    return {
        other.line
        for other in later
        if other.pattern in _CATCH_ALL or _compile(other.pattern).pattern == regex
    }


@lru_cache(maxsize=4096)
def _compile(pattern: str) -> re.Pattern[str]:
    """Translate a ``CODEOWNERS`` pattern into a regex for whole file paths."""
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        return re.compile(r"(?!)")
    segments: list[str] = []
    for segment in body.split("/"):
        if segment != "**" or segments[-1:] != ["**"]:
            segments.append(segment)
    anchored = pattern.startswith("/") or "/" in body

    out = [] if anchored else ["(?:.*/)?"]
    for segment in segments[:-1]:
        out.append("(?:[^/]+/)*" if segment == "**" else _translate(segment) + "/")
    last = segments[-1]
    out.append(".+" if last == "**" else _translate(last))
    if dir_only:
        out.append("/.+")
    elif last not in ("*", "**"):
        out.append("(?:/.+)?")
    return re.compile("".join(out), re.DOTALL)


def _translate(segment: str) -> str:
    """Translate one path segment, whose wildcards never cross ``/``."""
    if segment == "*":
        return "[^/]+"
    out = []
    for token in _GLOB_TOKEN.finditer(segment):
        if token["star"]:
            out.append("[^/]*")
        elif token["any"]:
            out.append("[^/]")
        else:
            out.append(re.escape(token["escaped"] or token["literal"]))
    return "".join(out)
