"""Audit how completely a GitHub ``CODEOWNERS`` file covers a repository.

Pure standard library, no filesystem or network access.

- :func:`parse_codeowners` turns the text into ordered :class:`OwnerRule` items;
- :func:`pattern_matches` tests one pattern against one repository path;
- :func:`resolve_owners` maps every file to its effective owners, using GitHub's
  *last match wins* precedence;
- :func:`audit_codeowners` reports unowned files, dead rules, invalid owner
  handles, per-owner file counts and the coverage percentage.

Pattern semantics:

- matching is case-sensitive;
- a pattern with a leading or inner ``/`` is anchored at the repository root,
  any other pattern matches at every depth;
- a trailing ``/`` matches directories only, i.e. the files beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) covers direct children only;
- ``*`` and ``?`` never cross ``/``, a ``**`` segment spans any number of
  directories, and ``\\`` escapes the next character (``my\\ file.txt``).

As on GitHub, a line with an invalid owner or unsupported pattern syntax
(``!`` negation, ``[ ]`` ranges, an escaped leading ``#``) is skipped when
resolving, and a valid rule without owners leaves its files unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .codeowners import is_valid_owner
from .models import repo_path

__all__ = [
    "CoverageReport",
    "InvalidOwner",
    "OwnerRule",
    "OwnerStats",
    "ShadowedRule",
    "audit_codeowners",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
]

# A backslash keeps the following character, notably a space, in the token.
_TOKEN_RE = re.compile(r"(?:\\.|\S)+")
_GLOB_RE = re.compile(r"\\.|\*+|.", re.DOTALL)
# Enterprise managed users are named ``@user_shortcode``, up to 39 characters.
_MANAGED_USER_RE = re.compile(r"@(?=.{1,39}$)[A-Za-z0-9](?:-?[A-Za-z0-9])*_[A-Za-z0-9]+")
_ANY_DIRS = "(?:.+/)?"
# Compiled forms of ``*`` and ``**``, which match every file.
_CATCH_ALL = frozenset({f"{_ANY_DIRS}[^/]*", ".+"})


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(
            owner
            for owner in self.owners
            if not is_valid_owner(owner) and not _MANAGED_USER_RE.fullmatch(owner)
        )

    @property
    def is_supported_pattern(self) -> bool:
        """Return ``False`` for gitignore syntax that GitHub does not support."""
        if self.pattern.startswith(("!", "\\#")):
            return False
        return not re.search(r"[\[\]]", re.sub(r"\\.", "", self.pattern))

    @property
    def is_active(self) -> bool:
        """Return ``True`` when the line takes part in owner resolution."""
        return self.is_supported_pattern and not self.invalid_owners


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the rule that contains it."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class ShadowedRule:
    """A dead rule and the line numbers of the later rules overriding it."""

    line: int
    pattern: str
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class OwnerStats:
    """Files effectively owned by ``owner`` and their share of all files."""

    owner: str
    files: int
    percent: float


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`.

    ``effective_owners`` maps each distinct file, sorted by path, to its owners.
    ``owner_stats`` is sorted by owner; a file with several owners counts once
    for each, so the counts may add up to more than ``owned_files``.
    ``unmatched_rules`` are active rules that match no file and are not known to
    be shadowed.  Rule findings are in line order.
    """

    rules: tuple[OwnerRule, ...]
    effective_owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    shadowed_rules: tuple[ShadowedRule, ...]
    unmatched_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    invalid_patterns: tuple[OwnerRule, ...]
    owner_stats: tuple[OwnerStats, ...]

    @property
    def total_files(self) -> int:
        return len(self.effective_owners)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share, 0 to 100; ``100.0`` when there are no files."""
        return _percent(self.owned_files, self.total_files)


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped, and a token starting with ``#`` ends
    the line.  Patterns and owners are kept verbatim so that the audit can
    report the invalid ones.
    """
    rules = []
    text = content.removeprefix("\ufeff").replace("\r\n", "\n")
    for number, raw in enumerate(text.split("\n"), start=1):
        tokens = []
        for token in _TOKEN_RE.findall(raw):
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(OwnerRule(number, tokens[0], tuple(tokens[1:])))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` covers the repository file ``path``."""
    return _compile(pattern).fullmatch(repo_path(path)) is not None


def resolve_owners(rules: Iterable[OwnerRule], files: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each distinct file, sorted by path, to its effective owners.

    The last active matching rule wins; ``()`` means the file is unowned.
    Raises ``ValueError`` for paths that are not inside the repository.
    """
    rules = tuple(rules)
    return {
        path: matches[-1].owners if matches else ()
        for path, matches in _match_files(rules, files).items()
    }


def audit_codeowners(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository's file list.

    An active rule is shadowed when it matches files but later rules win all of
    them, or when it matches none and a later rule has an equivalent or
    catch-all pattern.  Owner handles are counted case-insensitively, as GitHub
    does, under the first spelling in the file.
    """
    rules = parse_codeowners(content)
    active = [rule for rule in rules if rule.is_active]
    matches_by_file = _match_files(rules, files)
    effective = {
        path: matches[-1].owners if matches else () for path, matches in matches_by_file.items()
    }

    # Line numbers of the winning rules over the files each rule matches.
    winners: dict[int, set[int]] = {rule.line: set() for rule in active}
    for matches in matches_by_file.values():
        for rule in matches:
            winners[rule.line].add(matches[-1].line)

    shadowed, unmatched = [], []
    for index, rule in enumerate(active):
        overriding = winners[rule.line]
        if not overriding:
            overriding = _covering_lines(rule, active[index + 1 :])
            if not overriding:
                unmatched.append(rule)
                continue
        if rule.line not in overriding:
            shadowed.append(ShadowedRule(rule.line, rule.pattern, tuple(sorted(overriding))))

    spelling: dict[str, str] = {}
    for rule in active:
        for owner in rule.owners:
            spelling.setdefault(owner.lower(), owner)
    counts = Counter(
        key for owners in effective.values() for key in {owner.lower() for owner in owners}
    )

    return CoverageReport(
        rules=rules,
        effective_owners=effective,
        unowned=tuple(path for path, owners in effective.items() if not owners),
        shadowed_rules=tuple(shadowed),
        unmatched_rules=tuple(unmatched),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        invalid_patterns=tuple(rule for rule in rules if not rule.is_supported_pattern),
        owner_stats=tuple(
            OwnerStats(spelling[key], counts[key], _percent(counts[key], len(effective)))
            for key in sorted(counts)
        ),
    )


def _match_files(
    rules: tuple[OwnerRule, ...], files: Iterable[str]
) -> dict[str, list[OwnerRule]]:
    """Map each distinct file to the active rules matching it, in rule order."""
    paths = sorted({repo_path(path) for path in files})
    if "." in paths:
        raise ValueError("path must name a file, not the repository root")
    compiled = [(rule, _compile(rule.pattern)) for rule in rules if rule.is_active]
    return {path: [rule for rule, regex in compiled if regex.fullmatch(path)] for path in paths}


def _covering_lines(rule: OwnerRule, later: list[OwnerRule]) -> set[int]:
    """Return the last later rule that covers ``rule`` whatever the files are."""
    covering = _CATCH_ALL | {_compile(rule.pattern).pattern}
    lines = [other.line for other in later if _compile(other.pattern).pattern in covering]
    return set(lines[-1:])


def _percent(part: int, total: int) -> float:
    """Return a two-decimal percentage that is 100 only when nothing is missing."""
    if part == total:
        return 100.0
    return min(round(100 * part / total, 2), 99.99)


@lru_cache(maxsize=4096)
def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        return re.compile(r"(?!)")  # A bare "/" matches no file.
    segments = body.split("/")
    if not pattern.startswith("/") and len(segments) == 1:
        segments.insert(0, "**")
    # Adjacent "**" segments are equivalent to one.
    segments = [
        segment
        for index, segment in enumerate(segments)
        if segment != "**" or segments[index + 1 : index + 2] != ["**"]
    ]

    *parents, last = segments
    out = [_ANY_DIRS if parent == "**" else _segment_regex(parent) + "/" for parent in parents]
    out.append(".+" if last == "**" else _segment_regex(last))
    if dir_only:
        out.append("/.+")
    elif last not in ("*", "**"):
        out.append("(?:/.+)?")
    return re.compile("".join(out), re.DOTALL)


def _segment_regex(segment: str) -> str:
    out = []
    for token in _GLOB_RE.findall(segment):
        if token.startswith("*"):
            out.append("[^/]*")
        elif token == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(token[-1]))
    return "".join(out)
