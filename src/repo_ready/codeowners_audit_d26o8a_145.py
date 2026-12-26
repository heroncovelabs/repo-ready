"""Audit how well a GitHub ``CODEOWNERS`` file covers a repository's files.

:func:`parse_rules` reads the file, :func:`resolve_owners` finds the effective
owners of one path, and :func:`audit_coverage` checks a whole file list for
unowned paths, dead rules, invalid patterns and invalid owner handles.

Patterns follow the gitignore-style subset GitHub documents:

- a leading or inner ``/`` anchors a pattern at the repository root, otherwise
  it matches at any depth;
- a pattern naming a directory owns everything beneath it, a trailing ``/``
  restricts it to directories, and a final ``/*`` to direct children;
- ``*`` and ``?`` never cross ``/``, while a ``**`` segment spans any number of
  directories; a backslash escapes the next character, such as a space;
- ``!`` negation, ``[ ]`` ranges and ``\\#`` are not supported by GitHub.

The last matching rule wins, and a winning rule without owners leaves the path
unowned. As on GitHub, a line with an invalid pattern or owner is skipped.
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
    "CoverageAudit",
    "DeadRule",
    "InvalidOwner",
    "OwnerRule",
    "audit_coverage",
    "matches",
    "parse_rules",
    "resolve_owners",
]

# A pattern token runs to the first whitespace that is not backslash-escaped.
_PATTERN_TOKEN = re.compile(r"(?:\\.|\S)+")
_UNSUPPORTED = re.compile(r"!|\\#|(?:\\.|[^\\\[])*\[")
_GLOB_TOKEN = re.compile(r"\\.|\*+|.", re.DOTALL)
# Enterprise managed users are named ``handle_shortcode``, up to 39 characters.
_MANAGED_USER = re.compile(r"(?=.{2,40}\Z)@[A-Za-z0-9](?:-?[A-Za-z0-9])*_[A-Za-z0-9]+")
_CATCH_ALL =frozenset({"*", "**", "/**"})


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
            if not (is_valid_owner(owner) or _MANAGED_USER.fullmatch(owner))
        )

    @property
    def has_valid_pattern(self) -> bool:
        """Return ``False`` when the pattern uses syntax GitHub rejects."""
        return not _UNSUPPORTED.match(self.pattern)

    @property
    def is_effective(self) -> bool:
        """Return ``True`` when GitHub would apply the line at all."""
        return self.has_valid_pattern and not self.invalid_owners


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the line it appears on."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that can never win because the ``shadowed_by`` lines override it."""

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageAudit:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every distinct path to its effective owners, in path order.
    ``owner_file_counts`` is ordered by owner; a file with several owners counts
    once for each of them. All other fields are in path or line order.
    """

    rules: tuple[OwnerRule, ...]
    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    invalid_patterns: tuple[OwnerRule, ...]
    owner_file_counts: dict[str, int]

    @property
    def total_files(self) -> int:
        return len(self.owners)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files as a percentage with two decimals.

        An empty file list is fully covered; otherwise ``100.0`` is only
        reported when no file is unowned, never as a result of rounding.
        """
        if not self.unowned:
            return 100.0
        return min(round(100 * self.owned_files / self.total_files, 2), 99.99)

    @property
    def ok(self) -> bool:
        """Return ``True`` when every file is owned and no rule has a problem."""
        return not (
            self.unowned or self.dead_rules or self.invalid_owners or self.invalid_patterns
        )


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines, comment lines and trailing ``# comments`` are ignored. Invalid
    lines are kept so that they can be reported by the audit.
    """
    rules = []
    for number, raw in enumerate(content.removeprefix("\ufeff").split("\n"), start=1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        # Match on the unstripped end so an escaped trailing space survives.
        token = _PATTERN_TOKEN.match(raw.lstrip().rstrip("\r"))
        assert token is not None  # text is non-blank
        owners: list[str] = []
        for owner in token.string[token.end() :].split():
            if owner.startswith("#"):
                break
            owners.append(owner)
        rules.append(OwnerRule(number, token.group(), tuple(owners)))
    return tuple(rules)


def matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` covers the repository file ``path``."""
    return _compile(pattern).fullmatch(repo_path(path)) is not None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching effective rule.

    Returns ``()`` when nothing matches or the winning rule has no owners.
    """
    for rule in reversed(rules):
        if rule.is_effective and matches(rule.pattern, path):
            return rule.owners
    return ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageAudit:
    """Audit ``CODEOWNERS`` text against a list of repository files.

    Duplicate paths are counted once. A rule is dead when it matches files but
    later rules override it for all of them, or when a later rule repeats its
    pattern or matches everything. Rules that merely match no files are not
    dead. Raises ``ValueError`` for paths outside the repository.
    """
    rules = parse_rules(content)
    effective = [rule for rule in rules if rule.is_effective]
    owners: dict[str, tuple[str, ...]] = {}
    # For each rule line, the lines of the rules that win for its files.
    winning_lines: dict[int, set[int]] = {rule.line: set() for rule in effective}
    for path in sorted({repo_path(file) for file in files}):
        matched = [rule for rule in effective if matches(rule.pattern, path)]
        owners[path] = matched[-1].owners if matched else ()
        for rule in matched:
            winning_lines[rule.line].add(matched[-1].line)

    return CoverageAudit(
        rules=rules,
        owners=owners,
        unowned=tuple(path for path, names in owners.items() if not names),
        dead_rules=_dead_rules(effective, winning_lines),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        invalid_patterns=tuple(rule for rule in rules if not rule.has_valid_pattern),
        owner_file_counts=dict(
            sorted(Counter(name for names in owners.values() for name in set(names)).items())
        ),
    )


def _dead_rules(
    effective: Sequence[OwnerRule], winning_lines: dict[int, set[int]]
) -> tuple[DeadRule, ...]:
    dead = []
    for index, rule in enumerate(effective):
        shadowed_by = winning_lines[rule.line]
        if not shadowed_by:
            # No file shows who wins, so look for a later rule that always does.
            covering = [
                later.line
                for later in effective[index + 1 :]
                if later.pattern == rule.pattern or later.pattern in _CATCH_ALL
            ]
            shadowed_by = set(covering[-1:])
        if shadowed_by and rule.line not in shadowed_by:
            dead.append(DeadRule(rule, tuple(sorted(shadowed_by))))
    return tuple(dead)


@lru_cache(maxsize=4096)
def _compile(pattern: str) -> re.Pattern[str]:
    """Translate a pattern into a regex that must match a whole file path."""
    dir_only = pattern.endswith("/")
    body = pattern.removeprefix("/").removesuffix("/")
    if not body:
        return re.compile(r"(?!)")
    segments = body.split("/")
    anchored = pattern.startswith("/") or len(segments) > 1

    out = "" if anchored else "(?:.*/)?"
    *parents, last = segments
    previous = ""
    for segment in parents:
        if segment != "**":
            out += _segment_regex(segment) + "/"
        elif previous != "**":
            out += "(?:.*/)?"
        previous = segment
    out += ".*" if last == "**" else _segment_regex(last)
    if dir_only:
        out += "/.+"
    elif last not in ("*", "**"):
        out += "(?:/.+)?"
    return re.compile(out, re.DOTALL)


def _segment_regex(segment: str) -> str:
    out = []
    for token in _GLOB_TOKEN.findall(segment):
        if token.startswith("*"):
            out.append("[^/]*")
        elif token == "?":
            out.append("[^/]")
        elif len(token) == 2:
            out.append(re.escape(token[1]))
        else:
            out.append(re.escape(token))
    return "".join(out)
