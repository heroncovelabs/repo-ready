"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``effective_rule`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_codeowners`` resolves a whole file list into a
:class:`CoverageReport` of unowned paths, dead rules, invalid owner handles,
per-owner file counts, and a coverage percentage.

Pattern semantics (the gitignore-style subset GitHub supports):

- a pattern containing ``/`` anywhere but at its end is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also covers everything beneath it, except
  that a final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; a ``**`` segment spans any number of
  directories.

Invalid owner handles are reported and ignored when resolving owners, so a
rule whose owners are all invalid (or which lists none) leaves its matching
paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_INLINE_COMMENT_RE = re.compile(r"\s+#.*$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email handle."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def _translate_segment(segment: str) -> str:
    out = []
    for char in segment:
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(char))
    return "".join(out)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex over repository paths."""
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    segments = body.split("/")

    regex = "^" if anchored else "^(?:.*/)?"
    for index, segment in enumerate(segments):
        is_last = index == len(segments) - 1
        if segment == "**":
            regex += ".*" if is_last else "(?:.*/)?"
        else:
            regex += _translate_segment(segment) + ("" if is_last else "/")

    direct_children_only = len(segments) > 1 and segments[-1] == "*"
    if dir_only:
        regex += "/.*"
    elif not direct_children_only:
        regex += "(?:/.*)?"
    return re.compile(regex + "$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return bool(self._regex.match(path))


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``shadowed_by`` lists the line numbers of later rules that override every
    file the rule matches; it is empty when the rule matches no file at all.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`; all sequences are sorted."""

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse CODEOWNERS ``text`` into rules, skipping blanks and comments.

    A leading ``\\#`` escapes a pattern that starts with ``#``.
    """
    rules = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = _INLINE_COMMENT_RE.sub("", line).split()
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(OwnerRule(line_no, pattern, tuple(tokens[1:])))
    return tuple(rules)


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path`` (last match wins), if any."""
    winner = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the valid owners of ``path``; empty when it is unowned."""
    rule = effective_rule(rules, _normalize(path))
    return rule.valid_owners if rule else ()


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def audit_codeowners(text: str, files: Iterable[str]) -> CoverageReport:
    """Resolve owners for every path in ``files`` against CODEOWNERS ``text``.

    Coverage is the percentage of distinct paths with at least one valid
    owner, rounded to two decimals; an empty file list counts as fully
    covered.
    """
    rules = parse_codeowners(text)
    paths = sorted({_normalize(path) for path in files})

    assignments = []
    unowned = []
    counts: Counter[str] = Counter()
    winners: set[int] = set()
    overriders: dict[int, set[int]] = {rule.line: set() for rule in rules}
    for path in paths:
        matching = [rule for rule in rules if rule.matches(path)]
        owners: tuple[str, ...] = ()
        if matching:
            winner = matching[-1]
            winners.add(winner.line)
            for rule in matching[:-1]:
                overriders[rule.line].add(winner.line)
            owners = winner.valid_owners
        assignments.append((path, owners))
        if owners:
            counts.update(owners)
        else:
            unowned.append(path)

    dead_rules = tuple(
        DeadRule(rule, tuple(sorted(overriders[rule.line])))
        for rule in rules
        if rule.line not in winners
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        assignments=tuple(assignments),
        unowned=tuple(unowned),
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        coverage_percent=coverage,
    )
