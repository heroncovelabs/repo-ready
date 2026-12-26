"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``effective_rule`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_coverage`` resolves a whole file list into an
:class:`AuditReport` with unowned paths, dead rules, invalid owner handles,
per-owner file counts and the coverage percentage.

Pattern semantics follow the subset GitHub documents:

- ``#`` starts a comment at the beginning of a line or after whitespace;
  ``\\#`` is a literal hash;
- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory, and any other
  pattern also owns everything beneath a matching directory, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a line containing an invalid owner handle is skipped when
resolving owners, and a matching pattern without owners leaves paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|\s)(?<!\\)#.*$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def _is_anchored(pattern: str) -> bool:
    return pattern.startswith("/") or "/" in pattern.rstrip("/")


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    anchored = _is_anchored(pattern)
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    direct_children_only = (body == "*" and anchored) or body.endswith("/*")

    parts: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            parts.append(".*")
            i += 2
        elif body[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif body[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(body[i]))
            i += 1

    prefix = "" if anchored else "(?:.*/)?"
    if directory_only:
        suffix = "/.*"
    elif direct_children_only:
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(f"^{prefix}{''.join(parts)}{suffix}$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", _glob_to_regex(self.pattern))

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return _is_anchored(self.pattern)

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return bool(self._regex.match(normalize_path(path)))


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file in the audited list.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by the later rules
    listed in ``shadowed_by``.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class AuditReport:
    """Ownership resolution for a repository file list."""

    owners_by_path: Mapping[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: Mapping[str, int]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` with ``/`` separators and no leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return tuple(rules)


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def audit_coverage(rules: Iterable[OwnerRule], files: Iterable[str]) -> AuditReport:
    """Resolve owners for ``files`` and report coverage gaps and rule problems."""
    rules = tuple(rules)
    paths = sorted({normalize_path(path) for path in files})

    owners_by_path: dict[str, tuple[str, ...]] = {}
    winners: dict[str, OwnerRule | None] = {}
    for path in paths:
        winner = effective_rule(rules, path)
        winners[path] = winner
        owners_by_path[path] = winner.owners if winner else ()

    unowned = tuple(path for path in paths if not owners_by_path[path])

    dead_rules: list[DeadRule] = []
    winning_lines = {rule.line for rule in winners.values() if rule is not None}
    for rule in rules:
        if rule.invalid_owners or rule.line in winning_lines:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule=rule, reason="unmatched"))
            continue
        shadowers = sorted({winner.line for path in matched if (winner := winners[path])})
        dead_rules.append(DeadRule(rule=rule, reason="shadowed", shadowed_by=tuple(shadowers)))

    invalid = tuple(
        InvalidOwner(line=rule.line, handle=handle)
        for rule in rules
        for handle in rule.invalid_owners
    )

    counts: dict[str, int] = {}
    for owners in owners_by_path.values():
        for owner in dict.fromkeys(owners):
            counts[owner] = counts.get(owner, 0) + 1

    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0

    return AuditReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
