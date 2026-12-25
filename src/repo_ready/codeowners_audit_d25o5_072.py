"""Parse GitHub ``CODEOWNERS`` rules and audit ownership coverage of a file list.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies *last match wins* precedence to one path,
and ``audit_ownership`` reports unowned paths, dead (shadowed or unmatched)
rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics (the gitignore-style subset GitHub documents):

- blank lines and lines starting with ``#`` are ignored, as is any trailing
  `` #`` comment; ``\\#`` escapes a literal ``#`` at the start of a pattern;
- a leading ``/`` or any ``/`` before the last character anchors the pattern
  at the repository root, otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` segment only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

Owner handles must be ``@user``, ``@org/team``, or an email address. Invalid
handles are reported and ignored; a winning rule left without valid owners
makes the path unowned, as does a rule with no owners at all.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` when ``handle`` is a user, team, or email owner."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def _translate(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS pattern into a full-path regular expression."""
    anchored = pattern.startswith("/") or "/" in pattern.rstrip("/")
    body = pattern.strip("/")
    directory_only = pattern.endswith("/")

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
    elif body.endswith("/*") and not body.endswith("/**"):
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
        object.__setattr__(self, "_regex", _translate(self.pattern))

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return bool(self._regex.match(path.lstrip("/")))


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"shadowed"`` when the rule matches files but a later rule
    always wins, or ``"unmatched"`` when it matches none of the files.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a valid user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; all collections are sorted."""

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``text`` into rules in file order."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens: list[str] = []
        for token in line.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def match_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective valid owners of ``path`` (empty when unowned)."""
    winner = match_rule(rules, path)
    return winner.valid_owners if winner else ()


def audit_ownership(rules: Iterable[OwnerRule], files: Iterable[str]) -> OwnershipReport:
    """Audit ownership of ``files`` against ``rules``."""
    rules = list(rules)
    paths = sorted({path.lstrip("/") for path in files})

    assignments: dict[str, tuple[str, ...]] = {}
    matched_lines: set[int] = set()
    winning_lines: set[int] = set()
    owner_counts: dict[str, int] = {}
    for path in paths:
        winner = None
        for rule in rules:
            if rule.matches(path):
                matched_lines.add(rule.line)
                winner = rule
        owners = winner.valid_owners if winner else ()
        if winner:
            winning_lines.add(winner.line)
        assignments[path] = owners
        for owner in owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if rule.line in matched_lines else "unmatched")
        for rule in rules
        if rule.line not in winning_lines
    )
    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in assignments.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0
    return OwnershipReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_counts=dict(sorted(owner_counts.items())),
        coverage_percent=coverage,
    )
