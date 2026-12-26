"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_ownership`` resolves a whole file list into an
:class:`OwnershipReport` with unowned paths, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- ``#`` starts a comment, either on its own line or after whitespace;
- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule without owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for a ``@user``, ``@org/team``, or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS ``pattern`` into a regex over repository paths."""
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    if pattern.endswith("/"):
        suffix = "/.*"
    elif body.rsplit("/", 1)[-1] == "*":
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    parts = []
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
    return re.compile(f"^{prefix}{''.join(parts)}{suffix}$")


def normalize_path(path: str) -> str:
    """Return ``path`` as a ``/``-separated path relative to the repository root."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return compile_pattern(self.pattern).match(normalize_path(path)) is not None


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``text`` into rules, in file order, skipping comments."""
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(OwnerRule(line=number, pattern=tokens[0], owners=tuple(tokens[1:])))
    return rules


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None`` if none match."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that owns no file: ``reason`` is ``"no-match"`` or ``"shadowed"``."""

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; every collection is sorted."""

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def audit_ownership(rules: Sequence[OwnerRule], files: Iterable[str]) -> OwnershipReport:
    """Resolve owners for ``files`` and summarise coverage of ``rules``.

    A file is owned when its effective rule lists at least one owner. Coverage
    is the owned share of the distinct files, as a percentage rounded to two
    decimals; an empty file list counts as fully covered.
    """
    paths = sorted({normalize_path(path) for path in files})
    assignments: dict[str, tuple[str, ...]] = {}
    effective: set[int] = set()
    matched: set[int] = set()
    for path in paths:
        rule = resolve_owners(rules, path)
        assignments[path] = rule.owners if rule else ()
        if rule:
            effective.add(rule.line)
        matched.update(r.line for r in rules if not r.invalid_owners and r.matches(path))

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if rule.line in matched else "no-match")
        for rule in rules
        if not rule.invalid_owners and rule.line not in effective
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in assignments.items() if not owners)

    counts: dict[str, int] = {}
    for owners in assignments.values():
        for owner in set(owners):
            counts[owner] = counts.get(owner, 0) + 1
    owner_counts = {owner: counts[owner] for owner in sorted(counts)}

    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0
    return OwnershipReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
        coverage_percent=coverage,
    )
