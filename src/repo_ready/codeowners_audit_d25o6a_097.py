"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a repository.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_rule`` applies *last match wins* precedence to a single path, and
``audit_ownership`` resolves a whole file list, reporting unowned paths, dead
rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics (the gitignore subset GitHub documents):

- a pattern starting with ``/`` or containing a ``/`` before its last
  character is anchored at the repository root; otherwise it matches at any
  depth;
- a trailing ``/`` matches a directory, i.e. every path beneath it;
- a pattern without a trailing ``/`` matches the path itself or anything
  beneath it, except that a final ``/*`` only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a line with an invalid owner handle is ignored when resolving,
and a rule with no owners makes the paths it matches unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex matching repository paths."""
    pattern = pattern.replace("\\#", "#")
    directory_only = pattern.endswith("/")
    body = pattern.strip("/") if directory_only else pattern.lstrip("/")
    anchored = pattern.startswith("/") or "/" in body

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
    elif body.endswith("/*") and not body.endswith("**/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + "".join(parts) + suffix + r"\Z")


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
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return pattern_to_regex(self.pattern).match(path.lstrip("/")) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file; ``reason`` is ``"unmatched"`` or ``"shadowed"``."""

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; all sequences are sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse CODEOWNERS ``text`` into rules, skipping blank and comment lines."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(OwnerRule(number, tokens[0], tuple(tokens[1:])))
    return tuple(rules)


def _active(rules: Iterable[OwnerRule]) -> list[OwnerRule]:
    return [rule for rule in rules if not rule.invalid_owners]


def resolve_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(_active(rules)):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; empty when it is unowned."""
    rule = resolve_rule(rules, path)
    return rule.owners if rule else ()


def audit_ownership(rules: Sequence[OwnerRule], files: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for every path in ``files`` and summarise coverage.

    A dead rule is a valid rule that is never the effective match for any
    file: ``"unmatched"`` if it matches nothing, ``"shadowed"`` if every file
    it matches is claimed by a later rule. Coverage is the percentage of files
    with at least one owner, rounded to two decimals (100.0 for no files).
    """
    paths = sorted({path.lstrip("/") for path in files})
    active = _active(rules)

    owners_by_file: dict[str, tuple[str, ...]] = {}
    winners: set[int] = set()
    matched: set[int] = set()
    for path in paths:
        hits = [rule for rule in active if rule.matches(path)]
        matched.update(rule.line for rule in hits)
        if hits:
            winners.add(hits[-1].line)
        owners_by_file[path] = hits[-1].owners if hits else ()

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if rule.line in matched else "unmatched")
        for rule in active
        if rule.line not in winners
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    counts = Counter(owner for owners in owners_by_file.values() for owner in owners)
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0

    return OwnershipAudit(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
