"""Parse GitHub ``CODEOWNERS`` files, resolve owners, and audit coverage.

``parse_codeowners`` turns the file text into ordered :class:`Rule` entries,
``resolve_owners`` applies *last match wins* precedence to one path, and
``audit_codeowners`` reports unowned files, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage for a repository file list.

Pattern semantics follow the gitignore-style subset GitHub supports:

- ``#`` starts a comment, either on its own line or after whitespace;
- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory, and a pattern
  naming a directory also owns its contents, except that a final ``*``
  segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex over repository paths."""
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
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
    elif body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(f"{prefix}{''.join(parts)}{suffix}")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are well-formed handles or emails."""
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return pattern_to_regex(self.pattern).fullmatch(path.lstrip("/")) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective match for any file.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by a later rule.
    """

    rule: Rule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token found on CODEOWNERS line ``line``."""

    line: int
    owner: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    ``owners_by_file`` maps every de-duplicated file (sorted) to its effective
    valid owners; ``unowned`` lists files without any.  ``owner_file_counts``
    is sorted by owner.  ``coverage_percent`` is rounded to two decimals and is
    ``100.0`` when there are no files.
    """

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS ``text`` into rules in file order."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if tokens:
            rules.append(Rule(line=number, pattern=tokens[0], owners=tuple(tokens[1:])))
    return rules


def resolve_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last rule matching ``path``, or ``None`` if none does."""
    winner = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective valid owners of ``path`` (empty when unowned)."""
    rule = resolve_rule(rules, path)
    return rule.valid_owners if rule else ()


def audit_codeowners(rules: Iterable[Rule], files: Iterable[str]) -> AuditReport:
    """Audit ``rules`` against the repository ``files`` list."""
    rules = list(rules)
    paths = sorted({path.lstrip("/") for path in files})

    owners_by_file: dict[str, tuple[str, ...]] = {}
    matched: set[int] = set()
    winning: set[int] = set()
    for path in paths:
        winner = None
        for index, rule in enumerate(rules):
            if rule.matches(path):
                matched.add(index)
                winner = index
        if winner is not None:
            winning.add(winner)
        owners_by_file[path] = rules[winner].valid_owners if winner is not None else ()

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if index in matched else "no-match")
        for index, rule in enumerate(rules)
        if index not in winning
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    counts: dict[str, int] = {}
    for owners in owners_by_file.values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0
    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
