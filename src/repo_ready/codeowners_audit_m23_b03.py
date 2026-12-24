"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_owners`` applies GitHub's *last match wins* precedence to
one path, and ``audit_ownership`` resolves a whole file list, reporting unowned
paths, dead rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; a leading or inner ``**/`` and a trailing
  ``/**`` span any number of directories.

As on GitHub, a rule containing an invalid owner handle is ignored when
resolving, and a matching rule without owners leaves the path unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_MAX_HANDLE_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(handle):
        return len(handle) - 1 <= _MAX_HANDLE_LENGTH
    if _TEAM_RE.match(handle):
        return handle.index("/") - 1 <= _MAX_HANDLE_LENGTH
    return bool(_EMAIL_RE.match(handle))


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
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _compile_pattern(self.pattern).fullmatch(_normalize(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any audited file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    (``shadowed_by`` line numbers) always override it, or ``"unmatched"`` when
    it matches no file at all.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a valid user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`.

    ``files`` maps every de-duplicated path (sorted) to its effective owners.
    ``owner_counts`` maps each owner (sorted) to the number of files it owns.
    """

    files: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Percentage of files with an owner, rounded to two decimals.

        An empty file list is fully covered.
        """
        if not self.files:
            return 100.0
        owned = len(self.files) - len(self.unowned)
        return round(100 * owned / len(self.files), 2)


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for ``paths`` and report coverage problems."""
    rules = parse_rules(content)
    valid_rules = [rule for rule in rules if not rule.invalid_owners]
    files: dict[str, tuple[str, ...]] = {}
    winners: dict[str, OwnerRule | None] = {}
    owner_counts: dict[str, int] = {}
    for path in sorted(set(map(_normalize, paths))):
        rule = _winning_rule(rules, path)
        winners[path] = rule
        files[path] = rule.owners if rule else ()
        for owner in files[path]:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    dead_rules = []
    for rule in valid_rules:
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))

    return OwnershipAudit(
        files=files,
        unowned=tuple(path for path, owners in files.items() if not owners),
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(
            InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
        ),
        owner_counts=dict(sorted(owner_counts.items())),
    )


def _normalize(path: str) -> str:
    return path.replace("\\", "/").strip("/")


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


@lru_cache(maxsize=None)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return re.compile(r"(?!)")
    anchored = pattern.startswith("/") or "/" in body

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        at_segment_start = i == 0 or body[i - 1] == "/"
        if body.startswith("**/", i) and at_segment_start:
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and at_segment_start and i:
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1

    if dir_only:
        out.append("/.*")
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
