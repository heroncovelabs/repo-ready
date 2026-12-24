"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies *last match wins* precedence to one path, and
``audit_ownership`` resolves a whole file list, reporting unowned paths, dead
rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts the pattern to directories;
- a final ``*`` segment after a directory (``docs/*``) matches direct
  children only;
- ``*`` and ``?`` never cross ``/``, while ``**/`` and a trailing ``/**``
  span any number of directories.

As on GitHub, a rule containing an invalid owner handle is ignored when
resolving owners, and a rule without owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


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
        """Return ``True`` when the pattern matches repository ``path``."""
        return _pattern_regex(self.pattern).fullmatch(normalize_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file; ``reason`` is ``"shadowed"`` or ``"unmatched"``.

    ``shadowed_by`` lists the lines of the later rules that win instead.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a valid user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; every collection is sorted.

    ``owners_by_path`` maps each de-duplicated file to its effective owners
    (``()`` when unowned).  ``owner_file_counts`` pairs each owner with the
    number of files it owns, and ``coverage_percent`` is the share of owned
    files rounded to two decimals (``100.0`` for an empty file list).
    """

    rules: tuple[OwnerRule, ...]
    owners_by_path: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


def normalize_path(path: str) -> str:
    """Return ``path`` as a ``/``-separated path relative to the repository root."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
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


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for ``paths`` against ``CODEOWNERS`` text and audit coverage.

    A valid rule is *dead* when it wins for no file: ``shadowed`` if it matches
    files that later rules always override, ``unmatched`` if it matches none.
    """
    rules = parse_codeowners(content)
    files = sorted({normalize_path(path) for path in paths} - {""})

    winners = {path: _winning_rule(rules, path) for path in files}
    owners_by_path = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in owners_by_path if not owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(overriding)))

    invalid_owners = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    counts = Counter(owner for _, owners in owners_by_path for owner in set(owners))
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0

    return OwnershipAudit(
        rules=rules,
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_file_counts=tuple(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return re.compile(r"(?!)")

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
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
    elif not (anchored and body.endswith("/*")):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
