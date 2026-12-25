"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to one path,
and ``audit_codeowners`` resolves a whole repository file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts and the
coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern with no ``/`` except a trailing one matches at any depth
  (unanchored); any other ``/`` anchors it at the repository root;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories.

As on GitHub, a line with an invalid owner handle is ignored when resolving,
and a matching rule without owners leaves the path unowned.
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
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a valid handle or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is won by a later rule; in that
    case ``shadowed_by`` lists the winning lines in ascending order.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`.

    ``owners_by_path`` maps every de-duplicated file (sorted) to its effective
    owners; ``owner_counts`` holds ``(owner, files)`` pairs sorted by owner.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners_by_path)

    @property
    def owned(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Share of owned files as a percentage rounded to two decimals.

        A repository with no files is fully covered.
        """
        if not self.total:
            return 100.0
        return round(self.owned * 100 / self.total, 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(token) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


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
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve ownership for ``files`` and report coverage problems."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize(path) for path in files})

    winners = {path: _winning_rule(rules, path) for path in paths}
    owners_by_path = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    counts = Counter(owner for owners in owners_by_path.values() for owner in owners)

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            lines = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", lines))

    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items())),
    )


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches ``path``."""
    path = _normalize(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _normalize(path: str) -> str:
    return path.replace("\\", "/").strip("/")


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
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
    return re.compile("".join(out))
