"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_ownership`` resolves a whole file list, reporting unowned
paths, dead rules, invalid owner handles, per-owner file counts, and the
coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern containing a ``/`` anywhere but at its end is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

Invalid owner handles are reported but do not change resolution.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import repo_path

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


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
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in _pattern_body(self.pattern).rstrip("/")

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return self._regex.fullmatch(path) is not None


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not ``@user``, ``@org/team``, or an email."""

    line: int
    handle: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by a later rule;
    ``shadowed_by`` lists those later rules' line numbers.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; every collection is sorted.

    ``assignments`` maps each de-duplicated path to its effective owners (an
    empty tuple when unowned).  ``coverage_percent`` is the share of owned
    paths rounded to two decimals, ``100.0`` when there are no paths.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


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


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a ``CODEOWNERS`` pattern into a regex matched against whole paths."""
    body = _pattern_body(pattern)
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")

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

    if dir_only:
        out.append("/.*")
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; ``()`` when no rule matches or it lists no owners."""
    rule = effective_rule(rules, repo_path(path))
    return rule.owners if rule else ()


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for every path in ``paths`` and audit the ``CODEOWNERS`` text."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: effective_rule(rules, path) for path in files}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)

    dead_rules = []
    for rule in rules:
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule.line, rule.pattern, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, handle)
        for rule in rules
        for handle in rule.owners
        if not is_valid_owner(handle)
    )

    counts = Counter(owner for owners in assignments.values() for owner in set(owners))
    owner_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    owned = len(files) - len(unowned)
    coverage_percent = round(100 * owned / len(files), 2) if files else 100.0

    return OwnershipAudit(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
        coverage_percent=coverage_percent,
    )


def _pattern_body(pattern: str) -> str:
    return pattern[1:] if pattern.startswith("\\#") else pattern
