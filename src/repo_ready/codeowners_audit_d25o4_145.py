"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`Rule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to one path,
and ``audit_codeowners`` resolves a whole file list, reporting unowned paths,
dead rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a line with an invalid owner handle is ignored when resolving,
and a matching rule without owners leaves its paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"no-match"`` when it matches no file, or ``"shadowed"``
    when every file it matches is claimed by the later rules on
    ``shadowed_by`` (line numbers).
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    owner: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    ``assignments`` maps every de-duplicated path (sorted) to its effective
    owners.  ``owner_counts`` is sorted by owner; a file with several owners
    counts once for each.  ``coverage_percent`` is rounded to two decimals and
    is ``100.0`` for an empty file list.
    """

    rules: tuple[Rule, ...]
    assignments: Mapping[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: Mapping[str, int]
    coverage_percent: float


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(token) or _TEAM_RE.match(token) or _EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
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
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    path = _normalize(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body or not path:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = []
    if not (body == "*" or body.endswith("/*")):
        candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, paths: Iterable[str]) -> AuditReport:
    """Resolve ownership of ``paths`` under ``content`` and report problems."""
    rules = parse_codeowners(content)
    files = sorted({_normalize(path) for path in paths} - {""})

    winners = {path: _winning_rule(rules, path) for path in files}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    counts: dict[str, int] = {}
    for owners in assignments.values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1
    owner_counts = dict(sorted(counts.items()))

    coverage = 100.0 if not files else round(100 * (len(files) - len(unowned)) / len(files), 2)
    return AuditReport(
        rules=rules,
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
        coverage_percent=coverage,
    )


def _normalize(path: str) -> str:
    path = path.replace("\\", "/").strip("/")
    return path[2:] if path.startswith("./") else path


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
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
    return re.compile("".join(out))
