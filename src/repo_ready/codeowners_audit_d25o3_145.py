"""GitHub ``CODEOWNERS`` parser, path matcher, and ownership coverage auditor.

``parse_codeowners`` turns ``CODEOWNERS`` text into ordered rules,
``effective_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_coverage`` resolves a whole repository file list into a
:class:`CoverageReport` with unowned paths, dead rules, invalid owner handles,
per-owner file counts and the coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. every file beneath them;
- a pattern naming a directory also owns every file beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule with no owners makes the paths it wins unowned.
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
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team`` or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository file ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns none of the audited files.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    win all of them (their lines are in ``shadowed_by``), or ``"unmatched"``
    when it matches no file at all.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners_by_path`` maps every audited path (sorted) to its effective
    owners; ``owner_file_counts`` maps each owner (sorted) to the number of
    files it owns.  ``coverage_percent`` is the owned share of files rounded
    to two decimals, and ``100.0`` when there are no files.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]

    @property
    def total_files(self) -> int:
        return len(self.owners_by_path)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total_files:
            return 100.0
        return round(100 * self.owned_files / self.total_files, 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(token) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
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
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches file ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = _normalize(path).split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if body == "*" or body.endswith("/*"):
        candidates = []
    if not dir_only:
        candidates.append("/".join(parts))
    return any(regex.fullmatch(candidate) for candidate in candidates)


def effective_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve ownership of ``paths`` against ``CODEOWNERS`` text."""
    rules = parse_codeowners(content)
    files = sorted({_normalize(path) for path in paths})

    winners = {path: _winning_rule(rules, path) for path in files}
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
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))

    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
    )


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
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
