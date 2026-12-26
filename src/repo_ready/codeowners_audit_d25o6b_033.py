"""GitHub ``CODEOWNERS`` parser, path matcher, and coverage auditor.

``parse_codeowners`` turns ``CODEOWNERS`` text into ordered :class:`Rule`
entries, ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_coverage`` resolves a whole repository file list and
reports unowned files, dead rules, invalid owner handles, per-owner file
counts, and the coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern with no ``/`` except a trailing one matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches directories only, i.e. every file beneath them;
- a pattern naming a directory also owns every file beneath it, except that a
  final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

A rule with an invalid owner handle is skipped when resolving, as GitHub does
for lines with invalid syntax.  A rule with no owners makes matching files
unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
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
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches ``path``."""
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    win for all of them (``shadowed_by`` lists their line numbers), or
    ``"unmatched"`` when it matches no file at all.
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_counts`` maps each owner,
    in sorted order, to the number of files it owns.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, rounded to two decimals (100.0 if empty)."""
        if not self.owners:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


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
    """Return ``True`` when CODEOWNERS ``pattern`` matches file ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    path = _normalize(path)
    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve ownership of ``files`` against ``CODEOWNERS`` text and audit it."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize(path) for path in files})

    winners = {path: _winning_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            lines = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", lines))

    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)
    return CoverageReport(
        owners=owners,
        unowned=tuple(path for path, path_owners in owners.items() if not path_owners),
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(
            InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
        ),
        owner_counts=dict(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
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
