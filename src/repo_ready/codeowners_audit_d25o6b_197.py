"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`Rule` entries,
``match_pattern`` implements GitHub's gitignore-style path matching,
``resolve_rule`` applies *last match wins* precedence, and
``audit_codeowners`` reports effective owners, unowned paths, dead rules,
invalid owner handles, per-owner file counts, and coverage percentage.

Pattern semantics:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` segment only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a line with any invalid owner handle is ignored when resolving
owners, and a matching rule without owners leaves the path unowned.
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
        """Return owner tokens that are not ``@user``, ``@org/team`` or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never decides ownership of any file.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by the later rules
    listed in ``shadowed_by`` (line numbers).
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`; every collection is sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float

    def to_dict(self) -> dict[str, object]:
        return {
            "owners_by_file": {path: list(owners) for path, owners in self.owners_by_file.items()},
            "unowned": list(self.unowned),
            "dead_rules": [
                {
                    "line": dead.rule.line,
                    "pattern": dead.rule.pattern,
                    "reason": dead.reason,
                    "shadowed_by": list(dead.shadowed_by),
                }
                for dead in self.dead_rules
            ],
            "invalid_owners": [
                {"line": item.line, "pattern": item.pattern, "owner": item.owner}
                for item in self.invalid_owners
            ],
            "owner_counts": dict(self.owner_counts),
            "coverage_percent": self.coverage_percent,
        }


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(token) or _TEAM_RE.match(token) or _EMAIL_RE.match(token))


def parse_codeowners(text: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped, a token starting with ``#``
    ends the line, and ``\\#`` escapes a pattern that starts with ``#``.
    """
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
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


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    path = path.strip("/")
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.strip("/")
    body = body.strip("/")
    if not body or not path:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last rule with valid owners matching ``path``, if any."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (``()`` when unowned)."""
    rule = resolve_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(text: str, files: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against a list of repository files."""
    rules = parse_codeowners(text)
    paths = sorted({path.strip("/") for path in files if path.strip("/")})

    winners: dict[str, Rule] = {}
    owners_by_file: dict[str, tuple[str, ...]] = {}
    unowned = []
    counts: Counter[str] = Counter()
    for path in paths:
        rule = resolve_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        owners = rule.owners if rule else ()
        owners_by_file[path] = owners
        if owners:
            counts.update(set(owners))
        else:
            unowned.append(path)

    valid_rules = [rule for rule in rules if not rule.invalid_owners]
    dead_rules = []
    for rule in valid_rules:
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))

    invalid = [
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    ]

    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0
    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=tuple(unowned),
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(invalid),
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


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
