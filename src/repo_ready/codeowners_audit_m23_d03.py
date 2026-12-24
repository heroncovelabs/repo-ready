"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`Rule` entries,
``pattern_matches`` implements the gitignore-style matching GitHub uses, and
``audit_codeowners`` resolves the effective owners of every repository file
(last matching rule wins), reporting unowned files, dead rules, invalid owner
handles, per-owner file counts, and the coverage percentage.

Pattern semantics:

- ``#`` starts a comment (``\\#`` escapes a pattern starting with ``#``);
- a pattern containing ``/`` anywhere but at its end is anchored at the
  repository root, otherwise it matches at any depth;
- a pattern that matches a directory owns everything beneath it, and a
  trailing ``/`` restricts the pattern to directories;
- a final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories.

Invalid owner handles are reported and ignored when resolving, so a rule whose
owners are all invalid leaves its matching files unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_MAX_HANDLE_LENGTH = 39
_USER_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(owner for owner in self.owners if is_valid_owner(owner)))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    override it for all of them (``shadowed_by`` lists their line numbers),
    or ``"unmatched"`` when it matches no file at all.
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

    ``owners`` maps every file (sorted) to its effective owners; files with
    no owners are also listed in ``unowned``.  ``owner_counts`` maps each owner
    (sorted by name) to the number of files it owns.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, as a percentage rounded to 2 places."""
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    match = _USER_RE.match(token) or _TEAM_RE.match(token)
    if match:
        return len(match.group(1)) <= _MAX_HANDLE_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order, skipping comments."""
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
    """Return ``True`` when ``pattern`` matches repository-relative ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = _normalize(path).split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append("/".join(parts))
    return any(regex.fullmatch(candidate) for candidate in candidates)


def effective_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the valid owners of ``path`` under last-match-wins precedence."""
    rule = effective_rule(rules, path)
    return rule.valid_owners if rule else ()


def audit_codeowners(content: str, files: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against a list of repository files."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize(path) for path in files})

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.valid_owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in paths if not owners[path])
    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)

    dead_rules = []
    for rule in rules:
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    return AuditReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
    )


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    path = path.strip("/")
    if not path:
        raise ValueError("empty repository path")
    return path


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
