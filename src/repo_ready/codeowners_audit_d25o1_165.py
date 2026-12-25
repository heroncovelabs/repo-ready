"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`Rule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_codeowners`` resolves a whole repository file list, reporting
unowned files, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Supported pattern syntax (the gitignore subset GitHub honours):

- ``#`` starts a comment, either on its own line or after whitespace;
- a pattern starting with ``/`` or containing an inner ``/`` is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return self._regex.fullmatch(path.lstrip("/")) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file; ``reason`` is ``"shadowed"`` or ``"no-match"``.

    ``shadowed_by`` lists the lines of the later rules that win instead.
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    handle: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`; every collection is sorted."""

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS pattern into a regex matching whole paths."""
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body):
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
    elif body.rsplit("/", 1)[-1] != "*":
        out.append("(?:/.*)?")
    return re.compile("".join(out))


def parse_codeowners(text: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order, skipping comments."""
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


def winning_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the valid owners of ``path`` from its winning rule (``()`` if none)."""
    rule = winning_rule(rules, path)
    return rule.valid_owners if rule else ()


def audit_codeowners(text: str, files: Iterable[str]) -> CodeownersAudit:
    """Resolve owners for ``files`` and report coverage problems.

    A file is unowned when no rule matches it or its winning rule has no valid
    owner.  A rule that wins for no file is dead: ``shadowed`` when it matches
    files that later rules always take over, ``no-match`` otherwise.
    """
    rules = parse_codeowners(text)
    paths = sorted({path.lstrip("/") for path in files})
    winners = {path: winning_rule(rules, path) for path in paths}

    owners = {}
    unowned = []
    for path, rule in winners.items():
        if rule and rule.valid_owners:
            owners[path] = rule.valid_owners
        else:
            unowned.append(path)

    winning_lines = {rule.line for rule in winners.values() if rule}
    dead_rules = []
    for rule in rules:
        if rule.line in winning_lines:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched:
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))
        else:
            dead_rules.append(DeadRule(rule, "no-match"))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)
    coverage = round(100.0 * len(owners) / len(paths), 2) if paths else 100.0
    return CodeownersAudit(
        owners=owners,
        unowned=tuple(unowned),
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
