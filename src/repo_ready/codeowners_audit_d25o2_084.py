"""Parse GitHub ``CODEOWNERS`` files, resolve owners, and audit coverage.

``parse_codeowners`` turns file text into ordered :class:`Rule` entries,
``resolve_owners`` applies *last match wins* precedence to a single path, and
``audit_codeowners`` resolves a whole repository file list, reporting unowned
paths, dead rules, invalid owner handles, per-owner file counts, and the
coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern with a ``/`` at the start or in the middle is anchored at the
  repository root, otherwise it matches at any depth;
- a pattern also matches everything beneath a matching directory, a trailing
  ``/`` restricts it to directories, and a final ``/*`` segment matches only
  direct children;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.
"""

from __future__ import annotations

import re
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
    regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regex", compile_pattern(self.pattern))

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return self.regex.fullmatch(_normalize(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``shadowed_by`` lists the lines of the later rules that override it for
    every file it matches; it is empty when the rule matches no file at all.
    """

    rule: Rule
    shadowed_by: tuple[int, ...]

    @property
    def shadowed(self) -> bool:
        return bool(self.shadowed_by)


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    handle: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    ``owners`` maps every (de-duplicated, sorted) file to its effective valid
    owners; ``owner_counts`` is sorted by owner handle; ``coverage_percent`` is
    the owned share rounded to two decimals, and ``100.0`` with no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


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


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a ``CODEOWNERS`` pattern into a full-match path regex."""
    body = pattern.removeprefix("\\")
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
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
    elif not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))


def effective_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the valid owners of ``path`` from its last matching rule."""
    rule = effective_rule(rules, path)
    return rule.valid_owners if rule else ()


def audit_codeowners(text: str, files: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``.

    A file is unowned when no rule matches it or its effective rule has no
    valid owners.
    """
    rules = parse_codeowners(text)
    paths = sorted(set(map(_normalize, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.valid_owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in paths if not owners[path])

    dead_rules = []
    for rule in rules:
        matched = [path for path in paths if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts: dict[str, int] = {}
    for path_owners in owners.values():
        for owner in set(path_owners):
            counts[owner] = counts.get(owner, 0) + 1

    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0
    return AuditReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _normalize(path: str) -> str:
    return path.replace("\\", "/").removeprefix("./").lstrip("/")
