"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_rule`` / ``effective_owners`` apply GitHub's *last match wins*
precedence to one path, and ``audit_codeowners`` resolves a whole repository
file list into a deterministic :class:`CoverageReport`.

Pattern semantics (the gitignore-style subset GitHub supports):

- ``#`` starts a comment, either on its own line or after the owners; ``\\#``
  escapes a pattern that starts with ``#``;
- a leading ``/`` or any inner ``/`` anchors the pattern at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory; a pattern naming
  a directory without it also owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` spans zero or more directories and
  a trailing ``/**`` matches everything beneath.

A rule with an invalid owner handle is reported and ignored when resolving,
mirroring GitHub skipping lines it cannot parse.  A rule without owners makes
the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import repo_path

_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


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
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return self._regex.fullmatch(path) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"shadowed"`` when it matches files but later rules override
    every one of them (``shadowed_by`` lists those rules' lines), or
    ``"unmatched"`` when it matches no file at all.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a user, team, or email address."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`.

    ``assignments`` maps every de-duplicated path (sorted) to its effective
    owners; ``owner_counts`` maps each owner (sorted) to the number of files it
    owns; ``coverage_percent`` is the owned share of files rounded to two
    decimals, and ``100.0`` for an empty file list.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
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
    """Translate a CODEOWNERS pattern into a regex over full repository paths."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.strip("/")
    body = body.strip("/")
    if not body:
        return re.compile(r"(?!)")

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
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
    elif body.rsplit("/", 1)[-1] != "*":
        out.append("(?:/.*)?")
    return re.compile("".join(out))


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule with valid owners that matches ``path``."""
    normalized = repo_path(path)
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(normalized):
            winner = rule
    return winner


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; ``()`` when it is unowned."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``paths`` and report coverage gaps and rule problems."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: effective_rule(rules, path) for path in files}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)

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

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts = Counter(owner for owners in assignments.values() for owner in set(owners))
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0

    return CoverageReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
