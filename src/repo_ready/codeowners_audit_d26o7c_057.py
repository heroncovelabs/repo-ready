"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_rule`` applies *last match wins* precedence to one path, and
``audit_ownership`` resolves a whole file list into per-file owners, unowned
paths, dead rules, invalid owner handles, per-owner file counts, and a
coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern with no ``/`` except a trailing one matches at any depth; a
  leading or inner ``/`` anchors it at the repository root;
- a trailing ``/`` matches everything beneath that directory;
- any other pattern also owns everything beneath a matching directory, except
  that a final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories.

As on GitHub, a rule with an invalid owner handle is skipped when resolving,
and a rule with no owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .models import repo_path

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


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
        return bool(self._regex.match(path))


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    handle: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective rule for any audited path.

    ``reason`` is ``"shadowed"`` when it matches paths that later rules always
    override, ``"no-match"`` when it matches nothing, and ``"invalid-owner"``
    when it is skipped because of a malformed owner handle.
    """

    line: int
    pattern: str
    reason: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; every collection is sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments (``#`` at line start or after whitespace) are
    skipped; ``\\#`` escapes a pattern that starts with ``#``.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if not tokens:
            continue
        pattern, *owners = tokens
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS pattern into a regex matched against file paths."""
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        return re.compile(r"(?!)")
    anchored = pattern.startswith("/") or "/" in body
    if body == "*" or body.endswith("/*"):
        suffix = "$"
    elif dir_only:
        suffix = "/"
    else:
        suffix = "(?:/|$)"
    return re.compile(("" if anchored else "(?:.*/)?") + _translate(body) + suffix)


def effective_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; ``()`` when it is unowned."""
    rule = effective_rule(rules, repo_path(path))
    return rule.owners if rule else ()


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipAudit:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Paths are normalized and de-duplicated.  ``coverage_percent`` is the share
    of owned paths rounded to two decimals, and ``100.0`` for an empty list.
    """
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: effective_rule(rules, path) for path in files}
    owners_by_path = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    counts = Counter(owner for owners in owners_by_path.values() for owner in owners)

    effective = {id(rule) for rule in winners.values() if rule}
    dead_rules = []
    for rule in rules:
        if id(rule) in effective:
            continue
        if rule.invalid_owners:
            reason = "invalid-owner"
        elif any(rule.matches(path) for path in files):
            reason = "shadowed"
        else:
            reason = "no-match"
        dead_rules.append(DeadRule(rule.line, rule.pattern, reason))

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, handle)
        for rule in rules
        for handle in rule.invalid_owners
    )
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0

    return OwnershipAudit(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _translate(body: str) -> str:
    out = []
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
    return "".join(out)
