"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``match_pattern`` implements the gitignore-style pattern subset GitHub uses,
``resolve_owners`` applies *last match wins* precedence to one path, and
``audit_codeowners`` resolves a whole file list, reporting unowned paths,
shadowed (dead) rules, invalid owner handles, per-owner file counts, and the
coverage percentage.

Pattern semantics:

- a pattern containing ``/`` (other than a trailing one) is anchored at the
  repository root; otherwise it matches at any depth;
- a pattern also matches everything beneath a directory it names, and a
  trailing ``/`` restricts it to directories;
- a final ``/*`` segment matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a line containing an invalid owner handle is skipped when
resolving, and a matching rule without owners leaves the path unowned.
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
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team``, or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that matches files but is overridden for every one of them.

    ``shadowed_by`` lists the line numbers of the rules that win instead.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`.

    ``owners`` maps every de-duplicated path (sorted) to its effective owners;
    ``owner_file_counts`` is sorted by owner handle; ``coverage_percent`` is the
    share of owned paths rounded to two decimals, ``100.0`` for no paths.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.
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
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    if dir_only:
        suffix = "/.*"
    elif body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    prefix = "" if anchored else "(?:.*/)?"
    regex = prefix + _translate(body) + suffix
    return re.fullmatch(regex, _normalize(path)) is not None


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_codeowners(text: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve every path in ``paths`` against ``text`` and summarise coverage."""
    rules = parse_codeowners(text)
    files = sorted({_normalize(path) for path in paths})

    winners = {path: _winning_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in files if not owners[path])

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if matched and all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    counts = Counter(owner for path in files for owner in owners[path])
    total = len(files)
    percent = round(100 * (total - len(unowned)) / total, 2) if total else 100.0
    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=percent,
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def _translate(body: str) -> str:
    out = []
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
    return "".join(out)
