"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``pattern_matches`` implements the gitignore-style path matching
GitHub uses, ``effective_owners`` applies *last match wins* precedence, and
``audit_coverage`` reports unowned paths, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage for a repository file list.

Matching rules:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory, i.e. everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving
owners, and a rule with no owners leaves matching paths unowned.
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
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"no-match"`` when the rule matches no file, or
    ``"shadowed"`` when later rules (``shadowed_by`` line numbers) override it
    for every file it matches.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``owners_by_path`` maps each de-duplicated file to its effective owners
    (``()`` when unowned).  ``coverage_percent`` is the owned share of files
    rounded to two decimals, and ``100.0`` when there are no files.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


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


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    path = _normalize(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    regex = _compile(body, anchored=pattern.startswith("/") or "/" in body)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners from the last valid rule matching ``path``, else ``()``."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_coverage(text: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_codeowners(text)
    paths = sorted({_normalize(path) for path in files})

    winners = {path: _winning_rule(rules, path) for path in paths}
    owners_by_path = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    counts = Counter(owner for owners in owners_by_path.values() for owner in set(owners))

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule.line, rule.pattern, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )
    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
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
