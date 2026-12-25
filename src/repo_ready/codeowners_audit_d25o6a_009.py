"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``match_pattern`` implements the gitignore-style matcher GitHub uses,
``resolve_owners`` applies *last match wins* precedence to one path, and
``audit_coverage`` resolves a whole file list into a :class:`CoverageReport`.

Pattern semantics:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; a leading ``**/``, an inner ``/**/`` and
  a trailing ``/**`` span any number of directories.

As on GitHub, a line containing an invalid owner handle is ignored when
resolving owners, and a matching line without owners leaves paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_HANDLE_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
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
    """A rule that matches files but is overridden by later rules for all of them."""

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is deterministically ordered.

    ``owners`` maps each normalized path (sorted) to its effective owners.
    ``owner_counts`` maps each owner to the number of files it owns, sorted by
    descending count then owner name.  ``invalid_owners`` lists
    ``(line, handle)`` pairs.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Percentage of files with an owner, rounded to two decimals (100.0 if empty)."""
        if not self.owners:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return bool(_HANDLE_RE.match(token) or _EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and ``#`` comments (whole-line or trailing) are skipped; ``\\#``
    escapes a pattern that starts with ``#``.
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
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    return _compile(pattern).fullmatch(_normalize(path)) is not None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(rules, _normalize(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``paths`` and report gaps in the ``CODEOWNERS`` text."""
    rules = parse_codeowners(content)
    files = sorted({_normalize(path) for path in paths})

    winners = {path: _winning_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if matched and all(winners[path] is not rule for path in matched):
            shadowing = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowing)))

    invalid = tuple((rule.line, owner) for rule in rules for owner in rule.invalid_owners)
    counts = Counter(owner for found in owners.values() for owner in found)
    owner_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    return CoverageReport(owners, unowned, tuple(dead_rules), invalid, owner_counts)


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def _winning_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _compile(pattern: str) -> re.Pattern[str]:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return re.compile(r"(?!)")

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

    if dir_only:
        out.append("/.*")
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
