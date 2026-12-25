"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``match_pattern`` implements the gitignore-style path matching GitHub uses,
``resolve_owner_rule`` applies *last match wins* precedence, and
``audit_coverage`` reports unowned paths, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage for a list of files.

Matching rules:

- a pattern with no ``/`` except a trailing one matches at any depth; any
  other pattern (including one starting with ``/``) is anchored at the root;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also matches everything beneath it, except
  that a final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a line containing an invalid owner handle is ignored when
resolving owners, and a rule without owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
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


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    always win for them, or ``"unmatched"`` when it matches no file at all.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; all sequences are sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(token) or _TEAM_RE.match(token) or _EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and ``#`` comments are skipped, including trailing comments
    after the owners.  A leading ``\\#`` escapes a pattern starting with ``#``.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    return _compile(pattern).fullmatch(path.strip("/")) is not None


def resolve_owner_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and match_pattern(rule.pattern, path):
            return rule
    return None


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a list of repository file paths."""
    rules = parse_codeowners(content)
    files = sorted({path.strip("/") for path in paths if path.strip("/")})

    owners_by_path: dict[str, tuple[str, ...]] = {}
    unowned = []
    winners = set()
    counts: Counter[str] = Counter()
    for path in files:
        rule = resolve_owner_rule(rules, path)
        if rule is not None:
            winners.add(rule.line)
        if rule is None or not rule.owners:
            unowned.append(path)
            continue
        owners_by_path[path] = rule.owners
        counts.update(set(rule.owners))

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners or rule.line in winners:
            continue
        matched = any(match_pattern(rule.pattern, path) for path in files)
        dead_rules.append(DeadRule(rule, "shadowed" if matched else "unmatched"))

    invalid = tuple((rule.line, owner) for rule in rules for owner in rule.invalid_owners)
    coverage = round(100 * len(owners_by_path) / len(files), 2) if files else 100.0
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=tuple(unowned),
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        return re.compile(r"(?!)")
    anchored = pattern.startswith("/") or "/" in body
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
    elif body.split("/")[-1] != "*":
        out.append("(?:/.*)?")
    return re.compile("".join(out))
