"""Audit GitHub ``CODEOWNERS`` coverage of a repository file list.

``parse_codeowners`` reads the file into ordered :class:`OwnerRule` entries,
``effective_rule`` applies *last match wins* precedence to a single path, and
``audit_coverage`` reports unowned files, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern containing ``/`` anywhere but at its end is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` names a directory and matches everything beneath it;
- a pattern also matches everything beneath a directory it names, except
  when its last segment is ``*`` (``docs/*`` owns direct children only);
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.

Invalid owner handles are reported but do not disable their rule, and a rule
without owners makes the paths it wins unowned.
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

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _pattern_regex(self.pattern).fullmatch(path.lstrip("/")) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by a later rule
    (listed in ``shadowed_by`` by line number).
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not ``@user``, ``@org/team``, or an email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.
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


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None`` when none match."""
    for rule in reversed(tuple(rules)):
        if rule.matches(path):
            return rule
    return None


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and audit the ``CODEOWNERS`` ``content``."""
    rules = parse_codeowners(content)
    paths = sorted({path.lstrip("/") for path in files})

    winners = {path: effective_rule(rules, path) for path in paths}
    owners_by_file = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)

    dead_rules = []
    for rule in rules:
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, handle)
        for rule in rules
        for handle in rule.owners
        if not is_valid_owner(handle)
    )

    counts = Counter(owner for owners in owners_by_file.values() for owner in set(owners))
    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0

    return CoverageReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    directory_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return re.compile(r"(?!)")
    anchored = pattern.startswith("/") or "/" in body
    if directory_only:
        suffix = "/.*"
    elif body == "*" or body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(prefix + _glob_to_regex(body) + suffix)


def _glob_to_regex(glob: str) -> str:
    out = []
    i = 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return "".join(out)
