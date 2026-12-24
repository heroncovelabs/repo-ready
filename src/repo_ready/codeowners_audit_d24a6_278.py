"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries; ``effective_owners`` applies GitHub's *last match wins* precedence to
one repository path; ``audit_coverage`` resolves a whole file list and reports
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern with no ``/`` except a trailing one matches at any depth; any
  other pattern (including a leading ``/``) is anchored at the repository root;
- a trailing ``/`` matches directories only, i.e. every file beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` as a whole segment spans any number
  of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule without owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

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

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never decides ownership of any file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is won by a later rule; for the
    latter ``shadowed_by`` lists the winning rules' line numbers.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``assignments`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_counts`` maps each owner,
    sorted by handle, to the number of files it owns.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_rules: tuple[OwnerRule, ...]
    owner_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, as a percentage rounded to 2 places.

        An empty file list is fully covered (``100.0``).
        """
        total = len(self.assignments)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.  Owner handles
    are kept verbatim so invalid ones can be reported.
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


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``paths`` and report coverage gaps and rule problems."""
    rules = parse_rules(content)
    files = sorted({_normalize(path) for path in paths})

    winners = {path: _winning_rule(rules, path) for path in files}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)

    counts: dict[str, int] = {}
    for owners in assignments.values():
        for owner in dict.fromkeys(owners):
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            lines = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", lines))

    return CoverageReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_rules=tuple(rule for rule in rules if rule.invalid_owners),
        owner_counts=dict(sorted(counts.items())),
    )


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when ``CODEOWNERS`` ``pattern`` matches file ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.strip("/")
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


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _normalize(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    segments = body.split("/")
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            out.append(".*" if last else "(?:.*/)?")
            continue
        out.extend(
            "[^/]*" if char == "*" else "[^/]" if char == "?" else re.escape(char)
            for char in segment
        )
        if not last:
            out.append("/")
    return re.compile("".join(out))
