"""CODEOWNERS parser, path matcher, and ownership coverage auditor.

``parse_codeowners`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_codeowners`` resolves a whole file list to report
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories;
- ``*`` and ``?`` never cross ``/``, so ``docs/*`` only owns direct children;
- ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is skipped when resolving,
and a rule without owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9])*")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.fullmatch(handle) or _TEAM_RE.fullmatch(handle):
        return len(handle.split("/")[0]) - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.fullmatch(handle))


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    return _compile(pattern).fullmatch(path) is not None


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    win for all of them (their lines are in ``shadowed_by``), or
    ``"unmatched"`` when it matches no file at all.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CodeownersReport:
    """Result of :func:`audit_codeowners`.

    ``assignments`` maps every audited path (sorted) to its effective owners;
    ``owner_counts`` maps each owner (sorted) to the number of files it owns.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Percentage of files with an owner, rounded to two decimals."""
        if not self.assignments:
            return 100.0
        owned = len(self.assignments) - len(self.unowned)
        return round(100 * owned / len(self.assignments), 2)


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


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _effective_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, files: Iterable[str]) -> CodeownersReport:
    """Resolve every path in ``files`` against ``CODEOWNERS`` text and audit it."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _effective_rule(rules, path) for path in paths}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)
    counts = Counter(owner for owners in assignments.values() for owner in owners)

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners or any(winner is rule for winner in winners.values()):
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched:
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))
        else:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))

    return CodeownersReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
    )


def _effective_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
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
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            out.append(".*")
            i += 2
        else:
            out.append({"*": "[^/]*", "?": "[^/]"}.get(body[i], re.escape(body[i])))
            i += 1

    if dir_only:
        out.append("/.*")
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
