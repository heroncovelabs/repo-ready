"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies *last match wins* precedence to one path, and
``audit_coverage`` resolves a whole repository file list, reporting unowned
paths, dead rules, invalid owner handles, per-owner file counts, and the
coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a line with an invalid owner handle is skipped when resolving,
and a rule with no owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_INLINE_COMMENT_RE = re.compile(r"\s#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a valid handle or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return _compile(self.pattern).match(normalize_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective match for no file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    win for all of them, and ``"unmatched"`` when it matches no file at all.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``assignments`` maps every de-duplicated path (sorted) to its effective
    owners; ``owner_counts`` maps each owner (sorted) to the number of files it
    owns; ``coverage_percent`` is the owned share rounded to two decimals, and
    ``100.0`` for an empty file list.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[tuple[OwnerRule, str], ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text, skipping blank lines and comments."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        line = _INLINE_COMMENT_RE.sub("", raw).strip()
        if not line or line.startswith("#"):
            continue
        pattern, *owners = line.split()
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(owners)))
    return tuple(rules)


def resolve_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (empty when unowned)."""
    rule = resolve_rule(rules, path)
    return rule.owners if rule else ()


def audit_coverage(rules: Iterable[OwnerRule], files: Iterable[str]) -> CoverageReport:
    """Resolve ownership for ``files`` and report coverage problems."""
    rules = tuple(rules)
    paths = sorted({normalize_path(path) for path in files})
    active = [rule for rule in rules if not rule.invalid_owners]

    assignments: dict[str, tuple[str, ...]] = {}
    winners: set[OwnerRule] = set()
    matched: set[OwnerRule] = set()
    counts: dict[str, int] = {}
    for path in paths:
        hits = [rule for rule in active if rule.matches(path)]
        matched.update(hits)
        owners = hits[-1].owners if hits else ()
        if hits:
            winners.add(hits[-1])
        assignments[path] = owners
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if rule in matched else "unmatched")
        for rule in active
        if rule not in winners
    )
    invalid = tuple((rule, owner) for rule in rules for owner in rule.invalid_owners)
    unowned = tuple(path for path, owners in assignments.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


@lru_cache(maxsize=None)
def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    if body.startswith("**/"):
        body, anchored = body[3:], False

    regex = _translate(body)
    prefix = "^" if anchored else "^(?:.*/)?"
    if dir_only:
        suffix = "/.*$"
    elif "/" in body and body.endswith("/*"):
        suffix = "$"
    else:
        suffix = "(?:/.*)?$"
    return re.compile(prefix + regex + suffix)


def _translate(body: str) -> str:
    parts = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            parts.append(".*")
            i += 2
        elif body[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif body[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(body[i]))
            i += 1
    return "".join(parts)
