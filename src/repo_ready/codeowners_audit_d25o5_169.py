"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_ownership`` resolves a whole file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts and
the coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern with a ``/`` at the start or in the middle is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` segment matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a line containing an invalid owner handle is ignored when
resolving, and a pattern listed without owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?<!\\)#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team`` or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a full-path regular expression."""
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    parts: list[str] = []
    index = 0
    while index < len(body):
        if body.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif body.startswith("**", index):
            parts.append(".*")
            index += 2
        elif body[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif body[index] == "?":
            parts.append("[^/]")
            index += 1
        else:
            parts.append(re.escape(body[index]))
            index += 1
    prefix = "" if anchored else "(?:.*/)?"
    if directory_only:
        suffix = "/.*"
    elif body.endswith("/*") or body == "*":
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + "".join(parts) + suffix)


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _pattern_regex(self.pattern).fullmatch(path.lstrip("/")) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"shadowed"`` when every matching file is claimed by a later
    rule, or ``"no-match"`` when the pattern matches no file at all.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; every collection is sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``text`` into rules, skipping blanks and comments."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def _effective_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; empty when no rule assigns any."""
    rule = _effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_ownership(rules: Sequence[OwnerRule], files: Iterable[str]) -> OwnershipReport:
    """Resolve ownership for ``files`` and summarise coverage and rule health."""
    paths = sorted({path.lstrip("/") for path in files})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    deciding_lines: set[int] = set()
    owner_counts: dict[str, int] = {}
    for path in paths:
        rule = _effective_rule(rules, path)
        owners = rule.owners if rule else ()
        owners_by_path[path] = owners
        if rule:
            deciding_lines.add(rule.line)
        for owner in owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if any(rule.matches(path) for path in paths) else "no-match")
        for rule in rules
        if not rule.invalid_owners and rule.line not in deciding_lines
    )
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0
    return OwnershipReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=tuple((rule.line, owner) for rule in rules for owner in rule.invalid_owners),
        owner_file_counts=dict(sorted(owner_counts.items())),
        coverage_percent=coverage,
    )
