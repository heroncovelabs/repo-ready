"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file text into ordered :class:`Rule` entries,
``effective_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_codeowners`` resolves a whole repository file list into an
:class:`AuditReport` with unowned paths, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- ``#`` starts a comment, either on its own line or after whitespace; ``\\#``
  at the start of a pattern is a literal ``#``;
- a pattern with a ``/`` anywhere except at its end is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory, i.e. everything beneath it, and a
  pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; a leading ``**/``, an inner ``/**/`` and a
  trailing ``/**`` span any number of directories.

As on GitHub, a line containing an invalid owner handle is skipped when
resolving owners, and a pattern with no owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_INLINE_COMMENT_RE = re.compile(r"\s#.*$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @cached_property
    def _regex(self) -> re.Pattern[str]:
        return compile_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return self._regex.match(normalize_path(path)) is not None


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file in the audited list.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by later rules, whose
    line numbers are listed in ``shadowed_by``.
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class AuditReport:
    """Deterministic result of :func:`audit_codeowners`."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(text: str) -> list[Rule]:
    """Parse ``CODEOWNERS`` text into rules in file order, skipping comments and blanks."""
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pattern, *owners = _INLINE_COMMENT_RE.sub("", line).split()
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(Rule(line=number, pattern=pattern, owners=tuple(owners)))
    return rules


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a ``CODEOWNERS`` pattern into a regex matching whole paths."""
    anchored = "/" in pattern.rstrip("/")
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")

    if body.endswith("/**"):
        body, suffix = body[:-3], "/.*"
    elif directory_only:
        suffix = "/.*"
    elif body == "*" or body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"

    if body.startswith("**/"):
        body, prefix = body[3:], "(?:.*/)?"
    else:
        prefix = "" if anchored else "(?:.*/)?"

    parts = []
    for index, segment in enumerate(body.split("/")):
        if index:
            parts.append("/")
        if segment == "**":
            parts.append(".*")
            continue
        for char in segment:
            if char == "*":
                parts.append("[^/]*")
            elif char == "?":
                parts.append("[^/]")
            else:
                parts.append(re.escape(char))
    translated = "".join(parts).replace("/.*/", "/(?:.*/)?")
    return re.compile(f"^{prefix}{translated}{suffix}$")


def _effective_rule(rules: list[Rule], path: str) -> Rule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def effective_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(rules: list[Rule], files: Iterable[str]) -> AuditReport:
    """Resolve owners for ``files`` and report coverage gaps and rule problems.

    Files are normalized, de-duplicated and sorted so the report is stable
    regardless of input order. Coverage of an empty file list is 100%.
    """
    paths = sorted({normalize_path(path) for path in files})
    deciding = {path: _effective_rule(rules, path) for path in paths}

    owners_by_file = {path: rule.owners if rule else () for path, rule in deciding.items()}
    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)

    counts: dict[str, int] = {}
    for owners in owners_by_file.values():
        for owner in dict.fromkeys(owners):
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(deciding[path] is not rule for path in matched):
            winners = sorted({deciding[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(winners)))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0

    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
