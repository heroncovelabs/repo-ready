"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a repository.

``parse_codeowners`` turns file content into ordered :class:`OwnerRule` entries,
``effective_rule`` applies GitHub's *last match wins* precedence to one path,
and ``audit_codeowners`` resolves a whole file list, reporting unowned paths,
dead (shadowed or unmatched) rules, invalid owner handles, per-owner file
counts and the coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a line holding an invalid owner handle is skipped when resolving,
and a pattern listed without owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|(?<=\s))(?<!\\)#.*$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def _translate_glob(glob: str) -> str:
    """Translate a CODEOWNERS glob (without anchoring slashes) to a regex body."""
    parts: list[str] = []
    i = 0
    while i < len(glob):
        if glob.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            parts.append(".*")
            i += 2
        elif glob[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(glob[i]))
            i += 1
    return "".join(parts)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS pattern into a regex matching repository paths."""
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    prefix = "^" if anchored else "^(?:.*/)?"
    if directory_only:
        suffix = "/.*$"
    elif body == "*" or body.endswith("/*") or body.endswith("**"):
        suffix = "$"
    else:
        suffix = "(?:/.*)?$"
    return re.compile(prefix + _translate_glob(body) + suffix)


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @cached_property
    def regex(self) -> re.Pattern[str]:
        return compile_pattern(self.pattern)

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return bool(self.regex.match(path.lstrip("/")))


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any audited file.

    ``reason`` is ``"shadowed"`` when the rule matches files but a later rule
    always overrides it, or ``"unmatched"`` when it matches no file at all.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`; all collections are sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(content: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``content`` into rules, in file order.

    Blank lines and ``#`` comments (whole-line or trailing) are ignored; an
    escaped ``\\#`` is kept as a literal ``#`` in the pattern.
    """
    rules: list[OwnerRule] = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def _effective_index(rules: Sequence[OwnerRule], path: str) -> int | None:
    for index in range(len(rules) - 1, -1, -1):
        rule = rules[index]
        if not rule.invalid_owners and rule.matches(path):
            return index
    return None


def effective_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    index = _effective_index(rules, path)
    return None if index is None else rules[index]


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; empty when the path is unowned."""
    rule = effective_rule(rules, path)
    return () if rule is None else rule.owners


def audit_codeowners(rules: Sequence[OwnerRule], files: Iterable[str]) -> AuditReport:
    """Resolve ownership of ``files`` and report coverage problems.

    Rules with invalid owner handles are reported in ``invalid_owners`` and,
    since GitHub ignores them, excluded from resolution and dead-rule analysis.
    Coverage of an empty file list is ``100.0``.
    """
    paths = sorted({path.lstrip("/") for path in files})
    owners_by_file: dict[str, tuple[str, ...]] = {}
    decisive: set[int] = set()
    for path in paths:
        index = _effective_index(rules, path)
        if index is None:
            owners_by_file[path] = ()
        else:
            decisive.add(index)
            owners_by_file[path] = rules[index].owners

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if any(rule.matches(p) for p in paths) else "unmatched")
        for index, rule in enumerate(rules)
        if index not in decisive and not rule.invalid_owners
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    counts: dict[str, int] = {}
    for owners in owners_by_file.values():
        for owner in dict.fromkeys(owners):
            counts[owner] = counts.get(owner, 0) + 1
    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0

    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
