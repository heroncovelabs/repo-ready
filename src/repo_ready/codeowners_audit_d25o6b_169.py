"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``effective_rule`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_ownership`` resolves a whole file list into a
:class:`CoverageReport` with unowned paths, dead rules, invalid owner handles,
per-owner file counts, and a coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern with a ``/`` anywhere but the end is anchored at the repository
  root; otherwise it matches at any depth;
- a pattern naming a directory also matches everything beneath it, and a
  trailing ``/`` restricts it to directories;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.

Only valid owner handles (``@user``, ``@org/team``, or an email) count as
owners; a path whose winning rule lists none is unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|(?<=\s))#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _glob_to_regex(glob: str) -> str:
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
    """Compile a CODEOWNERS ``pattern`` into a regex over repository paths."""
    dir_only = pattern.endswith("/")
    anchored = "/" in pattern.rstrip("/")
    body = pattern.strip("/")
    if dir_only:
        suffix = "/.+"
    elif anchored and body.rsplit("/", 1)[-1] == "*":
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    prefix = "^" if anchored else "^(?:.*/)?"
    return re.compile(prefix + _glob_to_regex(body) + suffix + "$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return compile_pattern(self.pattern).match(path.lstrip("/")) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"shadowed"`` when every path it matches is claimed by a
    later rule (listed in ``shadowed_by``), or ``"unmatched"`` when it matches
    no path at all.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a valid handle."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_ownership`; every collection is sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse CODEOWNERS ``text`` into rules, skipping blanks and comments."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if tokens:
            rules.append(OwnerRule(line=number, pattern=tokens[0], owners=tuple(tokens[1:])))
    return tuple(rules)


def effective_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None`` when none does."""
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def audit_ownership(rules: Sequence[OwnerRule], files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and report coverage gaps and rule problems."""
    paths = sorted({path.lstrip("/") for path in files})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    unowned: list[str] = []
    winners: set[int] = set()
    counts: Counter[str] = Counter()
    for path in paths:
        rule = effective_rule(rules, path)
        owners = rule.valid_owners if rule else ()
        if rule:
            winners.add(rule.line)
        owners_by_path[path] = owners
        if owners:
            counts.update(owners)
        else:
            unowned.append(path)

    dead: list[DeadRule] = []
    for index, rule in enumerate(rules):
        if rule.line in winners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule=rule, reason="unmatched"))
            continue
        shadowing = {effective_rule(rules[index + 1 :], path).line for path in matched}
        dead.append(DeadRule(rule=rule, reason="shadowed", shadowed_by=tuple(sorted(shadowing))))

    invalid = tuple(
        InvalidOwner(line=rule.line, owner=owner)
        for rule in rules
        for owner in rule.invalid_owners
    )
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=tuple(unowned),
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        coverage_percent=coverage,
    )
