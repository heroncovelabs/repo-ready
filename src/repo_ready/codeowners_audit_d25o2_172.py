"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``effective_rule`` applies *last match wins* precedence to a single
path, and ``audit_codeowners`` resolves a whole file list into a
:class:`CodeownersAudit` with unowned paths, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage.

Pattern semantics follow the subset of gitignore syntax GitHub supports:

- ``#`` starts a comment (full line or after the owners); ``\\#`` escapes a
  pattern that starts with ``#``;
- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

Rules containing an invalid owner handle are reported and, as on GitHub,
ignored when resolving owners.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS pattern into a regex over repository paths."""
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body

    parts: list[str] = []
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

    prefix = "" if anchored else "(?:.*/)?"
    if directory_only:
        suffix = "/.*"
    elif body.endswith("/*") or body == "*":
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + "".join(parts) + suffix)


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not valid handles."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return _pattern_regex(self.pattern).fullmatch(_normalize(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective rule for any audited path.

    ``reason`` is ``"shadowed"`` when it matches paths that later rules
    override, or ``"unmatched"`` when it matches no path at all.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`; all collections are sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``text`` into rules in file order."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(owners)))
    return rules


def effective_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; empty when unowned."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(rules: Sequence[OwnerRule], paths: Iterable[str]) -> CodeownersAudit:
    """Resolve ownership for ``paths`` and report coverage problems."""
    files = sorted({_normalize(path) for path in paths})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    winners: set[int] = set()
    matched: set[int] = set()
    counts: dict[str, int] = {}

    for path in files:
        rule = effective_rule(rules, path)
        owners = rule.owners if rule else ()
        owners_by_path[path] = owners
        if rule is not None:
            winners.add(rule.line)
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1
        matched.update(r.line for r in rules if r.matches(path))

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if rule.line in matched else "unmatched")
        for rule in rules
        if rule.line not in winners and not rule.invalid_owners
    )
    invalid = tuple((rule.line, owner) for rule in rules for owner in rule.invalid_owners)
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    owned = len(files) - len(unowned)
    coverage = round(100.0 * owned / len(files), 2) if files else 100.0

    return CodeownersAudit(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
