"""Parse CODEOWNERS files and audit file ownership coverage.

``parse_codeowners`` returns ordered :class:`Rule` entries.  ``effective_owners``
applies last-match-wins precedence to one path.  ``audit_files`` resolves a
repository file list and reports unowned paths, dead or shadowed rules, invalid
owner handles, per-owner file counts and the coverage percentage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with a ``/`` before its end is anchored at the repository root;
  otherwise it matches at any depth;
- a trailing ``/`` restricts the pattern to directories (everything beneath);
- a pattern naming a directory also owns everything beneath it, except a final
  ``*`` segment (``docs/*``) which only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

Lines whose owners include an invalid handle are skipped when resolving, as
GitHub does, and are reported as ``invalid-owner`` issues.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for a ``@user``, ``@org/team`` or email owner."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _pattern_to_regex(pattern: str) -> re.Pattern[str]:
    anchored = "/" in pattern.rstrip("/")
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        raise ValueError("empty CODEOWNERS pattern")
    out: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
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
    core = "".join(out)
    # A trailing single "*" only matches direct children of a directory.
    children_only = body.endswith("*") and not body.endswith("**")
    if dir_only:
        tail = "/.*"
    else:
        tail = "" if children_only else "(?:/.*)?"
    prefix = "^" if anchored else "^(?:.*/)?"
    return re.compile(prefix + core + tail + "$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str] = field(compare=False, repr=False)

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return self.regex.match(path.lstrip("/")) is not None


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_files`; ``kind`` is ``invalid-owner``,
    ``dead`` (matches no file) or ``shadowed`` (every file it matches is
    overridden by a later rule)."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    owner_counts: dict[str, int]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    issues: tuple[Issue, ...]
    coverage_percent: float


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text into rules in file order (comments/blank skipped)."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pattern, *owners = line.split()
        rules.append(
            Rule(number, pattern, tuple(owners), _pattern_to_regex(pattern))
        )
    return rules


def effective_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of the last valid rule matching ``path`` (``()`` if none).

    Rules with an invalid owner are skipped.  A last matching rule with no
    owners makes the path unowned, so ``()`` is returned for it too.
    """
    winner: Rule | None = None
    for rule in rules:
        if rule.invalid_owners:
            continue
        if rule.matches(path):
            winner = rule
    if winner is None:
        return ()
    return winner.owners


def audit_files(text: str, files: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS ``text`` against a repository file list."""
    rules = parse_codeowners(text)
    paths = sorted({f.lstrip("/") for f in files if f.strip("/")})

    issues: list[Issue] = []
    for rule in rules:
        if rule.invalid_owners:
            issues.append(
                Issue(rule.line, "invalid-owner",
                      f"invalid owner(s): {', '.join(rule.invalid_owners)}")
            )
    for index, rule in enumerate(rules):
        later = rules[index + 1:]
        matched = [p for p in paths if rule.matches(p)]
        if not matched:
            issues.append(Issue(rule.line, "dead", f"pattern '{rule.pattern}' matches no files"))
        elif all(any(l.matches(p) for l in later) for p in matched):
            issues.append(
                Issue(rule.line, "shadowed", f"pattern '{rule.pattern}' is overridden by later rules")
            )

    owner_counts: dict[str, int] = {}
    owned: list[str] = []
    unowned: list[str] = []
    for path in paths:
        owners = effective_owners(rules, path)
        if not owners:
            unowned.append(path)
            continue
        owned.append(path)
        for owner in owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    total = len(paths)
    coverage = round(100.0 * len(owned) / total, 2) if total else 100.0
    return AuditReport(
        owner_counts=dict(sorted(owner_counts.items())),
        owned=tuple(owned),
        unowned=tuple(unowned),
        issues=tuple(issues),
        coverage_percent=coverage,
    )
