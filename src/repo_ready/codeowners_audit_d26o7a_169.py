"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

Public API:

- :func:`parse_codeowners` turns CODEOWNERS text into ordered
  :class:`CodeownersRule` entries.
- :func:`pattern_matches` decides whether a rule pattern covers a path.
- :func:`resolve_owners` applies *last match wins* to one path.
- :func:`audit_codeowners` resolves a whole file list and reports unowned
  paths, shadowed (dead) rules, invalid owner handles, per-owner file counts
  and the coverage percentage.

Syntax follows GitHub's CODEOWNERS rules:

- blank lines and lines starting with ``#`` are comments; a ``#`` token after
  the pattern starts an inline comment (``*.js @js-owner #note``), and
  ``\\#`` escapes a pattern that really starts with ``#``;
- a pattern without a ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored to the repository root (leading ``/`` optional);
- a pattern also covers everything beneath a matching directory, except that
  a final ``*`` segment (``docs/*``) matches direct children only;
- a trailing ``/`` makes the pattern match directories only;
- ``*`` and ``?`` never cross ``/``; ``[...]`` is a character class;
  ``**/`` and ``/**/`` span any number of directories and a trailing ``/**``
  matches everything inside;
- a rule with no owners makes the paths it matches unowned;
- a rule with an invalid owner handle is ignored when resolving owners and is
  reported as ``invalid-owner``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "AuditIssue",
    "CodeownersAudit",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
]

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...] = ()

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if is_valid_owner(o))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def is_valid(self) -> bool:
        """A rule is usable for resolution only when all its owners are valid."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class AuditIssue:
    """A finding; ``kind`` is ``"invalid-owner"`` or ``"shadowed"``."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owners`` maps each tracked path (sorted) to its effective owners (an
    empty tuple when unowned).  ``owner_counts`` maps each valid owner, sorted
    by handle, to the number of tracked files it owns.  ``coverage_percent``
    is ``owned * 100 / total`` rounded to two decimals (``100.0`` when there
    are no tracked paths).
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[AuditIssue, ...]
    owners: dict[str, tuple[str, ...]] = field(default_factory=dict)
    owner_counts: dict[str, int] = field(default_factory=dict)
    unowned: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def owned_count(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total:
            return 100.0
        return round(self.owned_count * 100 / self.total, 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without ``./``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Owner tokens are kept verbatim so invalid ones can be reported.
    """
    rules: list[CodeownersRule] = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: nothing after it is an owner
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    path = normalize_path(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/") if dir_only else body
    anchored = "/" in body
    body = body.lstrip("/")
    if not body or not path:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if regex.fullmatch(path) and not dir_only:
        return True
    if body.split("/")[-1] == "*" and not dir_only:
        return False  # "docs/*" covers direct children only
    return any(regex.fullmatch(ancestor) for ancestor in ancestors)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    winner = _winning_rule(tuple(rules), path)
    return winner.owners if winner else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit CODEOWNERS text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths} - {""})

    issues = [
        AuditIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owners: dict[str, tuple[str, ...]] = {}
    winners: dict[str, CodeownersRule | None] = {}
    unowned: list[str] = []
    counts: dict[str, int] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        winners[path] = winner
        owners[path] = winner.owners if winner else ()
        if not owners[path]:
            unowned.append(path)
        for owner in owners[path]:
            counts[owner] = counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [p for p in paths if rule.matches(p)]
        if matched and all(winners[p] is not rule for p in matched):
            overriding = sorted({winners[p].line for p in matched if winners[p]})
            lines = ", ".join(map(str, overriding))
            issues.append(
                AuditIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owners=owners,
        owner_counts={k: counts[k] for k in sorted(counts)},
        unowned=tuple(unowned),
    )


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    path = normalize_path(path)
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out: list[str] = [] if anchored else ["(?:.*/)?"]
    i = 0
    n = len(body)
    while i < n:
        c = body[i]
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body == "**":
            out.append(".*")
            i += 2
        elif body.startswith("/**", i) and i + 3 == n:
            out.append("/.*")
            i += 3
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[" and (close := body.find("]", i + 2)) != -1:
            cls = body[i + 1 : close]
            if cls.startswith("!"):
                cls = "^" + cls[1:]
            out.append("[" + cls.replace("\\", "\\\\") + "]")
            i = close + 1
        elif c == "\\" and i + 1 < n:
            out.append(re.escape(body[i + 1]))
            i += 2
        else:
            out.append(re.escape(c))
            i += 1
    return re.compile("".join(out))
