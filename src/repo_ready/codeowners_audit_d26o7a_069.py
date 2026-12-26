"""GitHub ``CODEOWNERS`` parser, path matcher and unowned-file coverage auditor.

Standard library only.  The entry points are:

- :func:`parse_codeowners` - text -> ordered :class:`Rule` tuple (C1);
- :func:`resolve_owners` - effective owners of one path, last match wins (C1, C2);
- :func:`audit_codeowners` - resolves a whole file list and reports unowned
  paths, dead rules and invalid owner handles, with per-owner file counts and
  coverage (C2, C3).

Syntax
------
- Blank lines and lines whose first token starts with ``#`` are comments.
- An owner token starting with ``#`` (or a ``#`` glued to the end of an owner
  token) starts an inline comment: ``*.js @js-owner #note`` has the single
  owner ``@js-owner``; ``*.md #note @team`` has no owners at all.
- ``\\#name`` escapes a pattern that starts with ``#``.
- A pattern with no owners makes the paths it wins unowned.

Matching
--------
- A pattern without a ``/`` (other than a trailing one) matches at any depth
  (``*.js``, ``docs/``); otherwise it is anchored at the repository root
  (``/build``, ``src/app.py``).
- A trailing ``/`` makes the pattern directory-only: it owns everything beneath
  the directory, not a file of the same name.
- A pattern that names a directory also owns everything beneath it, except
  that a final ``*`` segment (``docs/*``) only matches direct children.
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
  and a trailing ``/**`` matches everything beneath.

Precedence: the last rule in the file that matches a path wins.  Rules with an
invalid owner token are ignored when resolving (they are reported instead).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from posixpath import normpath

__all__ = [
    "AuditIssue",
    "CoverageReport",
    "Rule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/([A-Za-z0-9][A-Za-z0-9_.-]*)$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_LOGIN_LENGTH = 39


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def usable(self) -> bool:
        """``True`` when the rule takes part in resolution (no invalid owner)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return _pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class AuditIssue:
    """A finding of :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` (rule has a malformed owner token),
    ``"shadowed"`` (rule matches tracked paths but later rules override it for
    all of them, so it is dead) or ``"unmatched"`` (rule matches no tracked path).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated tracked paths.
    ``effective`` maps every owned path to its sorted owners.
    ``owner_counts`` is a sorted tuple of ``(owner, file_count)``; a file with
    several owners counts once for each of them.
    ``coverage_percent`` is ``100 * len(owned) / total`` rounded to two decimals
    (``100.0`` when there are no tracked paths).
    """

    rules: tuple[Rule, ...]
    issues: tuple[AuditIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    effective: dict[str, tuple[str, ...]] = field(default_factory=dict)
    owner_counts: tuple[tuple[str, int], ...] = ()

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total:
            return 100.0
        return round(100.0 * len(self.owned) / self.total, 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_LOGIN_LENGTH
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_LOGIN_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a clean repository-relative POSIX path.

    Raises ``ValueError`` for empty, absolute or repository-escaping paths.
    """
    text = path.replace("\\", "/")
    if not text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    clean = normpath(text)
    if clean == "." or clean == ".." or clean.startswith("../"):
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return clean


def _split_owner(token: str) -> str:
    """Return the owner part of an owner token, cutting an inline ``#`` comment."""
    return token.split("#", 1)[0]


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: the remainder of the line is not owners
            owner = _split_owner(token)
            if owner:
                owners.append(owner)
            if owner != token:
                break  # the '#' was glued to this owner; the rest is comment
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (last matching usable rule wins).

    Returns ``()`` when no usable rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository's tracked file list."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues = [
        AuditIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if rule.invalid_owners
    ]

    owned: list[str] = []
    unowned: list[str] = []
    effective: dict[str, tuple[str, ...]] = {}
    winners: dict[str, Rule] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            effective[path] = tuple(sorted(set(rule.owners)))
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.usable:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                AuditIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked path")
            )
        elif all(winners.get(path) is not rule for path in matched):
            overriding = ", ".join(map(str, sorted({winners[p].line for p in matched})))
            issues.append(
                AuditIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {overriding}",
                )
            )

    counts: dict[str, int] = {}
    for path in owned:
        for owner in effective[path]:
            counts[owner] = counts.get(owner, 0) + 1

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    return CoverageReport(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        effective=effective,
        owner_counts=tuple(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.usable and rule.matches(path):
            return rule
    return None


def _pattern_matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return False
    anchored = "/" in pattern.rstrip("/")
    regex = _compile(body, anchored)

    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if body.rsplit("/", 1)[-1] == "*":
        ancestors = []  # 'docs/*' owns direct children only, not what is beneath them
    if dir_only:
        return any(regex.fullmatch(d) for d in ancestors)
    return any(regex.fullmatch(c) for c in [*ancestors, path])


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and i > 0 and body[i - 1] == "/":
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
    return re.compile("".join(out))
