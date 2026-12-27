"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file text into ordered :class:`Rule`
  objects.  ``#`` starts a comment: a line whose first token starts with ``#``
  is skipped, and a token starting with ``#`` after the pattern ends the line,
  so ``*.js @js-owner #note`` yields the single owner ``@js-owner``.  ``\\#``
  escapes a pattern that starts with ``#``.
- :func:`resolve_owners` applies *last match wins*.  A rule with an invalid
  owner token is skipped entirely (as GitHub does).  A matching rule with no
  owners makes the path unowned.
- :func:`audit_codeowners` resolves owners for a list of tracked files and
  reports invalid owner handles and dead rules (rules that never decide the
  owner of any tracked file, either because they match nothing or because
  every match is overridden by a later rule).

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with a ``/`` before its end (or a leading ``/``) is anchored at the
  repository root; otherwise it matches at any depth;
- a pattern also covers everything beneath a matching directory, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- a trailing ``/`` restricts the pattern to directories (their contents);
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories,
  and a trailing ``/**`` matches everything beneath.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "AuditIssue",
    "CodeownersAudit",
    "Rule",
    "audit_codeowners",
    "is_valid_owner",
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
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """A rule with no invalid owner tokens takes part in resolution."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return _pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class AuditIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"dead"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated tracked files.
    ``owner_counts`` maps each owner to the number of owned files it covers,
    sorted by owner.  ``coverage`` is the exact owned fraction (``1`` when there
    are no files).
    """

    rules: tuple[Rule, ...]
    issues: tuple[AuditIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned), self.total)

    @property
    def coverage_percent(self) -> float:
        """Owned share of tracked files as a percentage rounded to 2 places."""
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_LOGIN_LENGTH
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_LOGIN_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: nothing after it is an owner
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    winner = _winning_rule(tuple(rules), _normalize(path))
    return winner.owners if winner else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize(path) for path in tracked_paths})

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
    winners: dict[str, Rule] = {}
    counts: dict[str, int] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            for owner in winner.owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not any(winners.get(path) is rule for path in matched):
            if matched:
                lines = ", ".join(map(str, sorted({winners[p].line for p in matched})))
                reason = f"every matching path is overridden by line(s) {lines}"
            else:
                reason = "matches no tracked path"
            issues.append(AuditIssue(rule.line, "dead", f"{rule.pattern}: {reason}"))

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
    )


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def _pattern_matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.strip("/")
    body = body.strip("/")
    if not body:
        return False

    regex = _compile(body, anchored)
    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if body.endswith("/*"):
        # ``docs/*`` covers direct children only, not whole sub-directories.
        ancestors = []
    if dir_only:
        candidates = ancestors
    else:
        candidates = ancestors + [path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    if body == "**":
        out.append(".*")
        return re.compile("".join(out))
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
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
