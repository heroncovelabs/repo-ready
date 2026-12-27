"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into :class:`Rule` objects in
  file order.  A ``#`` that starts a token ends the line, so in
  ``*.js @js-owner #comment`` the ``#comment`` is neither an owner nor an error.
- :func:`resolve_owners` applies *last match wins*: the last rule that matches a
  path decides its owners.  A rule with an invalid owner token is skipped when
  resolving (as GitHub does) and is reported by the audit.  A matching rule with
  no owners makes the path unowned.
- :func:`audit_codeowners` resolves every tracked path, reports invalid owner
  handles, dead rules (valid rules that win no tracked path: either they match
  nothing, or every path they match is overridden by a later rule), counts files
  per owner, and computes the owned percentage.

Pattern rules (gitignore-style subset used by GitHub):

- a pattern with no ``/`` other than a trailing one matches at any depth
  (*unanchored*); a pattern with a leading or inner ``/`` is anchored at the
  repository root;
- a trailing ``/`` makes the pattern match directories only, owning everything
  beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only reaches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` matches any number of directories,
  and a trailing ``/**`` matches everything inside.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "Rule",
    "Issue",
    "Audit",
    "parse_codeowners",
    "is_valid_owner",
    "normalize_path",
    "rule_matches",
    "resolve_owners",
    "audit_codeowners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line.  ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def valid(self) -> bool:
        """A rule is usable for resolution only when all its owners are valid."""
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked paths but
    every one is overridden by a later rule) or ``"unmatched"`` (matches no
    tracked path).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class Audit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated tracked paths.
    ``owner_counts`` maps each owner to the number of owned files it owns, sorted
    by owner name.  ``coverage_percent`` is ``owned / total * 100`` rounded to two
    decimals, and ``100.0`` when there are no tracked paths.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total:
            return 100.0
        return round(len(self.owned) * 100 / self.total, 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for empty, absolute or repository-escaping paths.
    """
    if not path or not path.strip():
        raise ValueError("path must not be empty")
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped.  A token starting with ``#`` ends
    the line.  ``\\#`` escapes a pattern that begins with a literal ``#``.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def rule_matches(rule: Rule, path: str) -> bool:
    """Return ``True`` when the rule's pattern owns repository ``path``."""
    return _pattern_matches(rule.pattern, normalize_path(path))


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under last-match-wins.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    winner = _winning_rule(tuple(rules), normalize_path(path))
    return winner.owners if winner else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> Audit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues: list[Issue] = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.valid
    ]

    owned: list[str] = []
    unowned: list[str] = []
    owner_counts: dict[str, int] = {}
    winners: dict[str, Rule] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            for owner in sorted(set(winner.owners)):
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.valid:
            continue
        matched = [path for path in paths if _pattern_matches(rule.pattern, path)]
        if not matched:
            issues.append(Issue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked path"))
        elif all(winners.get(path) is not rule for path in matched):
            lines = ", ".join(str(n) for n in sorted({winners[p].line for p in matched}))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return Audit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=dict(sorted(owner_counts.items())),
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.valid and _pattern_matches(rule.pattern, path):
            return rule
    return None


def _pattern_matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    dirs = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = dirs
    else:
        candidates = [] if body == "*" or body.endswith("/*") else dirs
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        at_segment_start = i == 0 or body[i - 1] == "/"
        if body.startswith("**/", i) and at_segment_start:
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
            out.append(".*")
            i += 2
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
    return re.compile("".join(out))
