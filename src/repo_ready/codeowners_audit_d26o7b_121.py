"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file auditor.

- :func:`parse_codeowners` turns the file text into ordered rules.  Blank lines
  and comments are skipped; a token starting with ``#`` ends the line, so
  ``*.js @js-owner #note`` yields the owner ``@js-owner`` only.  ``\\#`` escapes
  a pattern that begins with ``#``.
- :func:`resolve_owners` applies *last match wins*: the last rule matching a
  path decides its owners.  Rules with invalid owner tokens are skipped.
- :func:`audit_codeowners` reports invalid owner handles, shadowed (dead)
  rules, and unowned tracked paths, plus per-owner file counts and coverage.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` restricts the pattern to directories, and a directory match
  also covers everything beneath it;
- a final ``*`` segment (``docs/*``) matches only direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and ``/**`` span any depth.

A pattern with no owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither a user, a team, nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def usable(self) -> bool:
        """A rule takes part in resolution only if all its owners are valid."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.  A shadowed rule matches
    tracked paths but wins for none of them, so it is dead.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` maps each owner to the number of owned files it wins,
    sorted by owner.  ``coverage_percent`` is the owned share rounded to two
    decimals, and ``100.0`` when there are no tracked paths.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...] = field(default=())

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


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths and paths escaping the repository.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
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
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching usable rule.

    Returns ``()`` when no usable rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(normalize_path, tracked_paths)))

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if rule.invalid_owners
    ]

    owned, unowned = [], []
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
        else:
            unowned.append(path)

    counts: dict[str, int] = {}
    for path in owned:
        for owner in winners[path].owners:
            counts[owner] = counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.usable:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            lines = ", ".join(sorted({str(winners[path].line) for path in matched}))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: dead rule, every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.usable and rule.matches(path):
            return rule
    return None


def _matches(pattern: str, path: str) -> bool:
    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []  # a final "*" matches direct children only
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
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
