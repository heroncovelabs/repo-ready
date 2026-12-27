"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` reads the file into ordered :class:`CodeownersRule`
  entries.  Blank lines and comment lines are skipped.  A ``#`` token after the
  pattern starts an inline comment: it and everything after it are ignored, so
  it contributes neither a valid nor an invalid owner.  ``\\#`` escapes a
  pattern that starts with ``#``.
- :func:`resolve_owners` applies *last match wins* precedence.
- :func:`audit_codeowners` resolves every tracked path, reports unowned paths,
  shadowed (dead) rules, and invalid owner handles, and computes deterministic
  per-owner file counts and the coverage percentage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern without a ``/`` other than a trailing one matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` restricts the pattern to directories (and so everything
  beneath them);
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

A rule whose owner list contains an invalid handle is skipped when resolving
paths (it neither owns nor overrides anything) and is reported as an
``invalid-owner`` issue.  A valid rule with no owners makes matching paths
unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def _normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither a user, a team, nor an email address."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def usable(self) -> bool:
        """``True`` when the rule takes part in resolution (no invalid owners)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return _pattern_matches(self.pattern, _normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` is a sorted tuple of ``(owner, files)``: every owned file
    counts once for each owner of its winning rule.  ``coverage`` is the exact
    share of owned files (``1`` when there are no tracked files).
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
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
        """Coverage as a percentage rounded to two decimals."""
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked file is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Owner tokens are kept verbatim so invalid ones can be reported.  An inline
    ``#`` token ends the rule's owner list; nothing after it is parsed.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: the remainder of the line is ignored
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching usable rule.

    Returns ``()`` when no usable rule matches or the winning rule has no
    owners.
    """
    rule = _winning_rule(tuple(rules), _normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize_path(p) for p in tracked_paths})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.usable
    ]

    owned: list[str] = []
    unowned: list[str] = []
    winners: dict[str, CodeownersRule] = {}
    counts: dict[str, int] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is None:
            unowned.append(path)
            continue
        winners[path] = rule
        if not rule.owners:
            unowned.append(path)
            continue
        owned.append(path)
        for owner in set(rule.owners):
            counts[owner] = counts.get(owner, 0) + 1

    # A usable rule that matches tracked files but never wins for any of them
    # is dead: every match is overridden by a later rule.
    for rule in rules:
        if not rule.usable:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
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


def _pattern_matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _glob_to_regex(body, anchored)

    parts = path.split("/")
    # Proper ancestor directories, e.g. "a" and "a/b" for "a/b/c.txt".
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []  # a final "*" only matches direct children
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _glob_to_regex(body: str, anchored: bool) -> re.Pattern[str]:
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
