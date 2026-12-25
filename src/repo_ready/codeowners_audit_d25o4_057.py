"""Parse ``CODEOWNERS`` rules, match repository paths, and audit coverage.

The module is a self-contained CODEOWNERS engine:

* :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`CodeownersRule` entries (comments, blank lines, directory prefixes,
  glob wildcards and trailing comments are handled);
* :func:`match_rule` / :func:`resolve_owners` apply GitHub's *last match wins*
  precedence to a repository-relative path;
* :func:`audit_codeowners` resolves owners for a whole file list and reports
  unowned paths, shadowed (dead) rules, invalid owner handles, deterministic
  per-owner file counts and the coverage percentage.

Pattern semantics (the gitignore-style subset GitHub supports):

- a pattern without a ``/`` (other than a trailing one) is *unanchored* and
  matches at any depth, otherwise it is *anchored* at the repository root;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories;
- ``#`` starts a comment, ``\\#`` escapes a pattern that starts with ``#``.

As on GitHub, a line with an invalid owner handle is skipped entirely when
resolving, and a pattern with no owners makes matching paths unowned.

Only the Python standard library is used and every result is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from .models import repo_path

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "OwnerCount",
    "audit_codeowners",
    "is_valid_owner",
    "match_rule",
    "parse_codeowners",
    "resolve_owners",
    "resolve_owners_for_paths",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")

INVALID_OWNER = "invalid-owner"
SHADOWED = "shadowed"
UNOWNED = "unowned"


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def valid(self) -> bool:
        """Return ``True`` when every owner token is a valid handle."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return _matches(self.pattern, repo_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` or ``"unowned"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class OwnerCount:
    """Number of owned files attributed to one owner handle."""

    owner: str
    files: int


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated tracked paths (both
    sorted).  ``owner_counts`` lists every owner that owns at least one file,
    sorted by owner handle.  ``coverage`` is ``len(owned) / total`` as an exact
    fraction, and ``1`` when there are no tracked paths.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[OwnerCount, ...] = ()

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
        """Return the coverage as a percentage rounded to two decimals."""
        return round(float(self.coverage) * 100, 2)

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if not isinstance(token, str):
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.  Owner tokens
    are kept verbatim so invalid ones can be reported by the audit.

    Raises ``ValueError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise ValueError("content must be a string")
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
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule with a valid owner set that matches ``path``.

    Returns ``None`` when no valid rule matches.  Raises ``ValueError`` for a
    path that is absolute or escapes the repository.
    """
    return _winning_rule(tuple(rules), repo_path(path))


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no
    owners.
    """
    rule = match_rule(rules, path)
    return rule.owners if rule else ()


def resolve_owners_for_paths(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return the effective owners of every path in ``paths``.

    The result maps each de-duplicated, normalized repository path to the
    owners of its winning rule (``()`` when unowned).  Raises ``ValueError``
    for a path that is absolute or escapes the repository.
    """
    parsed = tuple(rules)
    return {
        path: resolve_owners(parsed, path) for path in sorted(set(map(repo_path, paths)))
    }


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths.

    Each rule with malformed owner tokens yields an ``invalid-owner`` issue.  A
    valid rule that matches tracked paths but never wins for any of them,
    because later rules always override it, yields a ``shadowed`` issue.  Every
    unowned tracked path yields an ``unowned`` issue on line ``0``.

    Raises ``ValueError`` when ``content`` is not a string or a tracked path is
    absolute or escapes the repository.
    """
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, tracked_paths)))

    issues = [
        CodeownersIssue(
            rule.line,
            INVALID_OWNER,
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if rule.invalid_owners
    ]

    owned, unowned = [], []
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule:
            winners[path] = rule
        (owned if rule and rule.owners else unowned).append(path)

    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    SHADOWED,
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.extend(
        CodeownersIssue(0, UNOWNED, f"{path}: no matching CODEOWNERS rule")
        for path in unowned
    )
    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))

    counts: dict[str, int] = {}
    for path in owned:
        for owner in winners[path].owners:
            counts[owner] = counts.get(owner, 0) + 1
    owner_counts = tuple(
        OwnerCount(owner, counts[owner]) for owner in sorted(counts)
    )

    return CodeownersAudit(
        rules, tuple(issues), tuple(owned), tuple(unowned), owner_counts
    )


def _winning_rule(
    rules: Sequence[CodeownersRule], path: str
) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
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
            candidates = []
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
