"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`CodeownerRule` entries.  Blank lines and comment lines are skipped;
  a whitespace-separated token starting with ``#`` starts an inline comment
  that ends the line (it is neither an owner nor a pattern).  ``\\#`` escapes a
  pattern that starts with ``#``.
- :func:`resolve_owners` applies GitHub's *last match wins* precedence.
- :func:`audit_codeowners` reports invalid owner handles, shadowed (dead)
  rules, unowned tracked paths, deterministic per-owner file counts and the
  coverage percentage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with no ``/`` other than a trailing one matches at any depth;
  otherwise it is anchored to the repository root (``/docs/`` and ``docs/x``);
- a trailing ``/`` matches directories only, and owns everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` matches any run of characters except ``/``; ``?`` matches one such
  character; ``**/`` matches any number of leading directories, ``/**/`` any
  number of middle directories, and a trailing ``/**`` everything beneath.

A rule with an invalid owner is skipped entirely, both when resolving and when
deciding shadowing; it is reported as an ``invalid-owner`` issue.  A valid rule
with no owners clears ownership for the paths it wins.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

ISSUE_INVALID_OWNER = "invalid-owner"
ISSUE_SHADOWED = "shadowed"

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return pattern_matches(self.pattern, normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is :data:`ISSUE_INVALID_OWNER` or :data:`ISSUE_SHADOWED`.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_file_counts`` maps each owner (sorted by name) to the number of
    owned files it is effective for; a file with several owners counts for each.
    """

    rules: tuple[CodeownerRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_file_counts: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Percentage of tracked paths with an owner, rounded to 2 places.

        Equals ``100.0`` when there are no tracked paths.
        """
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
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without ``./`` or ``/``."""
    path = path.replace("\\", "/").strip()
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[CodeownerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules, in file order.

    Owner tokens are kept verbatim so that invalid ones can be reported.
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
                break  # inline comment: the remainder of the line is ignored
            owners.append(token)
        rules.append(CodeownerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def winning_rule(rules: Iterable[CodeownerRule], path: str) -> CodeownerRule | None:
    """Return the last valid rule matching ``path`` (last match wins), or ``None``."""
    normalized = normalize_path(path)
    for rule in reversed(tuple(rules)):
        if rule.is_valid and rule.matches(normalized):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``.

    Empty when no valid rule matches or the winning rule lists no owners.
    """
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked file paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths} - {""})

    issues = [
        CodeownersIssue(
            rule.line,
            ISSUE_INVALID_OWNER,
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owned, unowned = [], []
    winners: dict[str, CodeownerRule] = {}
    owner_file_counts: dict[str, int] = {}
    for path in paths:
        rule = winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in sorted(set(rule.owners)):
                owner_file_counts[owner] = owner_file_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched if path in winners})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    ISSUE_SHADOWED,
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_file_counts=dict(sorted(owner_file_counts.items())),
    )


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` owns the normalized ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return False

    regex = _compile(body, anchored)
    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    elif body.split("/")[-1] == "*":
        candidates = [path]  # final "*" matches direct children only
    else:
        candidates = [*ancestors, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    n = len(body)
    while i < n:
        at_segment_start = i == 0 or body[i - 1] == "/"
        if body.startswith("**", i) and at_segment_start and (i + 2 == n or body[i + 2] == "/"):
            if i + 2 == n:
                out.append(".*")
                i += 2
            else:
                out.append("(?:.*/)?")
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
