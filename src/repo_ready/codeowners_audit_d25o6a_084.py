"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

Public entry points:

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered rules.
- :func:`pattern_matches` tests one repository path against one pattern.
- :func:`resolve_owners` returns the effective owners of a path using GitHub's
  *last match wins* precedence.
- :func:`audit_codeowners` resolves every tracked path and reports unowned
  files, per-owner file counts, coverage percentage, invalid owner handles,
  and dead rules (rules that never win for any tracked path).

Syntax follows GitHub's gitignore-style subset:

- a line starting with ``#`` is a comment; a ``#`` token after the pattern
  starts an inline comment, so it and everything after it is ignored (it is
  neither an owner nor an invalid owner); ``\\#`` escapes a literal ``#``;
- a pattern with no ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored to the repository root (leading ``/`` is optional);
- a trailing ``/`` makes the pattern match directories only, i.e. the
  contents of a matching directory at any depth below it;
- a pattern that names a directory also owns everything beneath it, except
  that a final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
  and a trailing ``/**`` matches everything inside.

A rule with a malformed owner token is skipped when resolving, so it never
wins and never grants ownership; a rule with no owners clears ownership for
the paths it wins.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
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
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/([A-Za-z0-9][A-Za-z0-9_.-]*)$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line.

    ``line`` is the 1-based line number, ``owners`` the owner tokens exactly
    as written, and ``invalid_owners`` the subset that is not a valid
    ``@user``, ``@org/team`` or email address.
    """

    line: int
    pattern: str
    owners: tuple[str, ...]
    invalid_owners: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        """``True`` when the rule has no invalid owner tokens."""
        return not self.invalid_owners


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is one of ``"invalid-owner"``, ``"shadowed"`` (matches tracked
    paths but never wins for any of them) or ``"unmatched"`` (matches no
    tracked path). ``shadowed`` and ``unmatched`` are both dead rules.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths. ``owner_file_counts`` is a sorted tuple of ``(owner, count)``
    pairs; a file with several owners counts once for each of them.
    ``coverage_percent`` is ``owned / total`` as a percentage rounded to two
    decimals (``100.0`` when there are no tracked paths).
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_file_counts: tuple[tuple[str, int], ...] = field(default=())
    coverage_percent: float = 100.0

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Backslashes become ``/``, ``.`` and empty segments are dropped. Absolute
    paths and paths containing ``..`` raise ``ValueError``.
    """
    text = path.replace("\\", "/")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    if not parts:
        raise ValueError(f"path is empty: {path!r}")
    return "/".join(parts)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for a ``@user``, an ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and full-line comments are skipped. Owner tokens after the
    pattern are collected until the first token that starts with ``#``; that
    token and everything after it is an inline comment and is ignored.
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
                break
            owners.append(token)
        invalid = tuple(owner for owner in owners if not is_valid_owner(owner))
        rules.append(CodeownersRule(number, pattern, tuple(owners), invalid))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` owns repository ``path``.

    ``path`` must already be normalized (see :func:`normalize_path`).
    """
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/") if dir_only else body
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    if not body:
        return False

    regex = _compile(body, anchored)
    parts = path.split("/")
    # Every ancestor directory of the path, e.g. "a", "a/b" for "a/b/c.txt".
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    candidates = ancestors
    if not dir_only:
        # A final "*" names direct children only, so it cannot own a
        # directory's contents through an ancestor; the path itself still can.
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates = [*candidates, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    winner = _winning_rule(tuple(rules), normalize_path(path))
    return winner.owners if winner else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths})

    issues: list[CodeownersIssue] = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owned: list[str] = []
    unowned: list[str] = []
    counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        owners = winner.owners if winner else ()
        if owners:
            owned.append(path)
            for owner in sorted(set(owners)):
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if pattern_matches(rule.pattern, path)]
        if any(winners.get(path) is rule for path in matched):
            continue
        if matched:
            lines = ", ".join(str(line) for line in sorted({winners[p].line for p in matched}))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )
        else:
            issues.append(
                CodeownersIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked path")
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    total = len(paths)
    coverage = round(100.0 * len(owned) / total, 2) if total else 100.0
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_file_counts=tuple(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and pattern_matches(rule.pattern, path):
            return rule
    return None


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
