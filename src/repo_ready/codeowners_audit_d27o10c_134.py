"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

``parse_codeowners`` turns CODEOWNERS text into ordered :class:`Rule` objects.
``resolve_owners`` applies GitHub's *last match wins* precedence to a path.
``audit_codeowners`` checks a list of repository files against the rules and
reports unowned files, per-owner file counts, coverage, invalid owner handles,
and shadowed (dead) rules.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern with a ``/`` at its start or middle is anchored to the repository
  root (``/build``, ``docs/api``); otherwise it matches at any depth
  (``*.js``, ``build``). A trailing ``/`` alone does not anchor;
- a trailing ``/`` restricts the pattern to directories, which own everything
  beneath them (``docs/`` owns ``docs/a/b.md``);
- a pattern that matches a directory also owns the files beneath it, except
  that a final ``*`` segment only matches direct children (``docs/*`` owns
  ``docs/a.md`` but not ``docs/build/a.md``);
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
  and a trailing ``/**`` matches everything beneath a directory.

A ``#`` at the start of a token, or directly after a pattern or owner, starts a
comment that runs to the end of the line; the comment is not an owner. A line
with an invalid owner is ignored when resolving owners (as on GitHub) and is
reported as an ``invalid-owner`` issue.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "AuditReport",
    "Issue",
    "Rule",
    "audit_codeowners",
    "is_valid_owner",
    "match_pattern",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,%d}$" % (_MAX_NAME_LENGTH - 1))
_TEAM_RE = re.compile(
    r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,%d}/[A-Za-z0-9][A-Za-z0-9_.-]*$"
    % (_MAX_NAME_LENGTH - 1)
)
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line. ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """A rule is usable only when every owner token is valid."""
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    ``owners_by_path`` maps every tracked file (sorted) to its effective owners
    (empty tuple when unowned). ``owner_counts`` lists ``(owner, files)`` pairs
    sorted by owner; a file with several owners counts for each of them.
    ``coverage_percent`` is the owned share of files, rounded to two decimals,
    and ``100.0`` when there are no files.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owners_by_path: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unowned: tuple[str, ...] = ()
    owner_counts: tuple[tuple[str, int], ...] = ()
    coverage_percent: float = 100.0

    @property
    def total_files(self) -> int:
        return len(self.owners_by_path)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every file is owned."""
        return not self.issues and not self.unowned


def normalize_path(path: str) -> str:
    """Return a repository-relative path with ``./`` and leading ``/`` removed."""
    path = path.strip()
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return True
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Blank lines and comment-only lines are skipped. Owner tokens are kept
    verbatim (invalid ones included) so the audit can report them.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            owner = token.split("#", 1)[0]
            if owner:
                owners.append(owner)
            if "#" in token:
                break
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` owns repository ``path``."""
    path = normalize_path(path)
    if pattern.startswith("\\"):
        pattern = pattern[1:]
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body or not path:
        return False
    anchored = "/" in pattern.rstrip("/")
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Ancestor directories own their contents, except a final "*" segment
    # which only matches direct children of its parent.
    candidates = []
    if body.split("/")[-1] != "*":
        candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    winner = _winning_rule(tuple(rules), path)
    return winner.owners if winner else ()


def audit_codeowners(
    content: str | Iterable[Rule], tracked_paths: Iterable[str]
) -> AuditReport:
    """Audit CODEOWNERS ``content`` (text or parsed rules) against files.

    Reports ``invalid-owner`` issues for malformed owner tokens and ``shadowed``
    issues for valid rules that match files but never win for any of them.
    """
    rules = parse_codeowners(content) if isinstance(content, str) else tuple(content)
    paths = sorted({normalize_path(p) for p in tracked_paths if normalize_path(p)})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owners_by_path: dict[str, tuple[str, ...]] = {}
    winners: dict[str, Rule] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        owners_by_path[path] = winner.owners if winner else ()

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if match_pattern(rule.pattern, path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )
    issues.sort(key=lambda issue: (issue.line, issue.kind))

    unowned = tuple(path for path in paths if not owners_by_path[path])
    counts: dict[str, int] = {}
    for path in paths:
        for owner in owners_by_path[path]:
            counts[owner] = counts.get(owner, 0) + 1
    owner_counts = tuple(sorted(counts.items()))

    total = len(paths)
    coverage = round(100.0 * (total - len(unowned)) / total, 2) if total else 100.0

    return AuditReport(
        rules=rules,
        issues=tuple(issues),
        owners_by_path=owners_by_path,
        unowned=unowned,
        owner_counts=owner_counts,
        coverage_percent=coverage,
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    path = normalize_path(path)
    for rule in reversed(rules):
        if rule.is_valid and match_pattern(rule.pattern, path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and (i == 0 or body[i - 1] == "/"):
            out.append(".+")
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
