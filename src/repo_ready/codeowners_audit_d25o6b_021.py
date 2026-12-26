"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

Rules are read in file order and the *last matching* rule wins.  Patterns use
the gitignore-style subset GitHub supports:

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root (a leading ``/`` is allowed);
- a pattern naming a directory also owns everything beneath it;
- a trailing ``/`` makes the pattern match directories only (their contents);
- ``*`` and ``?`` never cross ``/``; ``**/`` matches any number of directories,
  ``/**`` matches everything beneath, and ``/**/`` matches zero or more
  directories in between;
- a final ``*`` segment (``docs/*``) matches direct children only.

A ``#`` that starts a token ends the line (inline comment), and ``\\#`` escapes
a pattern beginning with ``#``.  As on GitHub, a rule with an invalid owner
token is ignored when resolving owners, and a rule with no owners makes the
paths it matches unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "match_pattern",
    "normalize_path",
    "parse_codeowners",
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
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked files but
    is always overridden by a later rule) or ``"unmatched"`` (matches no
    tracked file).  Both ``shadowed`` and ``unmatched`` are dead rules.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owners_by_path`` maps every de-duplicated tracked path to its winning
    owners (empty tuple when unowned).  ``owned`` and ``unowned`` partition the
    paths, both sorted.  ``owner_counts`` maps each owner to the number of
    tracked files it owns, sorted by owner name.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owners_by_path: dict[str, tuple[str, ...]] = field(default_factory=dict)
    owned: tuple[str, ...] = ()
    unowned: tuple[str, ...] = ()
    owner_counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        """Exact owned share of tracked files; ``1`` when there are none."""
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
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative path with leading ``./`` and ``/`` removed."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Blank lines and whole-line comments are skipped.  Owner tokens are kept
    verbatim so invalid ones can be reported.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if "#" in token:
                head = token.split("#", 1)[0]
                if head:
                    owners.append(head)
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def _glob_to_regex(body: str) -> str:
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if body.startswith("**", i):
            at_start = i == 0 or body[i - 1] == "/"
            if at_start and body.startswith("**/", i):
                out.append("(?:.*/)?")
                i += 3
                continue
            if at_start and i + 2 == n:
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 2
        elif ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "\\" and i + 1 < n:
            out.append(re.escape(body[i + 1]))
            i += 2
        elif ch == "[" and "]" in body[i + 1:]:
            end = body.index("]", i + 1)
            cls = body[i + 1:end]
            if cls.startswith("!"):
                cls = "^" + cls[1:]
            out.append("[" + cls.replace("\\", "\\\\") + "]")
            i = end + 1
        else:
            out.append(re.escape(ch))
            i += 1
    return "".join(out)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` owns repository ``path``.

    A file matches when the pattern matches the file itself or any directory
    containing it, except that a pattern whose last segment is ``*`` only
    matches direct children (its directory match does not cover contents).
    """
    path = normalize_path(path)
    dir_only = pattern.endswith("/")
    body = pattern[:-1] if dir_only else pattern
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = re.compile(_glob_to_regex(body) if anchored else "(?:.*/)?" + _glob_to_regex(body))

    segments = path.split("/")
    ancestors = ["/".join(segments[:i]) for i in range(1, len(segments))]
    if dir_only:
        candidates = ancestors
    elif body.rsplit("/", 1)[-1] == "*":
        candidates = [path]
    else:
        candidates = [path, *ancestors]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    winner = None
    for rule in rules:
        if rule.valid and match_pattern(rule.pattern, path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit CODEOWNERS text against the repository's tracked files.

    Reports ``invalid-owner`` for rules with malformed owner tokens, and dead
    valid rules (``shadowed`` or ``unmatched``).  Owner counts are per owner:
    a file with several owners counts once for each of them.
    """
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths if normalize_path(p)})

    issues: list[CodeownersIssue] = []
    for rule in rules:
        if not rule.valid:
            issues.append(CodeownersIssue(
                rule.line, "invalid-owner",
                f"invalid owner(s) {', '.join(rule.invalid_owners)} in rule {rule.pattern!r}",
            ))

    owners_by_path: dict[str, tuple[str, ...]] = {}
    winners: set[int] = set()
    for path in paths:
        winner_index = None
        for index, rule in enumerate(rules):
            if rule.valid and match_pattern(rule.pattern, path):
                winner_index = index
        if winner_index is None:
            owners_by_path[path] = ()
        else:
            winners.add(winner_index)
            owners_by_path[path] = rules[winner_index].owners

    for index, rule in enumerate(rules):
        if not rule.valid or index in winners:
            continue
        matched = any(match_pattern(rule.pattern, p) for p in paths)
        kind = "shadowed" if matched else "unmatched"
        detail = "matches tracked files but is always overridden by a later rule" \
            if matched else "matches no tracked file"
        issues.append(CodeownersIssue(rule.line, kind, f"dead rule {rule.pattern!r}: {detail}"))

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    owned = tuple(p for p in paths if owners_by_path[p])
    unowned = tuple(p for p in paths if not owners_by_path[p])
    counts: dict[str, int] = {}
    for path in owned:
        for owner in owners_by_path[path]:
            counts[owner] = counts.get(owner, 0) + 1
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owners_by_path=owners_by_path,
        owned=owned,
        unowned=unowned,
        owner_counts=dict(sorted(counts.items())),
    )
