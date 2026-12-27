"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file text into ordered
  :class:`CodeownersRule` entries. ``#`` starts a comment: a line whose first
  token starts with ``#`` is skipped, and a token starting with ``#`` after the
  pattern ends the line, so it is neither an owner nor an invalid owner.
  ``\\#`` escapes a pattern that starts with ``#``.
- :func:`resolve_owners` / :func:`effective_owners` apply GitHub's *last match
  wins* rule to repository paths.
- :func:`audit_codeowners` reports unowned paths, shadowed (dead) rules, and
  invalid owner handles, and computes deterministic per-owner file counts and
  the coverage percentage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with no ``/`` other than a trailing one matches at any depth
  (*unanchored*); a pattern with a ``/`` before its end, or a leading ``/``,
  is *anchored* at the repository root;
- a trailing ``/`` makes the pattern match directories only, so it owns every
  file beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories,
  and a trailing ``/**`` matches everything inside a directory.

A rule whose owner tokens include an invalid handle is ignored when resolving
owners and reported as an ``invalid-owner`` issue. A rule with no owners
clears ownership for the paths it wins.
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
    "effective_owners",
    "is_valid_owner",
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
        """Owner tokens that are neither a user, a team, nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches ``path``."""
        return _matches(self.pattern, normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (a valid rule that matches
    tracked paths but wins for none of them), or ``"unowned"`` (not used for
    rules; unowned paths are listed in :attr:`CodeownersAudit.unowned`).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths. ``owner_counts`` maps each owner to the number of owned files it
    effectively owns (sorted by owner). ``coverage_percent`` is the owned share
    of tracked paths, rounded to two decimals; it is ``100.0`` when there are
    no tracked paths.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owners_by_path: dict[str, tuple[str, ...]] = field(default_factory=dict, compare=False)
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


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path without leading ``./`` or ``/``."""
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped. A ``#`` token after the pattern
    ends the line (an inline comment), so ``*.js @js  # note`` yields owner
    ``@js`` only. Owner tokens are kept verbatim so invalid ones can be
    reported by the audit.
    """
    rules: list[CodeownersRule] = []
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
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each normalized, de-duplicated path (sorted) to its effective owners."""
    rule_tuple = tuple(rules)
    result: dict[str, tuple[str, ...]] = {}
    for path in sorted({normalize_path(p) for p in paths} - {""}):
        winner = _winning_rule(rule_tuple, path)
        result[path] = winner.owners if winner else ()
    return result


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths} - {""})

    issues: list[CodeownersIssue] = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    winners: dict[str, CodeownersRule | None] = {p: _winning_rule(rules, p) for p in paths}
    owners_by_path = {p: (w.owners if w else ()) for p, w in winners.items()}
    owned = [p for p in paths if owners_by_path[p]]
    unowned = [p for p in paths if not owners_by_path[p]]

    counts: dict[str, int] = {}
    for path in owned:
        for owner in owners_by_path[path]:
            counts[owner] = counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [p for p in paths if rule.matches(p)]
        if matched and all(winners[p] is not rule for p in matched):
            lines = ", ".join(str(n) for n in sorted({winners[p].line for p in matched if winners[p]}))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owners_by_path=owners_by_path,
        owner_counts=tuple(sorted(counts.items())),
    )


def _matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body or not path:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    else:
        # A final ``*`` segment matches direct children only, not deeper files.
        if body.split("/")[-1] == "*":
            ancestors = []
        candidates = [*ancestors, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out: list[str] = [] if anchored else ["(?:.*/)?"]
    if body == "**":
        out.append(".*")
    i = 0
    while i < len(body) and body != "**":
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
