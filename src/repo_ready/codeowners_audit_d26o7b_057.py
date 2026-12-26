"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`Rule` objects.  Blank lines and comment lines are skipped.  A token
  starting with ``#`` begins an inline comment that runs to the end of the
  line; whatever follows it is neither an owner nor an invalid owner.  ``\\#``
  escapes a pattern that starts with ``#``.
- :func:`pattern_matches` implements GitHub's gitignore-style matching:
  a pattern with no ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root; a trailing ``/`` restricts
  the rule to paths beneath a directory; ``*`` and ``?`` never cross ``/``;
  ``**`` spans any number of directories.  A pattern whose last segment is
  literal (``docs``) also owns everything beneath a matching directory, while
  a final glob (``docs/*``) only matches direct children.
- :func:`resolve_owners` applies *last match wins* over valid rules only; a
  line with an invalid owner is ignored when resolving, as on GitHub.
- :func:`audit_codeowners` reports unowned paths, shadowed dead rules and
  invalid owner handles, plus deterministic per-owner file counts and the
  coverage percentage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "Rule",
    "Issue",
    "CodeownersAudit",
    "is_valid_owner",
    "parse_codeowners",
    "pattern_matches",
    "resolve_rule",
    "resolve_owners",
    "audit_codeowners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def _normalize_path(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither a user, a team, nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def valid(self) -> bool:
        """``True`` when every owner token is valid (an empty owner list is valid)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated tracked paths, both
    sorted.  ``owner_counts`` is a sorted tuple of ``(owner, file_count)``.
    ``coverage`` is ``len(owned) / total`` as an exact fraction (``1`` when
    there are no tracked paths).
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...] = field(default=())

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
        """``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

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
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def _glob_to_regex(body: str) -> str:
    """Translate a gitignore-style body (no leading/trailing anchor) to regex."""
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "*":
            if body.startswith("**", i):
                at_segment_start = i == 0 or body[i - 1] == "/"
                if at_segment_start and body.startswith("**/", i):
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                if at_segment_start and i + 2 == n:
                    out.append(".*")
                    i += 2
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[":
            end = body.find("]", i + 2 if body[i + 1 : i + 2] in ("!", "^") else i + 1)
            if end == -1:
                out.append(re.escape(ch))
            else:
                cls = body[i + 1 : end]
                if cls[:1] in ("!", "^"):
                    cls = "^" + cls[1:]
                out.append("[" + cls.replace("\\", "\\\\") + "]")
                i = end + 1
                continue
        elif ch == "\\" and i + 1 < n:
            i += 1
            out.append(re.escape(body[i]))
        else:
            out.append(re.escape(ch))
        i += 1
    return "".join(out)


def _compile_pattern(pattern: str) -> tuple[re.Pattern[str], bool, bool]:
    """Return ``(regex, dir_only, glob_last)`` for a CODEOWNERS pattern."""
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/") if dir_only else pattern
    anchored = "/" in body
    body = body.lstrip("/")
    last_segment = body.rsplit("/", 1)[-1]
    glob_last = any(c in last_segment for c in "*?[")
    regex = _glob_to_regex(body)
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(prefix + regex), dir_only, glob_last


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` owns repository ``path``."""
    path = _normalize_path(path)
    if not path:
        return False
    regex, dir_only, glob_last = _compile_pattern(pattern)
    segments = path.split("/")
    # Ancestor directories of the path, shallowest first (excluding the file).
    for depth in range(1, len(segments) + 1):
        candidate = "/".join(segments[:depth])
        is_whole_path = depth == len(segments)
        if regex.fullmatch(candidate):
            if is_whole_path:
                if not dir_only:
                    return True
            elif not glob_last:
                # A directory matched: everything beneath it is owned.
                return True
    return False


def resolve_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the winning rule for ``path``: the last matching valid rule."""
    winner: Rule | None = None
    for rule in rules:
        if rule.valid and rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; ``()`` when unowned."""
    rule = resolve_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize_path(p) for p in tracked_paths} - {""})

    issues: list[Issue] = []
    for rule in rules:
        if rule.invalid_owners:
            issues.append(
                Issue(
                    rule.line,
                    "invalid-owner",
                    "invalid owner(s) " + ", ".join(rule.invalid_owners),
                )
            )

    winners: dict[str, Rule | None] = {}
    owned: list[str] = []
    unowned: list[str] = []
    counts: dict[str, int] = {}
    for path in paths:
        winner = resolve_rule(rules, path)
        winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            for owner in winner.owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    won = {id(rule) for rule in winners.values() if rule is not None}
    for rule in rules:
        if not rule.valid or id(rule) in won:
            continue
        if any(rule.matches(path) for path in paths):
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"rule {rule.pattern!r} matches files but is always overridden by a later rule",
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
