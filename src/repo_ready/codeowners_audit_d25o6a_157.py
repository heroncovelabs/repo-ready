"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` reads ``CODEOWNERS`` text into :class:`Rule` objects.
  Blank lines and whole-line comments are skipped; a ``#`` token starts an
  inline comment that runs to the end of the line (``*.js @js-owner #note``
  has owner ``@js-owner`` only).  ``\\#`` escapes a literal leading ``#``.
- :func:`match_rule` / :func:`owners_for_path` apply gitignore-style patterns
  with GitHub's *last match wins* precedence.  A pattern without a ``/``
  (other than a trailing one) matches at any depth; otherwise it is anchored
  to the repository root.  A trailing ``/`` restricts it to directories, which
  own everything beneath them.  ``*`` and ``?`` never cross ``/``; ``**``
  spans any number of directories.  A final ``*`` segment (``docs/*``) matches
  direct children only.
- :func:`audit_codeowners` reports invalid owner handles, dead rules (rules
  that win for no tracked file, either because they match nothing or because
  later rules always override them), and computes deterministic per-owner
  file counts and coverage percentage.

As on GitHub, a line containing an invalid owner handle is ignored entirely
when resolving owners and is reported instead.  A valid pattern with no owners
clears ownership of the paths it wins.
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
    "match_rule",
    "normalize_path",
    "owners_for_path",
    "parse_codeowners",
    "winning_rule",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/([A-Za-z0-9][A-Za-z0-9_.-]*)$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_LOGIN_LENGTH = 39


@dataclass(frozen=True)
class Rule:
    """One CODEOWNERS line.  ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def valid(self) -> bool:
        """A rule is usable for resolution only when every owner is valid."""
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"dead"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated tracked
    paths.  ``owner_counts`` is a tuple of ``(owner, file_count)`` pairs sorted
    by owner; a file with several owners counts once for each.
    ``coverage_percent`` is ``owned / total * 100`` rounded to two decimals
    (``100.0`` when there are no tracked files).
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
    def coverage_percent(self) -> float:
        if not self.total:
            return 100.0
        return round(100.0 * len(self.owned) / self.total, 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_LOGIN_LENGTH
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_LOGIN_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):  # inline comment: rest of line ignored
                break
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def normalize_path(path: str) -> str:
    """Return a repository-relative path with ``/`` separators."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    path = path.lstrip("/")
    if not path or any(part in ("", "..") for part in path.split("/")):
        raise ValueError(f"not a repository-relative path: {path!r}")
    return path


def _glob_to_regex(glob: str) -> str:
    """Translate a ``**``-free glob chunk into a regex fragment."""
    out = []
    i = 0
    while i < len(glob):
        ch = glob[i]
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "\\" and i + 1 < len(glob):
            i += 1
            out.append(re.escape(glob[i]))
        elif ch == "[":
            close = glob.find("]", i + 2)
            if close == -1:
                out.append(re.escape(ch))
            else:
                body = glob[i + 1 : close]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = close
        else:
            out.append(re.escape(ch))
        i += 1
    return "".join(out)


@dataclass(frozen=True)
class _Matcher:
    regex: re.Pattern[str]
    dir_only: bool
    star_leaf: bool  # final segment is a bare "*": direct children only


def _compile(pattern: str) -> _Matcher:
    body = pattern
    dir_only = body.endswith("/")
    if dir_only:
        body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        raise ValueError(f"empty CODEOWNERS pattern: {pattern!r}")
    star_leaf = body.split("/")[-1] == "*"

    prefix = "" if anchored else "(?:.*/)?"
    if body.startswith("**/"):
        prefix = "(?:.*/)?"
        body = body[3:]
    suffix = ""
    if body.endswith("/**"):
        suffix = "/.*"
        body = body[:-3]
    if body == "**":
        middle = ".*"
        prefix, suffix = "", ""
    else:
        chunks = body.split("/**/")
        middle = "/(?:.*/)?".join(_glob_to_regex(c.replace("**", "*")) for c in chunks)
    regex = re.compile(prefix + middle + suffix)
    return _Matcher(regex, dir_only, star_leaf)


_cache: dict[str, _Matcher] = {}


def match_rule(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` owns repository ``path``.

    The pattern owns the path itself (unless it is directory-only) and, unless
    its last segment is a bare ``*``, every path beneath a matching directory.
    """
    matcher = _cache.get(pattern)
    if matcher is None:
        matcher = _cache[pattern] = _compile(pattern)
    path = normalize_path(path)
    if not matcher.dir_only and matcher.regex.fullmatch(path):
        return True
    parts = path.split("/")
    for depth in range(1, len(parts)):
        directory = "/".join(parts[:depth])
        if matcher.regex.fullmatch(directory):
            if matcher.star_leaf and not matcher.dir_only:
                continue
            return True
    return False


def winning_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path`` (last match wins)."""
    winner = None
    for rule in rules:
        if rule.valid and match_rule(rule.pattern, path):
            winner = rule
    return winner


def owners_for_path(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (``()`` when unowned)."""
    rule = winning_rule(tuple(rules), path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues: list[Issue] = []
    for rule in rules:
        if rule.invalid_owners:
            issues.append(
                Issue(
                    rule.line,
                    "invalid-owner",
                    "invalid owner(s) " + ", ".join(rule.invalid_owners)
                    + "; line ignored",
                )
            )

    winners: dict[str, Rule | None] = {p: winning_rule(rules, p) for p in paths}
    won_by = {rule.line for rule in winners.values() if rule is not None}
    for rule in rules:
        if not rule.valid or rule.line in won_by:
            continue
        if any(match_rule(rule.pattern, p) for p in paths):
            message = "shadowed: every file it matches is overridden by a later rule"
        else:
            message = "dead: matches no tracked file"
        issues.append(Issue(rule.line, "dead", message))
    issues.sort(key=lambda i: (i.line, i.kind))

    owned = []
    unowned = []
    counts: dict[str, int] = {}
    for path in paths:
        owners = winners[path].owners if winners[path] else ()
        if owners:
            owned.append(path)
            for owner in sorted(set(owners)):
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    return AuditReport(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
    )
