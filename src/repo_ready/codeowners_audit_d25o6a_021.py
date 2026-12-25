"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`CodeownersRule`
  entries. Blank lines and comment lines are skipped. A ``#`` token at the
  start of a line or after the pattern starts a comment: the rest of the line
  is neither an owner nor an invalid owner. ``\\#`` escapes a literal ``#``.
- :func:`resolve_owners` applies GitHub's *last match wins* rule. A rule with
  an invalid owner is skipped; a matching rule with no owners clears ownership.
- :func:`audit_codeowners` reports invalid owner handles, dead rules (valid
  rules that never win for any tracked file, either because later rules shadow
  them or because they match nothing), unowned files, per-owner file counts,
  and coverage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with no ``/`` other than a trailing one matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches directories only, and everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``[abc]`` / ``[!abc]`` character classes
  are supported; ``**/`` matches zero or more directories, and ``/**`` at the
  end matches everything inside.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_OWNER_NAME = 39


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
    def is_valid(self) -> bool:
        """``True`` when every owner token is valid (the rule takes effect)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """``True`` when this rule's pattern matches the normalized ``path``."""
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked files but
    every match is overridden by a later rule) or ``"unmatched"`` (matches no
    tracked file). ``shadowed`` and ``unmatched`` rules are both dead.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` is a sorted tuple of ``(owner, file_count)``; a file with
    several owners counts once for each of them. ``coverage`` is the exact
    owned share (``1`` when there are no tracked paths) and ``coverage_percent``
    is the same value as a percentage rounded to two decimals.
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
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_OWNER_NAME
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_OWNER_NAME
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path, or raise ``ValueError``."""
    text = path.replace("\\", "/")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    if not parts:
        raise ValueError(f"path must name a file: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    A token starting with ``#`` ends the line's rule and is not an owner, so
    ``*.js @js-owner #comment`` has the single owner ``@js-owner``. Owner tokens
    are kept verbatim so invalid ones can be reported.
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
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths})

    issues = [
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
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in set(rule.owners):
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    won_any = {id(rule) for rule in winners.values()}
    for rule in rules:
        if not rule.is_valid or id(rule) in won_any:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched:
            lines = ", ".join(map(str, sorted({winners[p].line for p in matched})))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )
        else:
            issues.append(
                CodeownersIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
    )


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` owns the normalized repository ``path``."""
    body = pattern
    dir_only = body.endswith("/")
    if dir_only:
        body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Every proper ancestor directory of the path, then the path itself.
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    elif body.rsplit("/", 1)[-1] == "*":
        candidates = [path]  # ``docs/*`` owns direct children only
    else:
        candidates = [*ancestors, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        char = body[i]
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            out.append(".*")
            i += 2
        elif char == "*":
            out.append("[^/]*")
            i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        elif char == "[" and (close := body.find("]", i + 2)) != -1 and "/" not in body[i:close]:
            members = body[i + 1 : close]
            negate = members.startswith("!")
            if negate:
                members = members[1:]
            members = members.replace("\\", "\\\\")
            out.append(("[^" if negate else "[") + members + "]")
            i = close + 1
        elif char == "\\" and i + 1 < len(body):
            out.append(re.escape(body[i + 1]))
            i += 2
        else:
            out.append(re.escape(char))
            i += 1
    return re.compile("".join(out))
