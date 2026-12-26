"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered rules.
  Blank lines and comments are skipped. A ``#`` token starts an inline comment
  that ends the line (``*.js @js-owner #note`` has owner ``@js-owner`` only),
  and ``\\#`` escapes a pattern beginning with ``#``.
- :func:`resolve_owners` applies GitHub's *last match wins* precedence to a
  repository path. Rules with an invalid owner handle are ignored, as on GitHub.
- :func:`audit_codeowners` reports invalid owner handles, dead rules (rules
  that never win for any file), unowned files, deterministic per-owner file
  counts, and the coverage percentage.

Pattern semantics (gitignore-style, as GitHub documents them):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored to the repository root;
- a trailing ``/`` makes the pattern match directories only, and then it owns
  everything beneath them;
- a pattern naming a directory owns everything beneath it, except a pattern
  whose last segment is a wildcard (``docs/*``) which only matches direct
  children of a directory, not whole subdirectories;
- ``*`` and ``?`` never cross ``/``; ``[...]`` is a character class; ``**/``
  at the start or middle and ``/**`` at the end span any number of directories.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
    "rule_matches",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_WILDCARDS = frozenset("*?[")


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for empty, absolute, or repository-escaping paths.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if str(posix) == "." or posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must not escape the repository: {path!r}")
    return posix.as_posix()


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line. ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...] = ()

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither a user, a team, nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_active(self) -> bool:
        """A rule with an invalid owner is ignored when resolving owners."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return rule_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches files, but a later
    rule overrides it for every one of them) or ``"unmatched"`` (matches no
    tracked file). The last two are dead rules.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned_files`` and ``unowned_files`` partition the sorted, de-duplicated
    tracked files. ``owner_file_counts`` maps each owner to the number of owned
    files it wins, sorted by owner name. ``coverage`` is an exact fraction
    (``1`` when there are no files).
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned_files: tuple[str, ...]
    unowned_files: tuple[str, ...]
    owner_file_counts: Mapping[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.owned_files) + len(self.unowned_files)

    @property
    def coverage(self) -> Fraction:
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned_files), self.total)

    @property
    def coverage_percent(self) -> float:
        """Coverage as a percentage rounded to two decimals."""
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned_files


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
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
    """Return the owners of ``path`` from the last matching active rule.

    Returns ``()`` when no active rule matches or the winning rule lists no owner.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_files: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    files = sorted({normalize_path(path) for path in tracked_files})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_active
    ]

    winners: dict[str, CodeownersRule] = {}
    for path in files:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule

    owned = [path for path in files if path in winners and winners[path].owners]
    owned_lookup = set(owned)
    unowned = [path for path in files if path not in owned_lookup]

    counts: dict[str, int] = {}
    for path in owned:
        for owner in winners[path].owners:
            counts[owner] = counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.is_active:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            issues.append(CodeownersIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file"))
        elif all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned_files=tuple(owned),
        unowned_files=tuple(unowned),
        owner_file_counts=dict(sorted(counts.items())),
    )


def rule_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when a CODEOWNERS ``pattern`` matches repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/") if dir_only else body
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    last = body.rsplit("/", 1)[-1]
    wildcard_last = any(ch in _WILDCARDS for ch in last)
    candidates = []
    if dir_only or not wildcard_last:
        candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_active and rule.matches(path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == n and (i == 0 or body[i - 1] == "/"):
            out.append(".*")
            i += 2
        elif ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[" and "]" in body[i + 2 :]:
            end = body.index("]", i + 2)
            cls = body[i + 1 : end]
            negate = cls.startswith("!")
            cls = cls[1:] if negate else cls
            out.append("[" + ("^" if negate else "") + cls.replace("\\", "\\\\") + "]")
            i = end + 1
        elif ch == "\\" and i + 1 < n:
            out.append(re.escape(body[i + 1]))
            i += 2
        else:
            out.append(re.escape(ch))
            i += 1
    return re.compile("".join(out))
