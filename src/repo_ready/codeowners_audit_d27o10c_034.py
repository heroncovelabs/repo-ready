"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`CodeownersRule` entries. ``#`` at the start of a token begins a
  comment that runs to the end of the line, so ``*.js @js  #note`` yields the
  owner ``@js`` only; ``\\#`` escapes a pattern starting with ``#``.
- :func:`effective_rule` / :func:`effective_owners` apply GitHub's
  *last match wins* precedence to a repository path.
- :func:`audit_codeowners` reports invalid owner handles, shadowed (dead)
  rules, unowned files, deterministic per-owner file counts, and coverage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  pattern ending in a ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
  and a trailing ``/**`` matches everything inside.

A rule with any invalid owner token is skipped when resolving owners (and is
reported), and a valid rule with no owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "effective_owners",
    "effective_rule",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "rule_matches",
]

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line. ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """A rule takes part in resolution only when all its owners are valid."""
        return not self.invalid_owners


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"`` (a dead rule that matches
    tracked files but never wins for any of them).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_file_counts`` maps each owner to the number of owned files it
    covers (a file with several owners counts for each), sorted by owner.
    ``coverage_percent`` is ``owned / total * 100`` rounded to two decimals,
    and ``100.0`` when there are no tracked files.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_file_counts: dict[str, int] = field(default_factory=dict)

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
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths that escape the root.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Blank lines and comment-only lines are skipped. A token starting with ``#``
    ends the line, so it is neither an owner nor an invalid owner. Owner tokens
    are otherwise kept verbatim so invalid ones can be reported.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if not tokens:
            continue
        pattern, *owners = tokens
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def rule_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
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
            candidates = []  # a trailing star segment matches direct children only
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    target = normalize_path(path)
    for rule in reversed(tuple(rules)):
        if rule.is_valid and rule_matches(rule.pattern, target):
            return rule
    return None


def effective_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` ( ``()`` when unowned )."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit CODEOWNERS ``content`` against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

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
    winners: dict[str, CodeownersRule | None] = {}
    owner_counts: dict[str, int] = {}
    for path in paths:
        rule = effective_rule(rules, path)
        winners[path] = rule
        if rule is None or not rule.owners:
            unowned.append(path)
            continue
        owned.append(path)
        for owner in set(rule.owners):
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule_matches(rule.pattern, path)]
        if matched and all(winners[path] is not rule for path in matched):
            # A matched path always has a winner here: this rule matches it.
            lines = ", ".join(
                str(line) for line in sorted({winners[path].line for path in matched})
            )
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_file_counts=dict(sorted(owner_counts.items())),
    )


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
