"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`Rule` entries.
  Blank lines and full-line comments are skipped.  A token starting with ``#``
  begins an inline comment that ends the line: it is neither an owner nor an
  invalid owner.  ``\\#`` escapes a pattern that starts with ``#``.
- :func:`match_pattern` applies gitignore-style matching: a pattern containing
  a ``/`` (other than a trailing one) is anchored at the repository root, any
  other pattern matches at any depth.  A pattern also owns everything beneath
  a matching directory, except that a final ``*`` segment (``docs/*``) only
  matches the entry itself.  A trailing ``/`` matches directories only.
  ``*`` and ``?`` never cross ``/``; ``**/`` matches any number of directories
  and a trailing ``/**`` matches everything beneath a directory.
- :func:`resolve_owners` applies *last match wins*.  Rules with an invalid
  owner token are skipped when resolving, and a winning rule without owners
  leaves the path unowned.
- :func:`audit_codeowners` reports invalid owner handles, shadowed rules (they
  match tracked files but win none), unmatched rules (they match no tracked
  file), unowned files, per-owner file counts and the coverage percentage.
  Owners are de-duplicated per rule and each file is counted once per owner.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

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

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are not a ``@user``, ``@org/team`` or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A finding of :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked files but
    every one is won by a later rule) or ``"unmatched"`` (matches no tracked
    file).  Shadowed and unmatched rules are both dead rules.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths.  ``owner_counts`` is a sorted tuple of ``(owner, file_count)``.
    ``coverage_percent`` is ``100 * len(owned) / total`` rounded to two
    decimals, and ``100.0`` when there are no tracked paths.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def dead_rule_lines(self) -> tuple[int, ...]:
        """Line numbers of shadowed or unmatched rules."""
        return tuple(sorted({i.line for i in self.issues if i.kind in ("shadowed", "unmatched")}))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for empty, absolute, or ``..``-escaping paths.
    """
    text = path.replace("\\", "/")
    if not text or PureWindowsPath(path).is_absolute() or text.startswith("/"):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [p for p in PurePosixPath(text).parts if p not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return "/".join(parts)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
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
                break  # inline comment: the remainder of the line is ignored
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` owns repository ``path``."""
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
        if body.rsplit("/", 1)[-1] == "*":
            candidates = []  # ``docs/*`` owns direct children only
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the de-duplicated owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return _unique(rule.owners) if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    winners = {path: _winning_rule(rules, path) for path in paths}
    owned = [p for p in paths if winners[p] is not None and winners[p].owners]
    unowned = [p for p in paths if not (winners[p] is not None and winners[p].owners)]

    counts: dict[str, int] = {}
    for path in owned:
        for owner in _unique(winners[path].owners):
            counts[owner] = counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [p for p in paths if match_pattern(rule.pattern, p)]
        if not matched:
            issues.append(
                Issue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners[p] is not rule for p in matched):
            overriding = sorted({winners[p].line for p in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    total = len(paths)
    percent = round(100.0 * len(owned) / total, 2) if total else 100.0
    return AuditReport(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=percent,
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.is_valid and match_pattern(rule.pattern, path):
            return rule
    return None


def _unique(owners: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(owners))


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
