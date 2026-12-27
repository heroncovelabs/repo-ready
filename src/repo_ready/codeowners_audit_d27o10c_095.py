"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`Rule` entries.
  Blank lines and comments are skipped.  A token starting with ``#`` begins an
  inline comment that runs to the end of the line, so ``*.js @js  #note``
  yields owner ``@js`` only, and ``*.js #note`` yields a rule with no owners.
  ``\\#`` escapes a pattern starting with ``#``.
- :func:`effective_owners` applies GitHub's *last match wins* rule to one path.
- :func:`audit_codeowners` resolves a list of repository files and reports
  unowned files, invalid owner handles, dead rules (valid rules that never win
  for any file), per-owner file counts, and coverage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with a ``/`` before its end (or a leading ``/``) is *anchored* to
  the repository root; otherwise it matches at any depth;
- a trailing ``/`` makes the pattern match directories only, i.e. the files
  beneath them;
- a pattern that matches a directory also owns everything beneath it, except
  that a final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` matches any number of directories
  and a trailing ``/**`` matches everything beneath a directory.

A line whose owner tokens include an invalid handle is ignored when resolving
owners (and reported by the audit).  A rule with no owners makes matching
paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

__all__ = [
    "AuditReport",
    "Issue",
    "Rule",
    "audit_codeowners",
    "effective_owners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "pattern_matches",
]

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One CODEOWNERS line. ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A finding: ``kind`` is ``"invalid-owner"`` or ``"dead"``."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated input paths.
    ``owner_counts`` maps each owner to the number of owned files it owns,
    sorted by owner name.  ``coverage`` is an exact fraction (1 when there are
    no files); ``coverage_percent`` is that value as a percentage rounded to
    two decimals.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: dict[str, int] = field(default_factory=dict)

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

    Raises ``ValueError`` for absolute paths, empty paths, or paths that
    escape the repository via ``..``.
    """
    text = path.replace("\\", "/")
    if not text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    if not parts:
        raise ValueError(f"path must name a file: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS text into rules in file order (inline comments removed)."""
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
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def effective_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    return _Pattern(pattern).matches(normalize_path(path))


def audit_codeowners(content: str, files: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS ``content`` against repository ``files``.

    Reports invalid owner handles per rule and every valid rule that wins for
    none of the files (a dead rule: either shadowed by later rules, or matching
    no file at all).
    """
    rules = parse_codeowners(content)
    paths = sorted(set(map(normalize_path, files)))

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owned, unowned = [], []
    counts: dict[str, int] = {}
    winners: dict[str, Rule] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in rule.owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    winning_lines = {rule.line for rule in winners.values()}
    for rule in rules:
        if not rule.is_valid or rule.line in winning_lines:
            continue
        matched = [p for p in paths if _Pattern(rule.pattern).matches(p)]
        if matched:
            overriders = sorted({winners[p].line for p in matched})
            detail = "shadowed by line(s) " + ", ".join(map(str, overriders))
        else:
            detail = "matches no file"
        issues.append(Issue(rule.line, "dead", f"{rule.pattern}: {detail}"))

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return AuditReport(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=dict(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Optional[Rule]:
    for rule in reversed(rules):
        if rule.is_valid and _Pattern(rule.pattern).matches(path):
            return rule
    return None


class _Pattern:
    """Compiled form of one CODEOWNERS pattern."""

    def __init__(self, pattern: str) -> None:
        body = pattern[1:] if pattern.startswith("\\#") else pattern
        self.dir_only = body.endswith("/")
        body = body.strip("/") if self.dir_only else body.lstrip("/")
        self.empty = not body
        self.last_is_star = body.rsplit("/", 1)[-1] == "*"
        anchored = pattern.startswith("/") or "/" in body
        self.regex = _compile(body, anchored)

    def matches(self, path: str) -> bool:
        if self.empty:
            return False
        parts = path.split("/")
        if self.dir_only:
            candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
        else:
            candidates = [] if self.last_is_star else [
                "/".join(parts[:end]) for end in range(1, len(parts))
            ]
            candidates.append(path)
        return any(self.regex.fullmatch(c) for c in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and i > 0 and body[i - 1] == "/":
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
