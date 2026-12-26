"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

Semantics follow GitHub's documentation:

- Blank lines and comments are ignored.  A ``#`` token starts an inline comment
  that runs to the end of the line (``*.js @js-owner # note``); ``\\#`` escapes
  a pattern that really starts with ``#``.
- A pattern containing a ``/`` other than a trailing one is anchored to the
  repository root (a leading ``/`` is also allowed); otherwise it matches at
  any depth.
- A trailing ``/`` makes the pattern match directories only, and so everything
  beneath them.  A pattern naming a directory owns everything beneath it, except
  that a final ``*`` segment (``docs/*``) only matches direct children.
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories and
  a trailing ``/**`` matches everything beneath.
- For each file the *last* matching rule wins.  Rules with an invalid owner
  token are ignored entirely; a winning rule with no owners leaves the file
  unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "CodeownersRule",
    "CodeownersIssue",
    "CodeownersAudit",
    "is_valid_owner",
    "parse_codeowners",
    "match_pattern",
    "resolve_owners",
    "winning_rule",
    "audit_codeowners",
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
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked files but
    every one is overridden by a later rule) or ``"unmatched"`` (matches no
    tracked file).  Shadowed and unmatched rules are both "dead".
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths.  ``owner_counts`` maps each owner to the number of owned files it
    covers (sorted by owner).  ``coverage`` is an exact fraction, ``1`` when no
    paths are tracked.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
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
        """Coverage as a percentage rounded to two decimals."""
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


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order."""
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


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/") if dir_only else body
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = _compile(body, anchored)
    parts = path.split("/")
    # Ancestor directories ("src" for "src/a.py") are candidates unless the
    # pattern ends in a bare "*", which only matches direct children.
    last_segment = body.rsplit("/", 1)[-1]
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if last_segment == "*":
        ancestors = []
    if dir_only:
        return any(regex.fullmatch(candidate) for candidate in ancestors)
    return any(regex.fullmatch(candidate) for candidate in [*ancestors, path])


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    path = _normalize(path)
    for rule in reversed(tuple(rules)):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` (``()`` when unowned)."""
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit CODEOWNERS text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize(p) for p in tracked_paths if _normalize(p)})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owned, unowned = [], []
    owner_counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in rule.owners:
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "unmatched",
                    f"{rule.pattern}: matches no tracked file",
                )
            )
        elif all(winners.get(path) is not rule for path in matched):
            lines = ", ".join(
                str(line)
                for line in sorted({winners[path].line for path in matched})
            )
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules,
        tuple(issues),
        tuple(owned),
        tuple(unowned),
        dict(sorted(owner_counts.items())),
    )


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith(("./", "/")):
        path = path[2:] if path.startswith("./") else path[1:]
    return path


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    if body == "**":
        return re.compile(".*")
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and i > 0 and body[i - 1] == "/":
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
