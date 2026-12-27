"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Parsing (:func:`parse_codeowners`)
    * blank lines and lines starting with ``#`` are comments;
    * a token starting with ``#`` after the pattern starts an inline comment
      that ends the line, e.g. ``*.js @js-owner #This is an inline comment.``
      -- the words after it are neither owners nor errors;
    * ``\\#`` escapes a pattern that starts with ``#``.

Matching (:func:`pattern_matches`)
    * a pattern with no ``/`` (other than a trailing one) matches at any depth;
      otherwise it is anchored at the repository root (leading ``/``);
    * a pattern naming a directory also owns everything beneath it;
    * a trailing ``/`` makes the pattern match directory contents only;
    * ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories
      (``**/`` leading or in the middle, ``/**`` trailing);
    * a final segment containing a wildcard (``docs/*``) matches only that
      level, not the contents of matching directories;
    * ``\\x`` matches a literal ``x``.

Resolution (:func:`resolve_owner`)
    * the last matching rule in file order wins (last match wins);
    * a winning rule without owners leaves the path unowned;
    * rules with an invalid owner token are ignored while resolving and are
      reported as ``invalid-owner`` issues.

Audit (:func:`audit_codeowners`)
    * reports ``invalid-owner`` issues and ``dead`` valid rules that never win
      for any tracked path (shadowed by later rules, or matching nothing);
    * returns per-owner file counts and the coverage percentage of owned files.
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
    "normalize_path",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owner",
    "winning_rule",
]

_MAX_USERNAME_LENGTH = 39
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
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"dead"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, normalized tracked
    paths (both sorted).  ``owner_counts`` maps each owner to the number of
    owned files it covers (sorted by owner); a file with several owners counts
    once for each.  ``coverage`` is ``len(owned) / total`` as an exact fraction
    (``1`` when there are no tracked paths).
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
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative, slash-separated string."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Owner tokens are kept verbatim so invalid ones can be reported.
    """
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
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    path = normalize_path(path)
    dir_only = pattern.endswith("/") and not pattern.endswith("\\/")
    body = pattern[:-1] if dir_only else pattern
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    return _compile(body, anchored, dir_only).fullmatch(path) is not None


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path`` (``None`` if there is none)."""
    path = normalize_path(path)
    for rule in reversed(tuple(rules)):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def resolve_owner(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; ``()`` when unowned."""
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit CODEOWNERS ``content`` against the repository's file list."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths if normalize_path(p)})

    issues: list[CodeownersIssue] = [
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
    owner_counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule | None] = {}
    for path in paths:
        winner = winning_rule(rules, path)
        winners[path] = winner
        if winner and winner.owners:
            owned.append(path)
            for owner in winner.owners:
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    winning_lines = {w.line for w in winners.values() if w is not None}
    for rule in rules:
        if not rule.is_valid or rule.line in winning_lines:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched:
            overriding = sorted({winners[p].line for p in matched if winners[p]})
            detail = f"every matching path is overridden by line(s) {', '.join(map(str, overriding))}"
        else:
            detail = "matches no tracked path"
        issues.append(CodeownersIssue(rule.line, "dead", f"{rule.pattern}: {detail}"))

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=dict(sorted(owner_counts.items())),
    )


def _compile(body: str, anchored: bool, dir_only: bool) -> re.Pattern[str]:
    """Translate a CODEOWNERS pattern body into an anchored regex."""
    out = [] if anchored else ["(?:.*/)?"]
    last_segment = body.rsplit("/", 1)[-1]
    has_wildcard = _has_wildcard(last_segment)
    i = 0
    while i < len(body):
        c = body[i]
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and i > 0 and body[i - 1] == "/":
            out.append(".+")
            i += 2
            has_wildcard = True
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "\\" and i + 1 < len(body):
            out.append(re.escape(body[i + 1]))
            i += 2
        elif c == "[" and "]" in body[i + 1 :]:
            end = body.index("]", i + 1)
            out.append("[" + body[i + 1 : end].replace("\\", "\\\\") + "]")
            i = end + 1
        else:
            out.append(re.escape(c))
            i += 1
    regex = "".join(out)
    if dir_only:
        if not regex.endswith(".+"):
            regex += "/.+"
    elif not has_wildcard:
        regex += "(?:/.*)?"
    return re.compile(regex)


def _has_wildcard(segment: str) -> bool:
    i = 0
    while i < len(segment):
        if segment[i] == "\\":
            i += 2
            continue
        if segment[i] in "*?[":
            return True
        i += 1
    return False
