"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file auditor.

- :func:`parse_codeowners` turns the file text into ordered :class:`Rule` objects.
  Full-line comments and blank lines are skipped.  A token starting with ``#``
  ends the rule line, so ``*.js @js-owner #note`` yields owner ``@js-owner``
  only; ``\\#`` escapes a pattern that starts with a literal ``#``.
- :func:`resolve_owners` applies GitHub's *last match wins* precedence to one
  repository-relative path.
- :func:`audit_codeowners` resolves every tracked file and reports unowned
  files, invalid owner handles, and shadowed (dead) rules, plus deterministic
  per-owner file counts and the coverage percentage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern without a ``/`` other than a trailing one matches at any depth;
  any other pattern is anchored at the repository root (``/build``,
  ``docs/api``);
- a trailing ``/`` restricts the pattern to directories, which own everything
  beneath them (``docs/`` owns ``docs/a/b.md``);
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more leading
  directories, and a trailing ``/**`` matches everything below;
- a final ``/*`` segment (``docs/*``) matches direct children only.

Owner handles must be ``@user``, ``@org/team`` or an email address.  As on
GitHub, a rule containing an invalid owner is reported and skipped during
resolution, so an earlier rule may apply to its paths instead.  A valid rule
with no owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "Rule",
    "audit_codeowners",
    "is_valid_owner",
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
        """Owner tokens that are not a valid user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """``True`` when every owner token is valid (the rule may apply)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return _matches(self.pattern, normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned_paths`` and ``unowned_paths`` partition the de-duplicated tracked
    files (both sorted).  ``owner_file_counts`` maps each owner to the number
    of owned files it is effective for (a file with two owners counts for
    both), in sorted owner order.  ``coverage`` is the exact owned fraction
    (``1`` when there are no files); ``coverage_percent`` is that fraction as a
    percentage rounded to two decimals.
    """

    rules: tuple[Rule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned_paths: tuple[str, ...]
    unowned_paths: tuple[str, ...]
    owner_file_counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.owned_paths) + len(self.unowned_paths)

    @property
    def coverage(self) -> Fraction:
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned_paths), self.total)

    @property
    def coverage_percent(self) -> float:
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every file is owned."""
        return not self.issues and not self.unowned_paths


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Backslashes become ``/``; ``.`` and empty segments are dropped.  Absolute
    paths and paths containing ``..`` raise ``ValueError``.
    """
    text = path.replace("\\", "/")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    if not parts:
        raise ValueError(f"empty repository path: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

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
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no
    owners.
    """
    winner = _winning_rule(tuple(rules), normalize_path(path))
    return winner.owners if winner else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files.

    - Each rule with malformed owner tokens yields an ``invalid-owner`` issue.
    - A valid rule that matches tracked files but never wins for any of them
      yields a ``shadowed`` issue.  Rules matching no tracked file are not
      reported.
    """
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths})

    issues: list[CodeownersIssue] = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    winners: dict[str, Rule | None] = {path: _winning_rule(rules, path) for path in paths}
    owned = [path for path in paths if winners[path] and winners[path].owners]
    unowned = [path for path in paths if not (winners[path] and winners[path].owners)]

    owner_counts: dict[str, int] = {}
    for path in owned:
        for owner in winners[path].owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if _matches(rule.pattern, path)]
        if matched and all(winners[path] is not rule for path in matched):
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
        owned_paths=tuple(owned),
        unowned_paths=tuple(unowned),
        owner_file_counts={owner: owner_counts[owner] for owner in sorted(owner_counts)},
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.is_valid and _matches(rule.pattern, path):
            return rule
    return None


def _matches(pattern: str, path: str) -> bool:
    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Every proper directory prefix of the path: matching one owns its subtree.
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if body.endswith("/*"):
        candidates = []  # ``docs/*`` owns direct children only, not subtrees.
    if not dir_only:
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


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
