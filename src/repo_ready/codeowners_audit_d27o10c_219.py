"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` reads ``CODEOWNERS`` text into ordered rules.  Blank
  lines and full-line comments are skipped.  A ``#`` token ends the line, so
  ``*.js @js-owner #note`` has owner ``@js-owner`` and ``#note`` is no owner at
  all.  ``\\#`` escapes a pattern beginning with ``#``.
- :func:`owners_for_path` applies *last match wins*.  Rules with an invalid
  owner token are skipped when resolving, as GitHub does.  A matching rule with
  no owners makes the path unowned.
- :func:`audit_codeowners` resolves every tracked path and reports unowned
  paths, per-owner file counts, coverage, invalid owner handles, shadowed rules
  (they match tracked files but never win one) and unmatched rules (they match
  no tracked file).

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with no ``/`` other than a trailing one matches at any depth; a
  pattern with a ``/`` at the start or in the middle is anchored at the root;
- a trailing ``/`` makes the pattern directory-only: it owns the files beneath
  the directory, not a file of the same name;
- a non-directory pattern owns the path itself and everything beneath a
  matching directory, except that a final ``*`` segment only matches direct
  children (``docs/*`` does not own ``docs/a/b.md``);
- ``*`` and ``?`` never cross ``/``; ``**/`` matches any number of directories
  and a trailing ``/**`` matches everything inside.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "owners_for_path",
    "parse_codeowners",
    "pattern_matches",
]

MAX_USERNAME_LENGTH = 39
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
    def has_invalid_owner(self) -> bool:
        return bool(self.invalid_owners)

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A finding; ``kind`` is ``"invalid-owner"``, ``"shadowed"`` or ``"unmatched"``."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` maps each owner to the number of owned files it wins, and
    is sorted by owner handle.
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
    def coverage_percent(self) -> float:
        """Owned share of tracked files in percent, rounded to 2 places.

        A repository with no tracked files counts as fully covered (100.0).
        """
        if not self.total:
            return 100.0
        return round(100.0 * len(self.owned) / self.total, 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths and paths escaping the repository.
    """
    posix = path.replace("\\", "/")
    if posix.startswith("/") or re.match(r"^[A-Za-z]:", posix):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in posix.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    if not parts:
        raise ValueError(f"empty path: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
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
                break  # inline comment: nothing after it is an owner
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when the CODEOWNERS ``pattern`` owns repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    if dir_only:
        candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    elif body.split("/")[-1] == "*":
        candidates = [path]  # ``docs/*`` owns direct children only
    else:
        candidates = ["/".join(parts[:end]) for end in range(1, len(parts) + 1)]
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


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.has_invalid_owner and rule.matches(path):
            return rule
    return None


def owners_for_path(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under last-match-wins; ``()`` if unowned."""
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if rule.has_invalid_owner
    ]

    owned, unowned = [], []
    owner_counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in rule.owners:
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if rule.has_invalid_owner:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                CodeownersIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners[path] is not rule for path in matched):
            lines = ", ".join(str(n) for n in sorted({winners[p].line for p in matched}))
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
