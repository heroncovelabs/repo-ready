"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Public API:

- :func:`parse_codeowners` turns CODEOWNERS text into ordered
  :class:`CodeownersRule` objects.  Full-line comments and inline comments
  (a ``#`` at the start of a line or preceded by whitespace) are removed, so
  ``*.js @js-owner #note`` has owners ``("@js-owner",)``.
- :func:`pattern_matches` implements GitHub's pattern semantics:

  * a pattern containing a ``/`` (other than a trailing one) is anchored to the
    repository root; otherwise it matches at any depth;
  * a trailing ``/`` makes the pattern directory-only;
  * a pattern naming a directory also owns everything beneath it, but a final
    ``*`` segment only matches direct children;
  * ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

- :func:`resolve_owners` applies *last match wins*.  A rule with an invalid
  owner token is skipped (as GitHub does) and reported by the audit.
- :func:`audit_codeowners` resolves a repository file list and reports unowned
  files, dead/shadowed rules, invalid owner handles, per-owner file counts and
  the coverage percentage.  All output is sorted, so results are deterministic.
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
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9_.-]+$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_USERNAME_MAX = 39


@dataclass(frozen=True)
class CodeownersRule:
    """One effective ``pattern owner...`` line; ``line`` is 1-based."""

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
class CodeownersIssue:
    """A finding.  ``kind`` is ``"invalid-owner"``, ``"shadowed"`` or ``"dead"``.

    ``shadowed`` means the rule matches tracked files but every one of them is
    taken by a later rule; ``dead`` means it matches no tracked file at all.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owner_counts`` is a sorted tuple of ``(owner, file_count)``; a file with
    several owners counts once for each.  ``coverage_percent`` is the share of
    files that have at least one effective owner, rounded to two decimals
    (``100.0`` when there are no files).
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    file_owners: dict[str, tuple[str, ...]] = field(default_factory=dict)
    owned: tuple[str, ...] = ()
    unowned: tuple[str, ...] = ()
    owner_counts: tuple[tuple[str, int], ...] = ()
    coverage_percent: float = 100.0

    @property
    def total_files(self) -> int:
        return len(self.owned) + len(self.unowned)


def is_valid_owner(token: str) -> bool:
    """Return True for ``@user``, ``@org/team`` or an email address."""
    if token.startswith("@") and "/" not in token:
        return len(token) - 1 <= _USERNAME_MAX and bool(_USER_RE.match(token))
    if token.startswith("@"):
        return bool(_TEAM_RE.match(token))
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path without leading ``./`` or ``/``."""
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def _strip_comment(line: str) -> str:
    for idx, ch in enumerate(line):
        if ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx]
    return line


def parse_codeowners(text: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order (last one wins)."""
    rules: list[CodeownersRule] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        tokens = _strip_comment(raw).split()
        if not tokens:
            continue
        rules.append(CodeownersRule(lineno, tokens[0], tuple(tokens[1:])))
    return tuple(rules)


def _segment_regex(segment: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(segment):
        ch = segment[i]
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[":
            end = segment.find("]", i + 1)
            if end == -1:
                out.append(re.escape(ch))
            else:
                body = segment[i + 1 : end]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = end
        else:
            out.append(re.escape(ch))
        i += 1
    return "".join(out)


def _body_regex(pattern: str) -> str:
    """Translate the (already anchored-stripped) pattern body to a regex."""
    parts = pattern.split("/")
    out: list[str] = []
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        if part == "**":
            if last:
                out.append(".*")
            else:
                out.append("(?:.*/)?")
            continue
        if not last:
            out.append(_segment_regex(part) + "/")
        else:
            out.append(_segment_regex(part))
    return "".join(out)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return True when CODEOWNERS ``pattern`` owns repository ``path``."""
    path = normalize_path(path)
    if not path:
        return False
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = _body_regex(body)
    prefix = r"^" if anchored else r"^(?:.*/)?"
    full = re.compile(prefix + regex + r"$")
    # A pattern whose final segment is a wildcard only matches the entries it
    # names directly; otherwise naming a directory owns everything beneath it.
    last_segment = body.split("/")[-1]
    inherits = "*" not in last_segment and "?" not in last_segment and "[" not in last_segment

    segments = path.split("/")
    if not dir_only and full.match(path):
        return True
    # Ancestor directories that match the pattern own everything beneath them.
    if inherits:
        for end in range(1, len(segments)):
            if full.match("/".join(segments[:end])):
                return True
    return False


def resolve_owners(
    rules: Iterable[CodeownersRule], path: str
) -> tuple[CodeownersRule | None, tuple[str, ...]]:
    """Return ``(winning_rule, owners)`` for ``path`` using last match wins.

    Rules with invalid owner tokens are skipped.  ``winning_rule`` is ``None``
    when no valid rule matches; owners are empty when the winner has none.
    """
    winner: CodeownersRule | None = None
    for rule in rules:
        if rule.is_valid and pattern_matches(rule.pattern, path):
            winner = rule
    if winner is None:
        return None, ()
    return winner, winner.owners


def audit_codeowners(text: str, files: Iterable[str]) -> CodeownersAudit:
    """Audit CODEOWNERS ``text`` against the repository file list ``files``."""
    rules = parse_codeowners(text)
    paths = sorted({normalize_path(f) for f in files if normalize_path(f)})

    issues: list[CodeownersIssue] = []
    for rule in rules:
        for bad in rule.invalid_owners:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "invalid-owner",
                    f"invalid owner {bad!r} in rule for {rule.pattern!r}",
                )
            )

    valid_rules = [r for r in rules if r.is_valid]
    winners: dict[str, CodeownersRule | None] = {}
    file_owners: dict[str, tuple[str, ...]] = {}
    owned: list[str] = []
    unowned: list[str] = []
    counts: dict[str, int] = {}
    for path in paths:
        winner, owners = resolve_owners(valid_rules, path)
        winners[path] = winner
        if owners:
            owned.append(path)
            file_owners[path] = owners
            for owner in owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)
            file_owners[path] = ()

    # Dead / shadowed analysis over valid rules only.
    effective_ids = {id(w) for w in winners.values() if w is not None}
    for index, rule in enumerate(valid_rules):
        if id(rule) in effective_ids:
            continue
        matched = [p for p in paths if pattern_matches(rule.pattern, p)]
        if matched:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"rule for {rule.pattern!r} is shadowed by later rules for all "
                    f"{len(matched)} matching file(s)",
                )
            )
        else:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "dead",
                    f"rule for {rule.pattern!r} matches no tracked file",
                )
            )
    issues.sort(key=lambda i: (i.line, i.kind, i.message))

    total = len(paths)
    coverage = round(100.0 * len(owned) / total, 2) if total else 100.0
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        file_owners=file_owners,
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=coverage,
    )
