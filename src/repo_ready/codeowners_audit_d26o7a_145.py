"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` reads ``CODEOWNERS`` text into ordered rules.
  Blank lines and comments are skipped.  A token starting with ``#`` begins an
  inline comment that runs to the end of the line, so ``*.js @js #note`` has
  the owner ``@js`` and nothing else.  ``\\#`` escapes a pattern beginning
  with ``#``.
- :func:`effective_owners` applies GitHub's *last match wins* precedence.
  Rules with malformed owner handles are skipped entirely, as GitHub does.
- :func:`audit_codeowners` reports unowned tracked files, shadowed dead rules,
  and invalid owner handles, plus deterministic per-owner file counts and the
  coverage percentage.

Pattern semantics (gitignore-style subset used by CODEOWNERS):

- a pattern with no ``/`` other than a trailing one matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` makes the pattern match directories only, so it owns
  everything beneath them;
- a pattern naming a directory owns everything beneath it, except that a
  final ``/*`` segment only matches direct children of that directory;
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
  and a trailing ``/**`` matches everything beneath.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "effective_owners",
    "is_valid_owner",
    "parse_codeowners",
    "pattern_matches",
]

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One CODEOWNERS pattern line.  ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither a user, a team, nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed-rule"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths.  ``owner_counts`` maps each owner that is effective for at least one
    tracked file to the number of files it owns, sorted by owner.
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
    def coverage_percent(self) -> float:
        """Share of tracked files with an effective owner, 0–100, two decimals.

        A repository with no tracked files counts as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100.0 * len(self.owned) / self.total, 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked file is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Owner tokens are kept verbatim so that invalid ones can be reported.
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
                break  # inline comment: the remainder of the line is ignored
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def effective_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches, or when the winning rule names
    no owners (which clears ownership).
    """
    rule = _winning_rule(tuple(rules), _normalize_path(path))
    return rule.owners if rule else ()


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    return _matcher(pattern).search(_normalize_path(path)) is not None


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit CODEOWNERS text against the repository's tracked files.

    * every rule with malformed owner handles yields an ``invalid-owner`` issue;
    * a valid rule that matches tracked files but wins for none of them,
      because later rules always override it, yields a ``shadowed-rule`` issue;
    * tracked files with no effective owner are listed in ``unowned``.
    """
    rules = parse_codeowners(content)
    paths = sorted({_normalize_path(path) for path in tracked_paths})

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
    owner_counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule | None] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            for owner in winner.owners:
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if pattern_matches(rule.pattern, path)]
        if matched and all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched if winners[path]})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed-rule",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(owner_counts.items())),
    )


def _normalize_path(path: str) -> str:
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or re.match(r"^[A-Za-z]:", path):
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and pattern_matches(rule.pattern, path):
            return rule
    return None


_matcher_cache: dict[str, re.Pattern[str]] = {}


def _matcher(pattern: str) -> re.Pattern[str]:
    """Compile ``pattern`` to a regex searched against a normalized path.

    The regex is anchored so that it must match either the whole path (for
    file patterns) or a leading run of whole directory segments (so that a
    directory pattern owns its contents).
    """
    cached = _matcher_cache.get(pattern)
    if cached is not None:
        return cached

    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    anchored = pattern.startswith("/") or "/" in body

    glob = _glob_to_regex(body) if body else None
    if glob is None:
        compiled = re.compile(r"(?!)")  # matches nothing
    else:
        prefix = "" if anchored else "(?:.*/)?"
        direct_child_only = body.endswith("/*")
        if dir_only:
            # Only directory ancestors count: "name/" never owns a file "name".
            tail = "/.*"
        elif direct_child_only:
            tail = ""
        else:
            tail = "(?:/.*)?"
        compiled = re.compile(rf"^{prefix}{glob}{tail}$")
    _matcher_cache[pattern] = compiled
    return compiled


def _glob_to_regex(body: str) -> str | None:
    out: list[str] = []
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
    return "".join(out) or None
