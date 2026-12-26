"""GitHub ``CODEOWNERS`` parser, path matcher and unowned-file coverage auditor.

Public entry points:

- :func:`parse_codeowners` turns file text into ordered :class:`Rule` objects.
- :func:`effective_owners` applies GitHub's *last match wins* rule to a path.
- :func:`audit_coverage` checks a list of tracked files and reports invalid
  owner handles, shadowed (dead) rules, unowned files, per-owner file counts
  and the coverage percentage.

Pattern semantics (gitignore-style, as used by GitHub):

- a pattern with no ``/`` other than a trailing one matches at any depth;
  otherwise it is anchored to the repository root (a leading ``/`` is dropped);
- a pattern naming a directory (trailing ``/``) owns the files beneath it;
  a directory pattern without a trailing ``/`` also owns everything beneath a
  matching directory, so ``docs`` covers ``docs/a.md``;
- ``*`` and ``?`` never cross ``/``; ``**`` as a whole segment matches any
  number of directories (``**/x``, ``a/**/x``, ``a/**``).

Comments: a token starting with ``#`` ends the line, so
``*.js @js-owner #note`` has the owner ``@js-owner`` and no other owner
token.  Lines whose first token starts with ``#`` are blank.  ``\\#`` escapes
a pattern that begins with a literal ``#``.

A rule with an invalid owner handle is ignored for resolution (as on GitHub)
and reported as an issue.  A valid rule with no owners makes matching files
unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

__all__ = [
    "CoverageReport",
    "Issue",
    "Rule",
    "audit_coverage",
    "effective_owners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/([A-Za-z0-9][A-Za-z0-9_.-]*)$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_OWNER_NAME = 39


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is 1-based."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return _compile_pattern(self.pattern).match(path) is not None


@dataclass(frozen=True)
class Issue:
    """A problem: ``kind`` is ``"invalid-owner"`` or ``"shadowed"``."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps each owner to the number of tracked files it owns, sorted
    by owner name.  ``coverage_percent`` is ``owned / total * 100`` rounded to
    two decimals (``100.0`` when there are no files).
    """

    total: int
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owners: tuple[tuple[str, int], ...]
    issues: tuple[Issue, ...]
    coverage_percent: float
    rules: tuple[Rule, ...] = field(default=(), repr=False)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_OWNER_NAME
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_OWNER_NAME
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path; reject escapes and absolutes."""
    text = path.replace("\\", "/")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    if not parts:
        raise ValueError(f"empty path: {path!r}")
    return "/".join(parts)


def parse_codeowners(text: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        owners: list[str] = []
        tokens: list[str] = []
        for token in raw.split():
            if token.startswith("#"):
                break  # comment: the rest of the line is neither pattern nor owner
            tokens.append(token)
        if not tokens:
            continue
        pattern, *owners = tokens
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.valid and rule.matches(path):
            return rule
    return None


def effective_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_coverage(text: str, tracked_paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against tracked files."""
    rules = parse_codeowners(text)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues: list[Issue] = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.valid
    ]

    winners = {path: _winning_rule(rules, path) for path in paths}
    owned = tuple(p for p in paths if winners[p] is not None and winners[p].owners)
    unowned = tuple(p for p in paths if not (winners[p] is not None and winners[p].owners))

    counts: Counter[str] = Counter()
    for path in owned:
        counts.update(winners[path].owners)  # type: ignore[union-attr]

    for rule in rules:
        if not rule.valid:
            continue
        matched = [p for p in paths if rule.matches(p)]
        if matched and all(winners[p] is not rule for p in matched):
            lines = ", ".join(sorted({str(winners[p].line) for p in matched}))  # type: ignore[union-attr]
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )
    issues.sort(key=lambda i: (i.line, i.kind))

    total = len(paths)
    percent = round(100.0 * len(owned) / total, 2) if total else 100.0
    return CoverageReport(
        total=total,
        owned=owned,
        unowned=unowned,
        owners=tuple(sorted(counts.items())),
        issues=tuple(issues),
        coverage_percent=percent,
        rules=rules,
    )


@lru_cache(maxsize=None)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS pattern to a regex fully matching a repo path."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    last_segment = body.rsplit("/", 1)[-1]
    prefix = "" if anchored else "(?:.*/)?"

    out: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body):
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
    core = "".join(out)

    if dir_only:
        # Directory pattern: owns files strictly beneath a matching directory.
        return re.compile(f"^{prefix}{core}/.+$")
    if last_segment == "*":
        # ``docs/*`` names direct children only, never a deeper directory.
        return re.compile(f"^{prefix}{core}$")
    # Otherwise the pattern names a file or directory; everything beneath a
    # matching directory is owned too.
    return re.compile(f"^{prefix}{core}(?:/.*)?$")
