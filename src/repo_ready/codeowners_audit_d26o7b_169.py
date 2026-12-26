"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`Rule` objects. Blank lines and comment lines are skipped. An
  unescaped ``#`` token starts an inline comment that runs to the end of the
  line, so ``*.js @js-owner #note`` has owner ``@js-owner`` only. ``\\#``
  escapes a pattern that starts with ``#``.
- :func:`match_rule` implements the gitignore-style subset GitHub uses:
  a pattern without a ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root; a trailing ``/`` restricts
  the pattern to directories (everything beneath them is matched); ``*`` and
  ``?`` never cross ``/``; ``**/`` matches zero or more directories and a
  trailing ``/**`` matches everything inside. A final ``*`` segment below a
  directory (``docs/*``) matches direct children only.
- :func:`resolve_owners` applies *last match wins*. Rules with an invalid owner
  token are ignored entirely, as GitHub does; a rule with no owners clears
  ownership of the paths it wins.
- :func:`audit_codeowners` reports invalid owners, dead rules (``shadowed``:
  matches tracked files but always overridden; ``unmatched``: matches no
  tracked file), unowned files, per-owner file counts and the coverage
  percentage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "AuditReport",
    "Issue",
    "Rule",
    "audit_codeowners",
    "is_valid_owner",
    "match_rule",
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
    """One ``pattern owner...`` line. ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def valid(self) -> bool:
        """A rule with an invalid owner token is ignored when resolving."""
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (dead: matches tracked files
    but every one is overridden by a later rule) or ``"unmatched"`` (dead: matches
    no tracked file).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    ``owners_by_file`` maps every tracked path (sorted) to its effective owners
    (empty tuple when unowned). ``owner_counts`` maps each owner to the number of
    tracked files it owns (a file with several owners counts for each), sorted by
    owner. ``coverage_percent`` is ``owned / total * 100`` rounded to 2 decimals,
    or ``100.0`` when there are no tracked files.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owners_by_file: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def files(self) -> tuple[str, ...]:
        return tuple(self.owners_by_file)

    @property
    def owned(self) -> tuple[str, ...]:
        return tuple(p for p, owners in self.owners_by_file.items() if owners)

    @property
    def unowned(self) -> tuple[str, ...]:
        return tuple(p for p, owners in self.owners_by_file.items() if not owners)

    @property
    def owner_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for owners in self.owners_by_file.values():
            for owner in owners:
                counts[owner] = counts.get(owner, 0) + 1
        return dict(sorted(counts.items()))

    @property
    def coverage_percent(self) -> float:
        total = len(self.owners_by_file)
        if not total:
            return 100.0
        return round(100 * len(self.owned) / total, 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths that leave the repository.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    result = posix.as_posix()
    if result in ("", "."):
        raise ValueError(f"path must name a file: {path!r}")
    return result


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules, in file order."""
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


def match_rule(rule: Rule, path: str) -> bool:
    """Return ``True`` when ``rule``'s pattern matches repository file ``path``."""
    return _matches(rule.pattern, normalize_path(path))


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` under last-match-wins.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    path = normalize_path(path)
    for rule in reversed(tuple(rules)):
        if rule.valid and _matches(rule.pattern, path):
            return rule.owners
    return ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.valid
    ]

    winners: dict[str, Rule | None] = {}
    for path in paths:
        winners[path] = None
        for rule in reversed(rules):
            if rule.valid and _matches(rule.pattern, path):
                winners[path] = rule
                break

    owners_by_file = {
        path: (winners[path].owners if winners[path] else ()) for path in paths
    }

    for rule in rules:
        if not rule.valid:
            continue
        matched = [p for p in paths if _matches(rule.pattern, p)]
        if not matched:
            issues.append(
                Issue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners[p] is not rule for p in matched):
            overriding = {winners[p].line for p in matched if winners[p] is not None}
            lines = ", ".join(str(line) for line in sorted(overriding))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return AuditReport(rules, tuple(issues), owners_by_file)


def _matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    core = body.strip("/")
    if not core:
        return False
    anchored = body.startswith("/") or "/" in core
    regex = _compile(core, anchored)

    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    elif core.endswith("/*"):
        # ``docs/*`` owns direct children only, not whole subdirectories.
        candidates = [path]
    else:
        candidates = [*ancestors, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(core: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(core):
        if core.startswith("**/", i) and (i == 0 or core[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif core.startswith("**", i) and i + 2 == len(core) and core[i - 1 : i] == "/":
            out.append(".*")
            i += 2
        elif core[i] == "*":
            out.append("[^/]*")
            i += 1
        elif core[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(core[i]))
            i += 1
    return re.compile("".join(out))
