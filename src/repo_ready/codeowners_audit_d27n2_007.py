"""GitHub ``CODEOWNERS`` parser, path matcher and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`CodeownersRule`
  entries.  Blank lines and comment lines are skipped.  A ``#`` that starts a
  token ends the line, so ``*.js @js-owner #note`` has owner ``@js-owner`` only;
  the trailing comment is neither a valid nor an invalid owner.  ``\\#`` escapes
  a pattern that starts with ``#``.
- :func:`resolve_owners` applies GitHub's *last match wins* rule to one path.
  Lines with an invalid owner token are skipped entirely, as GitHub does.
- :func:`audit_codeowners` reports invalid owner tokens, shadowed (dead) rules,
  unowned tracked paths, deterministic per-owner file counts and coverage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath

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
        """Owner tokens that are not a ``@user``, ``@org/team`` or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def usable(self) -> bool:
        """``True`` when the rule can take part in resolution (no invalid owner)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return _matches(self.pattern, normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.  A ``shadowed`` rule
    matches tracked paths but later rules override it for every one of them,
    so it is dead.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated tracked paths (both
    sorted).  ``owner_counts`` lists ``(owner, files)`` sorted by owner; a file
    with several owners counts once for each of them.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...] = field(default=())

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        """Exact share of tracked paths with an owner (``1`` when there are none)."""
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned), self.total)

    @property
    def coverage_percent(self) -> float:
        """Coverage as a percentage rounded to two decimals."""
        return round(float(self.coverage * 100), 2)

    @property
    def dead_rules(self) -> tuple[CodeownersRule, ...]:
        """Rules reported as shadowed."""
        shadowed = {issue.line for issue in self.issues if issue.kind == "shadowed"}
        return tuple(rule for rule in self.rules if rule.line in shadowed)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Owner tokens are kept verbatim so invalid ones can be reported by the audit.
    A ``#`` token after the pattern starts a comment; the rest of the line is
    ignored and produces no owner at all.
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
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last usable rule matching ``path`` (last match wins), if any."""
    normalized = normalize_path(path)
    for rule in reversed(tuple(rules)):
        if rule.usable and rule.matches(normalized):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the winning rule.

    Returns ``()`` when no usable rule matches or the winning rule has no owners.
    """
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.usable
    ]

    owned, unowned = [], []
    winners: dict[str, CodeownersRule] = {}
    counts: dict[str, int] = {}
    for path in paths:
        rule = winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in sorted(set(rule.owners)):
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.usable:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules,
        tuple(issues),
        tuple(owned),
        tuple(unowned),
        tuple(sorted(counts.items())),
    )


def _matches(pattern: str, path: str) -> bool:
    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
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
