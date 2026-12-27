"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered rules.
  Blank lines and comment-only lines are skipped.  A token starting with ``#``
  begins a comment that runs to the end of the line, so ``*.js @js #note``
  has owner ``@js`` and ``*.js #note @js`` has no owners at all.  ``\\#``
  escapes a pattern starting with ``#``.
- :func:`resolve_owners` applies *last match wins*: the last rule whose
  pattern matches the path decides the owners.  Rules with an invalid owner
  token are ignored entirely (as on GitHub); a winning rule with no owners
  leaves the path unowned.
- :func:`audit_repository` reports invalid owner handles, shadowed (dead)
  rules, unowned paths, deterministic per-owner file counts, and coverage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with a ``/`` before its last character is anchored at the
  repository root; otherwise it matches at any depth (``*.py``);
- a leading ``/`` is dropped after anchoring; a trailing ``/`` makes the
  pattern directory-only, so it owns the files beneath matching directories;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` segment only matches direct children (``docs/*``);
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
  and a trailing ``/**`` matches everything below.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from posixpath import normpath

MAX_OWNER_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/([A-Za-z0-9][A-Za-z0-9_.-]*)$")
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
        """A rule is usable for resolution only when all its owners are valid."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_repository`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (a rule that matches
    tracked files but never wins for any of them), or ``"unowned"`` (one
    issue per unowned path, with ``line`` 0 and ``message`` = the path).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_repository`.

    ``owned`` and ``unowned`` partition the de-duplicated tracked paths, both
    sorted.  ``owner_counts`` maps each owner appearing in an effective rule to
    the number of tracked files it owns, sorted by owner name.  ``coverage`` is
    the exact owned fraction (``1`` when there are no paths).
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
        return len(token) - 1 <= MAX_OWNER_NAME_LENGTH
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= MAX_OWNER_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a clean repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    posix = path.replace("\\", "/")
    if posix.startswith("/") or re.match(r"^[A-Za-z]:", posix):
        raise ValueError(f"path must be repository-relative: {path!r}")
    cleaned = normpath(posix)
    if cleaned == ".." or cleaned.startswith("../"):
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return "" if cleaned == "." else cleaned


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = []
        for token in raw.split():
            if token.startswith("#"):
                break  # inline comment: nothing after it is an owner
            tokens.append(token)
        if not tokens:
            continue
        pattern, *owners = tokens
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` owns repository file ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/") if dir_only else body
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Ancestor directories: a pattern naming a directory owns what is beneath it.
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if body.endswith("/*"):
        ancestors = []  # "docs/*" only owns direct children
    candidates = ancestors if dir_only else ancestors + [path]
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


def resolve_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the winning rule for ``path`` (last valid matching rule)."""
    rule_list = tuple(rules)
    clean = normalize_path(path)
    for rule in reversed(rule_list):
        if rule.is_valid and rule.matches(clean):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return effective owners of ``path``; ``()`` when unowned."""
    rule = resolve_rule(rules, path)
    return rule.owners if rule else ()


def audit_repository(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths} - {""})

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
    winners: dict[str, CodeownersRule | None] = {}
    for path in paths:
        winner = resolve_rule(rules, path)
        winners[path] = winner
        if winner and winner.owners:
            owned.append(path)
            for owner in sorted(set(winner.owners)):
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)
            issues.append(CodeownersIssue(0, "unowned", path))

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[p].line for p in matched if winners[p] is not None})
            lines = ", ".join(str(n) for n in overriding)
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    order = {"invalid-owner": 0, "shadowed": 1, "unowned": 2}
    issues.sort(key=lambda i: (i.line, order[i.kind], i.message))
    return CodeownersAudit(
        rules,
        tuple(issues),
        tuple(owned),
        tuple(unowned),
        dict(sorted(owner_counts.items())),
    )
