"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns file text into ordered :class:`Rule` entries.
  A ``#`` token ends the line (inline comment); ``\\#`` escapes a leading ``#``.
- :func:`match_pattern` implements GitHub's pattern syntax: a pattern with no
  ``/`` (other than a trailing one) matches at any depth, otherwise it is
  anchored at the repository root; a trailing ``/`` matches directories only;
  a pattern naming a directory also covers everything beneath it, except that
  a final ``*`` segment only covers direct children; ``*`` and ``?`` never
  cross ``/``; ``**/`` and a trailing ``/**`` span any number of directories.
- :func:`resolve_owner_map` applies last-match-wins precedence to every path.
  Rules with an invalid owner token are skipped entirely, and a matching rule
  without owners leaves the path unowned.
- :func:`audit_codeowners` reports invalid owners, shadowed rules (valid rules
  that match tracked paths but never win), unowned paths, deterministic
  per-owner file counts, and the coverage percentage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "Rule",
    "Issue",
    "AuditReport",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "match_pattern",
    "resolve_owner_map",
    "audit_codeowners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number.

    ``owners`` holds the tokens before any inline comment, verbatim.
    """

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def usable(self) -> bool:
        """A rule takes part in resolution only if all its owners are valid."""
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners` over de-duplicated tracked paths.

    ``owned`` and ``unowned`` partition ``paths`` (both sorted).
    ``owner_counts`` maps each owner to the number of owned files it owns,
    sorted by owner name.  ``coverage`` is ``len(owned) / total`` as an exact
    fraction (``1`` when there are no paths).
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owners_by_path: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    owned: tuple[str, ...] = ()
    unowned: tuple[str, ...] = ()
    owner_counts: Mapping[str, int] = field(default_factory=dict)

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
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for empty, absolute, or repository-escaping paths.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if not path.strip() or posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    parts = [part for part in posix.parts if part != "."]
    if not parts:
        raise ValueError(f"path must name a file: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and full-line comments are skipped.  A token starting with
    ``#`` ends the rule, so ``*.js @js-owner # note`` has owner ``@js-owner``
    and ``*.js # note @x`` has no owners at all.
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


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when the CODEOWNERS ``pattern`` covers repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return False
    anchored = "/" in body or pattern.startswith("/")
    regex = _compile(body, anchored)

    parts = path.split("/")
    # A directory named by the pattern covers its descendants, but a final
    # bare ``*`` segment only covers direct children.
    last_segment = body.rsplit("/", 1)[-1]
    candidates = [] if last_segment == "*" else ["/".join(parts[:end]) for end in range(1, len(parts))]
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


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.usable and match_pattern(rule.pattern, path):
            return rule
    return None


def resolve_owner_map(rules: Iterable[Rule], paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each normalized path to its effective owners (``()`` when unowned)."""
    ordered = tuple(rules)
    result: dict[str, tuple[str, ...]] = {}
    for path in paths:
        normalized = normalize_path(path)
        rule = _winning_rule(ordered, normalized)
        result[normalized] = rule.owners if rule else ()
    return result


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.usable
    ]

    winners: dict[str, Rule] = {}
    owners_by_path: dict[str, tuple[str, ...]] = {}
    owned, unowned = [], []
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        owners_by_path[path] = rule.owners if rule else ()
        (owned if owners_by_path[path] else unowned).append(path)

    counts: dict[str, int] = {}
    for path in owned:
        for owner in owners_by_path[path]:
            counts[owner] = counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.usable:
            continue
        matched = [path for path in paths if match_pattern(rule.pattern, path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return AuditReport(
        rules=rules,
        issues=tuple(issues),
        owners_by_path=owners_by_path,
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=dict(sorted(counts.items())),
    )
