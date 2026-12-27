"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`CodeownersRule`
  entries. Blank lines and comments are skipped. A ``#`` that starts a token
  after the pattern ends the line, so ``*.js @js-owner #note`` has the single
  owner ``@js-owner``. ``\\#`` escapes a pattern starting with ``#``.
- :func:`match_pattern` implements the gitignore-style subset GitHub uses: a
  pattern without a ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root; a trailing ``/`` matches
  directories only; a pattern naming a directory also covers everything below
  it, except that a final ``*`` segment only matches direct children; ``*`` and
  ``?`` never cross ``/``; ``**`` spans any number of directories.
- :func:`resolve_owners` applies *last match wins*. A rule with an invalid
  owner token is skipped entirely (as GitHub does); a rule with no owners
  makes the paths it wins unowned.
- :func:`audit_codeowners` reports invalid owner handles, dead rules (shadowed
  or matching no tracked path), unowned paths, per-owner file counts, and the
  coverage percentage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line.

    ``line`` is the 1-based line number. ``owners`` holds the owner tokens in
    file order with exact duplicates (ignoring case) removed.
    """

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are not a ``@user``, ``@org/team``, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """``True`` when every owner token is valid; only valid rules apply."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """``True`` when the rule's pattern matches the normalized ``path``."""
        return match_pattern(self.pattern, normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is one of ``"invalid-owner"`` (malformed owner handle),
    ``"shadowed"`` (matches tracked paths but every one is won by a later
    rule), or ``"unmatched"`` (matches no tracked path). Both dead-rule kinds
    describe rules that can never take effect.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths. ``owner_counts`` maps each owner (lower-cased handle, sorted by
    key) to the number of owned files it covers; each file counts once per
    owner.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        """Exact owned share of tracked paths; ``1`` when there are none."""
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned), self.total)

    @property
    def coverage_percent(self) -> float:
        """Coverage as a percentage rounded to two decimal places."""
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path, e.g. ``./a\\b`` -> ``a/b``.

    Raises ``ValueError`` for empty paths or paths containing ``..``.
    """
    parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"not a repository-relative path: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break
            head, hash_, _ = token.partition("#")
            if head and _lower_unique(head, owners):
                owners.append(head)
            if hash_:
                break
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def _lower_unique(token: str, seen: list[str]) -> bool:
    return all(token.lower() != other.lower() for other in seen)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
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
        if rule.invalid_owners
    ]

    winners: dict[str, CodeownersRule] = {}
    owned, unowned = [], []
    owner_counts: dict[str, int] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in {owner.lower() for owner in rule.owners}:
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "unmatched",
                    f"{rule.pattern}: matches no tracked path",
                )
            )
        elif all(winners[path] is not rule for path in matched):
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
    counts = {owner: owner_counts[owner] for owner in sorted(owner_counts)}
    return CodeownersAudit(rules, tuple(issues), tuple(owned), tuple(unowned), counts)


def match_pattern(pattern: str, path: str) -> bool:
    """``True`` when CODEOWNERS ``pattern`` covers the normalized ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return False

    regex = _compile(body, anchored)
    parts = path.split("/")
    directories = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = directories
    elif body.split("/")[-1] == "*":
        # ``docs/*`` covers direct children only, not whole subdirectories.
        candidates = [path]
    else:
        candidates = directories + [path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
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
