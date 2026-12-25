"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

The module is self-contained (standard library only).  It parses
``CODEOWNERS`` text into ordered rules, resolves the effective owners of
repository paths with GitHub's *last matching rule wins* semantics, and audits
a list of tracked files.

Pattern syntax (gitignore-style subset used by GitHub):

* A pattern without a ``/`` (other than a trailing one) matches at any depth;
  a pattern containing a ``/`` in its body, or starting with ``/``, is anchored
  at the repository root.
* A trailing ``/`` makes the pattern match directories only, i.e. everything
  beneath them.
* A pattern naming a directory also owns everything beneath it.  A final ``*``
  segment (``docs/*``) matches direct children only.
* ``*`` and ``?`` never cross ``/``.  ``**/`` (leading or in the middle) and a
  trailing ``/**`` span any number of directories.
* ``\\#`` escapes a pattern that starts with ``#``.

Owner tokens must be ``@user``, ``@org/team`` or an email address.  As on
GitHub, a rule with an invalid owner is ignored when resolving owners, and a
rule with no owners makes the paths it wins for unowned.

Public API: :class:`CodeownersRule`, :class:`CodeownersIssue`,
:class:`CodeownersAudit`, :func:`is_valid_owner`, :func:`parse_codeowners`,
:func:`match_pattern`, :func:`resolve_owners`, :func:`audit_codeowners`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "match_pattern",
    "parse_codeowners",
    "resolve_file_owners",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address.

    Non-string input is invalid.  A user name may be at most 39 characters.
    """
    if not isinstance(token, str) or not token:
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """Return ``True`` when every owner token of the rule is valid."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` or ``"empty-owners"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated tracked paths (both
    sorted).  ``owner_counts`` maps each owner to the number of owned paths it
    wins, sorted by owner.  ``coverage`` is ``len(owned) / total`` as an exact
    fraction, and ``1`` when there are no tracked paths.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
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
    def coverage_percent(self) -> Fraction:
        """Return ``coverage`` as an exact percentage (``100 * coverage``)."""
        return self.coverage * 100

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def _normalise_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without ``./`` or leading ``/``."""
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    cleaned = path.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned:
        raise ValueError("path must not be empty")
    return cleaned


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped; a token starting with ``#``
    ends the line.  Owner tokens are kept verbatim so invalid ones can be
    reported by the audit.  Raises ``TypeError`` for non-string input.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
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


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when a CODEOWNERS ``pattern`` matches repository ``path``.

    ``path`` is a relative POSIX file path.  Patterns are matched against the
    path itself and against every ancestor directory of it, so a directory
    pattern also owns its contents.
    """
    if not isinstance(pattern, str) or not pattern:
        return False
    path = _normalise_path(path)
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
        # A final "*" segment only matches direct children, never a directory.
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


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``; invalid rules are ignored."""
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no
    owners.
    """
    rule = _winning_rule(tuple(rules), _normalise_path(path))
    return rule.owners if rule else ()


def resolve_file_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return ``{path: owners}`` for every path in ``paths``, sorted by path.

    Paths are normalised and de-duplicated; each value follows the rules of
    :func:`resolve_owners` (``()`` when unowned).
    """
    rule_tuple = tuple(rules)
    result: dict[str, tuple[str, ...]] = {}
    for path in sorted({_normalise_path(p) for p in paths}):
        rule = _winning_rule(rule_tuple, path)
        result[path] = rule.owners if rule else ()
    return result


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths.

    * Each rule with malformed owner tokens yields an ``invalid-owner`` issue
      and is ignored when resolving owners.
    * A valid rule with no owners yields an ``empty-owners`` issue; the paths
      it wins for are unowned.
    * A valid rule that matches tracked paths but never wins for any of them,
      because later rules always override it, yields a ``shadowed`` issue.

    Paths are de-duplicated and sorted.  ``owner_counts`` gives, per owner, the
    number of owned paths whose winning rule lists that owner.
    """
    rules = parse_codeowners(content)
    paths = sorted({_normalise_path(p) for p in tracked_paths})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]
    issues += [
        CodeownersIssue(rule.line, "empty-owners", f"{rule.pattern}: rule has no owners")
        for rule in rules
        if rule.is_valid and not rule.owners
    ]

    owned, unowned = [], []
    counts: Counter[str] = Counter()
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            counts.update(rule.owners)
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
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
    owner_counts = {owner: counts[owner] for owner in sorted(counts)}
    return CodeownersAudit(
        rules,
        tuple(issues),
        tuple(owned),
        tuple(unowned),
        owner_counts,
    )
