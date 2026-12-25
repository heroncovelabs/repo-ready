"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_ownership`` reports, for a repository file list, the
effective owner of every file, unowned files, dead rules, invalid owner
handles, per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root; otherwise it matches at any depth (``*.js``, ``docs``);
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except a final
  ``*`` segment (``docs/*``) which only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a line holding an invalid owner handle is skipped when
resolving, and a rule with no owners leaves its matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not ``@user``, ``@org/team`` or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return bool(pattern_regex(self.pattern).fullmatch(normalize_path(path)))


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the rule matches no file, or
    ``"shadowed"`` when every file it matches is claimed by the later rules
    listed in ``shadowed_by`` (line numbers).
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`.

    ``assignments`` maps every de-duplicated file (sorted) to its effective
    owners, ``()`` when unowned.  ``owner_counts`` maps each owner (sorted) to
    the number of files it owns.
    """

    rules: tuple[OwnerRule, ...]
    assignments: dict[str, tuple[str, ...]]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]

    @property
    def unowned(self) -> tuple[str, ...]:
        return tuple(path for path, owners in self.assignments.items() if not owners)

    @property
    def owner_counts(self) -> dict[str, int]:
        counts = Counter(owner for owners in self.assignments.values() for owner in owners)
        return dict(sorted(counts.items()))

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        total = len(self.assignments)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.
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
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_regex(pattern: str) -> re.Pattern[str]:
    """Compile a ``CODEOWNERS`` pattern into a regex matched against full paths."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.strip("/")
    body = body.strip("/")
    if not body:
        return re.compile(r"(?!)")

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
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

    if dir_only:
        out.append("/.*")
    elif not (body == "*" or body.endswith("/*")):
        out.append("(?:/.*)?")
    return re.compile("".join(out))


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _effective_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipAudit:
    """Audit ``CODEOWNERS`` text against the repository's ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(normalize_path, files)))

    winners = {path: _effective_rule(rules, path) for path in paths}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead.append(DeadRule(rule, "shadowed", tuple(overriding)))

    return OwnershipAudit(rules, assignments, tuple(dead), invalid)


def _effective_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None
