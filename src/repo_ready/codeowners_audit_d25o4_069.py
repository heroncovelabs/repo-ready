"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_owners`` applies GitHub's *last match wins* precedence to one path,
and ``audit_ownership`` resolves a whole file list, reporting unowned paths,
dead (fully shadowed) rules, invalid owner handles, per-owner file counts and
the coverage percentage.

Supported pattern syntax (the gitignore subset GitHub honours):

- ``#`` starts a comment, either on its own line or after the owners;
- a pattern without an inner ``/`` matches at any depth (unanchored), while a
  leading or inner ``/`` anchors it at the repository root;
- a trailing ``/`` or a plain directory name owns everything beneath it,
  whereas a final ``/*`` (``docs/*``) owns direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in self.pattern.rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team`` or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        regex = _compile(self.pattern, self.anchored)
        path = path.strip("/")
        if self.pattern.endswith("/*"):
            # ``docs/*`` owns direct children only, not nested directories.
            return bool(regex.fullmatch(path))
        parts = path.split("/")
        prefixes = ("/".join(parts[:end]) for end in range(1, len(parts) + 1))
        return any(regex.fullmatch(prefix) for prefix in prefixes)


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``owners_by_path`` maps every de-duplicated path (sorted) to its effective
    owners, ``()`` when unowned.  ``dead_rules`` are valid rules that match at
    least one path but are overridden by later rules for all of them.
    ``owner_counts`` is sorted by descending count, then owner name.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned paths as a percentage rounded to 2 places."""
        total = len(self.owners_by_path)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return bool(_USER_RE.match(token) or _TEAM_RE.match(token) or _EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order, skipping comments."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split("#", 1)[0].split()
        if tokens:
            rules.append(OwnerRule(number, tokens[0], tuple(tokens[1:])))
    return tuple(rules)


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), path)
    return rule.owners if rule else ()


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Resolve owners for ``paths`` and audit the ``CODEOWNERS`` ``content``."""
    rules = parse_codeowners(content)
    files = sorted({path.strip("/") for path in paths})

    winners = {path: _winning_rule(rules, path) for path in files}
    owners_by_path = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)

    winning_rules = {rule for rule in winners.values() if rule}
    dead_rules = tuple(
        rule
        for rule in rules
        if not rule.invalid_owners
        and rule not in winning_rules
        and any(rule.matches(path) for path in files)
    )

    invalid = tuple((rule.line, owner) for rule in rules for owner in rule.invalid_owners)

    counts = Counter(owner for owners in owners_by_path.values() for owner in owners)
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return OwnershipReport(owners_by_path, unowned, dead_rules, invalid, owner_counts)


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _compile(pattern: str, anchored: bool) -> re.Pattern[str]:
    """Translate ``pattern`` into a regex matched against a path or its prefixes."""
    body = pattern.strip("/")
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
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
    return re.compile("".join(out))
