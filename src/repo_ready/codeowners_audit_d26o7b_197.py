"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file text into ordered :class:`CodeownersRule`
entries; ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path; ``audit_codeowners`` resolves a whole repository file list and
reports unowned paths, dead (shadowed) rules, invalid owner handles, per-owner
file counts, and the coverage percentage.

Supported pattern syntax (the gitignore subset GitHub honours):

- ``#`` starts a comment, either on its own line or after the owners;
  ``\\#`` escapes a pattern that begins with ``#``;
- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a line with an invalid owner handle is ignored when resolving,
and a matching rule with no owners leaves the path unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)
    _dir_only: bool = field(init=False, repr=False, compare=False)
    _children_only: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        body = self.pattern[1:] if self.pattern.startswith("\\#") else self.pattern
        dir_only = body.endswith("/")
        anchored = body.startswith("/") or "/" in body.rstrip("/")
        body = body.strip("/")
        object.__setattr__(self, "_regex", _compile(body, anchored))
        object.__setattr__(self, "_dir_only", dir_only)
        object.__setattr__(self, "_children_only", body == "*" or body.endswith("/*"))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        parts = normalize_path(path).split("/")
        candidates = []
        if not self._children_only:
            candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
        if not self._dir_only:
            candidates.append("/".join(parts))
        return any(self._regex.fullmatch(candidate) for candidate in candidates)


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owners`` maps every de-duplicated path (sorted) to its effective owners;
    ``unowned`` lists the paths without owners; ``dead_rules`` are valid rules
    that match at least one path but are always overridden by later rules;
    ``owner_file_counts`` maps each owner (sorted) to the number of paths it
    owns; ``coverage_percent`` is the owned share of paths rounded to two
    decimals, and ``100.0`` for an empty file list.
    """

    rules: tuple[CodeownersRule, ...]
    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` with ``/`` separators and no leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def parse_codeowners(text: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped, and a token starting with ``#``
    ends the owner list.  Owner handles are kept verbatim so that invalid ones
    can be reported.
    """
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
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


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(text: str, paths: Iterable[str]) -> CodeownersAudit:
    """Resolve ownership of ``paths`` under the ``CODEOWNERS`` ``text``."""
    rules = parse_codeowners(text)
    files = sorted({normalize_path(path) for path in paths})

    winners = {path: _winning_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in files if not owners[path])

    winning_lines = {rule.line for rule in winners.values() if rule}
    dead_rules = tuple(
        rule
        for rule in rules
        if not rule.invalid_owners
        and rule.line not in winning_lines
        and any(rule.matches(path) for path in files)
    )

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts = Counter(owner for path_owners in owners.values() for owner in set(path_owners))
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0

    return CodeownersAudit(
        rules=rules,
        owners=owners,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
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
