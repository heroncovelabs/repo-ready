"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies *last match wins* precedence to a single path, and
``audit_coverage`` resolves a whole file list, reporting unowned paths, dead
rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern starting with ``/`` or containing a ``/`` before its last
  character is anchored at the repository root; otherwise it matches at any
  depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

Invalid owner handles are reported and ignored: the rule still takes part in
precedence, but only its valid handles become owners.  A winning rule with no
valid owners leaves the path unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return self.pattern.startswith("/") or "/" in self.pattern.rstrip("/")

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        body = self.pattern.removeprefix("\\")
        dir_only = body.endswith("/")
        body = body.strip("/")
        if not body:
            return False
        regex = _compile(body, self.anchored)

        parts = path.split("/")
        candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
        if not dir_only:
            if body.endswith("/*"):
                candidates = []
            candidates.append(path)
        return any(regex.fullmatch(candidate) for candidate in candidates)


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``shadowed_by`` lists the lines of the later rules that win every file the
    rule matches; it is empty when the rule matches no file at all.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file (sorted) to its effective owners.
    ``owner_file_counts`` is sorted by descending count, then owner handle.
    ``coverage_percent`` is rounded to two decimals and ``100.0`` when there
    are no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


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


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None``."""
    path = repo_path(path)
    return next((rule for rule in reversed(tuple(rules)) if rule.matches(path)), None)


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the valid owners of ``path`` from its effective rule."""
    rule = effective_rule(rules, path)
    return rule.valid_owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve ownership of ``files`` against ``CODEOWNERS`` text."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.valid_owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, handles in owners.items() if not handles)

    dead_rules = []
    for rule in rules:
        matched = [path for path in paths if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid_owners = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts = Counter(handle for handles in owners.values() for handle in handles)
    owner_file_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    owned = len(paths) - len(unowned)
    coverage_percent = round(100 * owned / len(paths), 2) if paths else 100.0

    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_file_counts=owner_file_counts,
        coverage_percent=coverage_percent,
    )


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
