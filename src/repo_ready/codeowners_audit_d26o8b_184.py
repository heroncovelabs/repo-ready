"""Parse GitHub ``CODEOWNERS`` files and audit file ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_coverage`` resolves a whole file list, reporting unowned
paths, dead (fully shadowed) rules, invalid owner handles, per-owner file
counts, and the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` (``docs/``) owns everything beneath that directory, and a
  pattern naming a directory also owns everything beneath it;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.

As on GitHub, a line with an invalid owner handle is ignored when resolving.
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
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team`` or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _pattern_matches(self.pattern, normalize_path(path))


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is deterministically ordered.

    ``owners_by_path`` maps each sorted, de-duplicated path to its effective
    owners (``()`` when unowned).  ``owner_counts`` maps each owner, sorted, to
    the number of files it owns.  ``invalid_owners`` holds ``(line, handle)``
    pairs and ``dead_rules`` the valid rules that match files but never win.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def normalize_path(path: str) -> str:
    """Return ``path`` with ``/`` separators and no leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and ``#`` comments (whole-line or trailing) are skipped, and
    ``\\#`` escapes a pattern starting with ``#``.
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
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_coverage(text: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve ownership of ``paths`` under the ``CODEOWNERS`` ``text``."""
    rules = parse_codeowners(text)
    files = sorted({normalize_path(path) for path in paths})

    owners_by_path: dict[str, tuple[str, ...]] = {}
    winners: set[OwnerRule] = set()
    matched: set[OwnerRule] = set()
    for path in files:
        rule = _winning_rule(rules, path)
        owners_by_path[path] = rule.owners if rule else ()
        if rule:
            winners.add(rule)
        matched.update(r for r in rules if not r.invalid_owners and r.matches(path))

    counts = Counter(owner for owners in owners_by_path.values() for owner in set(owners))
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    owned = len(files) - len(unowned)
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(rule for rule in rules if rule in matched and rule not in winners),
        invalid_owners=tuple(
            (rule.line, handle) for rule in rules for handle in rule.invalid_owners
        ),
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=round(100 * owned / len(files), 2) if files else 100.0,
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and _pattern_matches(rule.pattern, path):
            return rule
    return None


def _pattern_matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored=pattern.startswith("/") or "/" in body)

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
