"""Parse GitHub ``CODEOWNERS`` rules and audit ownership coverage.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_owners`` applies *last match wins* to one path, and
``audit_coverage`` resolves a whole file list into a deterministic
:class:`CoverageReport` (unowned paths, dead rules, invalid owner handles,
per-owner file counts, and coverage percentage).

Pattern semantics follow GitHub's gitignore-style subset:

- a leading ``/`` or any inner ``/`` anchors the pattern at the repository
  root; otherwise it matches at any depth;
- a trailing ``/`` is a directory prefix and owns everything beneath it;
- a pattern naming a directory also owns its contents, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` segments span directories.

As on GitHub, a line containing an invalid owner handle is ignored when
resolving owners, and a matching rule with no owners leaves paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_HANDLE_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team``, or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``assignments`` maps each de-duplicated path to its effective owners.
    ``dead_rules`` are valid rules that match at least one path but are always
    overridden by a later rule.  ``invalid_owners`` lists ``(line, handle)``
    pairs.  ``owner_counts`` lists ``(owner, file_count)`` pairs by owner.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of paths as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        total = len(self.assignments)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_HANDLE_RE.match(token) or _EMAIL_RE.match(token))


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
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


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``paths`` against ``CODEOWNERS`` text and audit coverage."""
    rules = parse_rules(content)
    files = sorted(set(map(_normalize, paths)))

    assignments: dict[str, tuple[str, ...]] = {}
    winners: dict[str, OwnerRule | None] = {}
    for path in files:
        winners[path] = rule = _winning_rule(rules, path)
        assignments[path] = rule.owners if rule else ()

    dead_rules = tuple(
        rule
        for rule in rules
        if not rule.invalid_owners
        and any(rule.matches(path) for path in files)
        and all(winners[path] is not rule for path in files)
    )
    invalid_owners = tuple(
        (rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    counts = Counter(owner for owners in assignments.values() for owner in set(owners))

    return CoverageReport(
        assignments=assignments,
        unowned=tuple(path for path, owners in assignments.items() if not owners),
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_counts=tuple(sorted(counts.items())),
    )


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when ``CODEOWNERS`` ``pattern`` matches ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.strip("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = _normalize(path).split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body.split("/")[-1] == "*":
            candidates = []
        candidates.append("/".join(parts))
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    for index, segment in enumerate(body.split("/")):
        last = index == body.count("/")
        if segment == "**":
            out.append(".*" if last else "(?:.*/)?")
            continue
        for char in segment:
            out.append({"*": "[^/]*", "?": "[^/]"}.get(char) or re.escape(char))
        if not last:
            out.append("/")
    return re.compile("".join(out))


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _normalize(path: str) -> str:
    return path.replace("\\", "/").strip("/")
