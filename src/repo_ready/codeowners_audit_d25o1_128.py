"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`Rule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_coverage`` resolves a whole repository file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a ``/`` at the start or in the middle anchors the pattern at the repository
  root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, so it owns everything beneath;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and ``/**/`` span any number of
  directories and a trailing ``/**`` matches everything inside.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule with no owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_MAX_HANDLE_LENGTH = 39
_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9])*")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.fullmatch(handle) or _TEAM_RE.fullmatch(handle):
        return len(handle.split("/")[0]) - 1 <= _MAX_HANDLE_LENGTH
    return bool(_EMAIL_RE.fullmatch(handle))


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return bool(self._regex.fullmatch(normalize_path(path)))


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``reason`` is ``"shadowed"`` when every file it matches is claimed by the
    later rules on ``shadowed_by``, or ``"unmatched"`` when it matches nothing.
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``owners`` maps each file to its effective owners (``()`` when unowned).
    ``owner_counts`` lists ``(owner, files)`` by descending count, then owner.
    ``coverage_percent`` is the owned share rounded to two decimals, and
    ``100.0`` when there are no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` relative to the repository root with ``/`` separators."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def parse_codeowners(text: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.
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
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a ``CODEOWNERS`` pattern into a regex over normalized paths."""
    if pattern.startswith("\\#"):
        pattern = pattern[1:]
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    if not body:
        return re.compile(r"(?!)")

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        at_segment_start = i == 0 or body[i - 1] == "/"
        if at_segment_start and body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif at_segment_start and body[i:] == "**":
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

    last_segment = body.rsplit("/", 1)[-1]
    children_only = last_segment == "**" or (last_segment == "*" and "/" in body)
    if dir_only:
        out.append("/.+")
    elif not children_only:
        out.append("(?:/.+)?")
    return re.compile("".join(out))


def effective_rule(rules: Sequence[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[Rule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (``()`` when unowned)."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_coverage(text: str, files: Iterable[str]) -> CoverageReport:
    """Resolve every file against ``CODEOWNERS`` text and report coverage."""
    rules = parse_codeowners(text)
    paths = sorted({normalize_path(path) for path in files} - {""})

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in paths if not owners[path])

    dead_rules = []
    invalid_owners = []
    for rule in rules:
        if rule.invalid_owners:
            invalid_owners.extend(
                InvalidOwner(rule.line, rule.pattern, owner) for owner in rule.invalid_owners
            )
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", overriding))

    counts = Counter(owner for handles in owners.values() for owner in set(handles))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    owned = len(paths) - len(unowned)
    coverage_percent = round(100 * owned / len(paths), 2) if paths else 100.0

    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(invalid_owners),
        owner_counts=owner_counts,
        coverage_percent=coverage_percent,
    )
