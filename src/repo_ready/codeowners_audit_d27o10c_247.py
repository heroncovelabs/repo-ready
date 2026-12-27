"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

:func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
:class:`OwnerRule` entries.  :func:`resolve_owner` applies GitHub's
*last match wins* precedence to one repository path.  :func:`audit_coverage`
resolves owners for a list of repository files and reports:

* ``unowned``: sorted paths with no effective owner;
* ``dead_rules``: rules that match at least one file but never win for any
  of them (shadowed by later rules), plus invalid-owner rules are reported
  separately under ``invalid_owners``;
* ``invalid_owners``: ``(line, owner)`` pairs whose handle is malformed;
* ``owner_counts``: deterministic per-owner file counts (sorted by owner);
* ``coverage_percent``: owned files as a percentage of all files, rounded to
  two decimals (``100.0`` when there are no files).

Pattern semantics follow the gitignore-style subset GitHub supports:

* a pattern without a ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root;
* a trailing ``/`` restricts the rule to directories, matching everything
  beneath them;
* ``*`` and ``?`` never cross ``/``; ``**/`` spans any number of directories
  and a trailing ``/**`` matches everything below a directory.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "OwnerRule",
    "CoverageReport",
    "parse_codeowners",
    "is_valid_owner",
    "resolve_owner",
    "audit_coverage",
]

_MAX_USERNAME_LENGTH = 39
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
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def usable(self) -> bool:
        """A rule with no invalid owner tokens participates in resolution."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; see the module docstring."""

    total_files: int
    owned_files: int
    coverage_percent: float
    unowned: tuple[str, ...]
    owner_counts: dict[str, int]
    dead_rules: tuple[int, ...]
    invalid_owners: tuple[tuple[int, str], ...]

    @property
    def ok(self) -> bool:
        return not self.unowned and not self.dead_rules and not self.invalid_owners


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if not isinstance(token, str):
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments (a token starting with ``#``) are skipped; ``\\#``
    escapes a pattern beginning with ``#``.  Owner tokens are kept verbatim so
    invalid ones can be reported.  Raises ``TypeError`` for non-string input.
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
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def _normalise_path(path: str) -> str:
    if not isinstance(path, str):
        raise TypeError("paths must be strings")
    cleaned = path.lstrip("/")
    if not cleaned or cleaned.endswith("/"):
        raise ValueError(f"invalid repository path: {path!r}")
    return cleaned


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if rule.usable and rule.matches(path):
            return rule
    return None


def resolve_owner(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching usable rule.

    Returns ``()`` when no usable rule matches or the winning rule has no
    owners (an explicit "unowned" rule).
    """
    rule = _winning_rule(tuple(rules), _normalise_path(path))
    return rule.owners if rule else ()


def resolve_owners_for_files(
    rules: Iterable[OwnerRule], files: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each distinct repository file to its effective owners (sorted keys)."""
    rule_tuple = tuple(rules)
    return {
        path: resolve_owner(rule_tuple, path)
        for path in sorted({_normalise_path(p) for p in files})
    }


def audit_coverage(
    content: str, files: Iterable[str]
) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a list of repository ``files``.

    Duplicate file entries are counted once.  Raises ``ValueError`` for an
    empty or malformed path and ``TypeError`` for non-string input.
    """
    rules = parse_codeowners(content)
    paths = sorted({_normalise_path(p) for p in files})

    invalid = tuple(
        (rule.line, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    unowned: list[str] = []
    counts: dict[str, int] = {}
    winners: dict[str, OwnerRule | None] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        winners[path] = rule
        if rule is None or not rule.owners:
            unowned.append(path)
            continue
        for owner in rule.owners:
            counts[owner] = counts.get(owner, 0) + 1

    dead = []
    for rule in rules:
        if not rule.usable:
            continue
        matched = [p for p in paths if rule.matches(p)]
        if matched and all(winners[p] is not rule for p in matched):
            dead.append(rule.line)

    total = len(paths)
    owned = total - len(unowned)
    percent = round(owned * 100 / total, 2) if total else 100.0
    return CoverageReport(
        total_files=total,
        owned_files=owned,
        coverage_percent=percent,
        unowned=tuple(unowned),
        owner_counts={k: counts[k] for k in sorted(counts)},
        dead_rules=tuple(dead),
        invalid_owners=invalid,
    )


def _matches(pattern: str, path: str) -> bool:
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
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(c) for c in candidates)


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
