"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

:func:`parse_codeowners` turns CODEOWNERS text into ordered
:class:`OwnerRule` objects.  :func:`match_pattern` implements the
gitignore-style matching GitHub uses:

* a pattern containing a ``/`` (other than a trailing one) is anchored at the
  repository root; otherwise it matches at any depth;
* a leading ``/`` anchors the pattern explicitly;
* a trailing ``/`` makes the pattern directory-only, so it owns everything
  beneath that directory;
* a pattern naming a directory also owns everything beneath it;
* ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
  and a trailing ``/**`` matches everything beneath a directory.

:func:`resolve_owner` applies *last match wins*.  :func:`audit_coverage`
resolves every path in a file list and reports unowned paths, dead rules (rules
that never win for any path), invalid owner handles, per-owner file counts and
the coverage percentage.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CoverageReport",
    "OwnerRule",
    "audit_coverage",
    "is_valid_owner",
    "match_pattern",
    "parse_codeowners",
    "resolve_owner",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
    """One CODEOWNERS entry.

    ``line`` is the 1-based source line, ``pattern`` the raw pattern and
    ``owners`` the owner tokens exactly as written.
    """

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor an email."""
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def is_valid(self) -> bool:
        """``True`` when every owner token is valid (an empty owner list is valid)."""
        return not self.invalid_owners


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps each owner to the number of files it effectively owns, with
    keys in sorted order.  ``coverage_percent`` is the owned share of
    ``total_files`` as a float in ``[0, 100]`` (``100.0`` for an empty list).
    ``dead_rules`` holds the 1-based line numbers of valid rules that never win
    for any file.  ``invalid_owners`` maps a line number to its invalid tokens.
    """

    total_files: int
    owned_files: tuple[str, ...]
    unowned_files: tuple[str, ...]
    owners: dict[str, int]
    coverage_percent: float
    dead_rules: tuple[int, ...]
    invalid_owners: dict[int, tuple[str, ...]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """``True`` when every file is owned, no rule is dead and no owner is invalid."""
        return not self.unowned_files and not self.dead_rules and not self.invalid_owners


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
    """Parse CODEOWNERS ``content`` into rules in file order.

    Blank lines and comment lines (starting with ``#``) are skipped.  A ``#``
    token ends the line, so trailing comments are ignored.  ``\\#`` escapes a
    pattern beginning with a literal ``#``.

    Raises ``TypeError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    rules: list[OwnerRule] = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    ``path`` is a repository-relative POSIX path; leading ``./`` and ``/`` are
    stripped.  Raises ``ValueError`` for an empty pattern or path.
    """
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("pattern must be a non-empty string")
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    norm = _normalise_path(path)
    if not norm:
        raise ValueError("path must be a non-empty repository path")

    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = norm.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            # A trailing "*" names direct children only, never the directory itself.
            candidates = []
        candidates.append(norm)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owner(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Rules with invalid owner tokens are ignored.  Returns ``()`` when no rule
    matches or the winning rule lists no owners.
    """
    winner = _winning_rule(tuple(rules), path)
    return winner.owners if winner else ()


def audit_coverage(
    content: str,
    files: Iterable[str],
) -> CoverageReport:
    """Audit CODEOWNERS ``content`` against the repository file list ``files``.

    Duplicate file paths are counted once.  ``owners`` counts, per owner, the
    files whose winning rule lists that owner.  ``coverage_percent`` is the
    percentage of files with at least one owner.  A valid rule that matches
    files but never wins for any of them is reported in ``dead_rules``.

    Raises ``TypeError`` for a non-string ``content`` and ``ValueError`` for a
    non-string or empty path in ``files``.
    """
    rules = parse_codeowners(content)
    paths = _unique_paths(files)

    invalid: dict[int, tuple[str, ...]] = {
        rule.line: rule.invalid_owners for rule in rules if rule.invalid_owners
    }

    owned: list[str] = []
    unowned: list[str] = []
    counts: dict[str, int] = {}
    winners: dict[str, OwnerRule] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            for owner in winner.owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    dead: list[int] = []
    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [p for p in paths if match_pattern(rule.pattern, p)]
        if matched and all(winners.get(p) is not rule for p in matched):
            dead.append(rule.line)

    total = len(paths)
    coverage = 100.0 if total == 0 else round(len(owned) * 100.0 / total, 2)
    return CoverageReport(
        total_files=total,
        owned_files=tuple(owned),
        unowned_files=tuple(unowned),
        owners={owner: counts[owner] for owner in sorted(counts)},
        coverage_percent=coverage,
        dead_rules=tuple(dead),
        invalid_owners=dict(sorted(invalid.items())),
    )


def _normalise_path(path: str) -> str:
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def _unique_paths(files: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in files:
        if not isinstance(raw, str):
            raise ValueError("file paths must be strings")
        norm = _normalise_path(raw)
        if not norm:
            raise ValueError("file paths must be non-empty")
        if norm not in seen:
            seen.add(norm)
            result.append(norm)
    result.sort()
    return result


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    norm = _normalise_path(path)
    if not norm:
        raise ValueError("path must be a non-empty repository path")
    for rule in reversed(rules):
        if rule.is_valid and match_pattern(rule.pattern, norm):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out: list[str] = [] if anchored else ["(?:.*/)?"]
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
