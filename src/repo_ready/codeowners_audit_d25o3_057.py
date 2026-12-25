"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

Rules follow GitHub's CODEOWNERS semantics:

* Blank lines and lines starting with ``#`` are ignored; a ``#`` after
  whitespace starts an inline comment.
* Each rule is a pattern followed by one or more owners.  Owners are
  ``@user``, ``@org/team`` or an email address.
* Precedence is last-match-wins: the last rule whose pattern matches a file
  decides its owners.
* A pattern without a slash in its body matches a name at any depth.  A
  pattern with a leading or middle slash is anchored to the repository root.
  A trailing slash matches a directory and everything below it.
* ``*`` matches within one path segment, ``?`` matches one character, and
  ``**`` matches across segments.
* A rule that is fully shadowed by a later rule with the same pattern never
  applies to any file and is reported as dead.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CodeownersRule",
    "CodeownersError",
    "parse_codeowners",
    "match_pattern",
    "audit_codeowners",
    "is_valid_owner",
]


class CodeownersError(ValueError):
    """Raised for malformed CODEOWNERS content or inputs."""


@dataclass(frozen=True)
class CodeownersRule:
    """One CODEOWNERS rule: its pattern, owners and 1-based source line."""

    pattern: str
    owners: tuple[str, ...]
    line: int


_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$")
_TEAM_RE = re.compile(
    r"^@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/[A-Za-z0-9_.-]+$"
)
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


def is_valid_owner(owner: str) -> bool:
    """Return True when ``owner`` is a valid ``@user``, ``@org/team`` or email."""
    if not isinstance(owner, str) or not owner:
        return False
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS pattern into an anchored regex over POSIX paths."""
    # A slash before the end (leading or middle) anchors the pattern to the root.
    anchored = "/" in pattern.rstrip("/")
    body = pattern[1:] if pattern.startswith("/") else pattern
    body = body.rstrip("/")

    parts: list[str] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if body.startswith("**", i):
            if i + 2 < len(body) and body[i + 2] == "/":
                parts.append("(?:.*/)?")
                i += 3
                continue
            parts.append(".*")
            i += 2
            continue
        if ch == "*":
            parts.append("[^/]*")
        elif ch == "?":
            parts.append("[^/]")
        else:
            parts.append(re.escape(ch))
        i += 1
    core = "".join(parts)

    prefix = "" if anchored else "(?:.*/)?"
    # Matching a directory name also matches every file beneath it.
    tail = "(?:/.*)?"
    return re.compile("^" + prefix + core + tail + "$")


def match_pattern(pattern: str, path: str) -> bool:
    """Return True when CODEOWNERS ``pattern`` matches repo-relative ``path``.

    ``path`` is a POSIX path without a leading slash.  A pattern matches the
    named file or directory itself and anything beneath it.
    """
    if not isinstance(pattern, str) or not pattern.strip():
        raise CodeownersError("pattern must be a non-empty string")
    if not isinstance(path, str) or not path:
        raise CodeownersError("path must be a non-empty string")
    clean = path.lstrip("/")
    return _pattern_to_regex(pattern).match(clean) is not None


def parse_codeowners(text: str) -> list[CodeownersRule]:
    """Parse CODEOWNERS ``text`` into rules, in file order.

    Owner handles are kept as written; ``audit_codeowners`` reports invalid
    ones.  Raises ``CodeownersError`` when ``text`` is not a string or when a
    rule line has a pattern without owners.
    """
    if not isinstance(text, str):
        raise CodeownersError("CODEOWNERS text must be a string")
    rules: list[CodeownersRule] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip() if not raw.lstrip().startswith("#") else ""
        if not line:
            continue
        fields = line.split()
        pattern, owners = fields[0], tuple(fields[1:])
        if not owners:
            raise CodeownersError(f"line {lineno}: pattern {pattern!r} has no owners")
        rules.append(CodeownersRule(pattern=pattern, owners=owners, line=lineno))
    return rules


def effective_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...] | None:
    """Return the owners of the last rule matching ``path``, or None if unowned."""
    owners: tuple[str, ...] | None = None
    for rule in rules:
        if match_pattern(rule.pattern, path):
            owners = rule.owners  # last match wins
    return owners


def _dead_rule_lines(rules: list[CodeownersRule]) -> list[int]:
    """Return line numbers of rules shadowed by a later rule with the same pattern.

    A later rule with an identical pattern matches exactly the same paths and
    wins for all of them, so the earlier rule can never decide an owner.
    """
    last_index: dict[str, int] = {}
    for index, rule in enumerate(rules):
        last_index[rule.pattern] = index
    return sorted(
        rule.line
        for index, rule in enumerate(rules)
        if last_index[rule.pattern] != index
    )


def audit_codeowners(text: str, files: Iterable[str]) -> dict:
    """Audit CODEOWNERS ``text`` against repository ``files``.

    ``files`` is an iterable of repo-relative POSIX paths.  Returns a dict:

    * ``files_total``: number of distinct files audited.
    * ``owned`` / ``unowned``: counts and the sorted list of unowned paths.
    * ``coverage_percent``: owned files as a percentage of files, rounded to
      two decimals (0.0 when there are no files).
    * ``owner_counts``: ``{owner: n}`` where ``n`` counts the files whose
      effective rule lists ``owner``; keys are sorted.
    * ``owners``: ``{path: tuple of owners}`` for owned files, sorted by path.
    * ``dead_rules``: sorted line numbers of shadowed rules.
    * ``invalid_owners``: sorted ``{"line", "owner"}`` dicts for malformed handles.

    Raises ``CodeownersError`` for malformed CODEOWNERS text or empty paths.
    """
    rules = parse_codeowners(text)
    unique: set[str] = set()
    for path in files:
        if not isinstance(path, str) or not path:
            raise CodeownersError("file paths must be non-empty strings")
        unique.add(path.lstrip("/"))

    owners_by_path: dict[str, tuple[str, ...]] = {}
    unowned: list[str] = []
    counts: dict[str, int] = {}
    for path in sorted(unique):
        owners = effective_owners(rules, path)
        if owners is None:
            unowned.append(path)
            continue
        owners_by_path[path] = owners
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    files_total = len(unique)
    owned = len(owners_by_path)
    coverage = round(owned * 100.0 / files_total, 2) if files_total else 0.0
    invalid = sorted(
        (
            {"line": rule.line, "owner": owner}
            for rule in rules
            for owner in rule.owners
            if not is_valid_owner(owner)
        ),
        key=lambda item: (item["line"], item["owner"]),
    )
    return {
        "files_total": files_total,
        "owned": owned,
        "unowned": unowned,
        "coverage_percent": coverage,
        "owner_counts": {owner: counts[owner] for owner in sorted(counts)},
        "owners": owners_by_path,
        "dead_rules": _dead_rule_lines(rules),
        "invalid_owners": invalid,
    }
