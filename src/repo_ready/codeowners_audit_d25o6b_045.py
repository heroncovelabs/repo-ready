"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

Semantics follow GitHub's CODEOWNERS rules:

* Blank lines and lines whose first non-blank character is ``#`` are ignored.
  A ``#`` after whitespace starts a trailing comment.
* Each rule is a pattern followed by one or more owners.  Owners are handles
  such as ``@user``, ``@org/team`` or an email address.
* Precedence is last-match-wins: the last rule that matches a file determines
  its owners.
* A pattern containing a slash (other than a trailing one) is anchored to the
  repository root; otherwise it matches at any depth.
* A trailing slash makes the pattern match a directory and everything below it.
* ``*`` matches anything except ``/``, ``**`` matches across directories, and
  ``?`` matches one character other than ``/``.
* A rule with no owners clears ownership for the paths it matches.

A rule is *dead* when every file it matches is matched by a later rule, so it
can never determine ownership.  Only the Python standard library is used and
all results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Rule",
    "CodeownersFile",
    "parse_codeowners",
    "pattern_to_regex",
    "is_valid_owner",
    "audit_codeowners",
]

_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/[A-Za-z0-9._-]+$")
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@dataclass(frozen=True)
class Rule:
    """A single CODEOWNERS rule.

    ``line`` is the 1-based source line number, ``pattern`` the raw pattern,
    ``owners`` the owner handles in source order and ``regex`` the compiled
    matcher used against normalised repository paths.
    """

    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str] = field(compare=False, repr=False)


@dataclass(frozen=True)
class CodeownersFile:
    """A parsed CODEOWNERS file: its rules and the invalid owner handles seen."""

    rules: tuple[Rule, ...]
    invalid_owners: tuple[tuple[int, str], ...]


def is_valid_owner(owner: str) -> bool:
    """Return True when ``owner`` is a valid user, team or email handle."""
    if not isinstance(owner, str):
        return False
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _strip_comment(line: str) -> str:
    """Remove a trailing ``#`` comment that starts after whitespace."""
    match = re.search(r"(^|\s)#", line)
    if match:
        return line[: match.start()]
    return line


def _segment_regex(segment: str) -> str:
    """Translate one glob segment (no ``/``) into a regex fragment."""
    out: list[str] = []
    i = 0
    while i < len(segment):
        ch = segment[i]
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(ch))
        i += 1
    return "".join(out)


def pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex over relative POSIX paths.

    Raises ``ValueError`` for an empty pattern or one that is only slashes.
    """
    if not isinstance(pattern, str):
        raise ValueError("pattern must be a string")
    raw = pattern
    if raw.startswith("/"):
        anchored = True
        raw = raw[1:]
    else:
        anchored = "/" in raw.rstrip("/")
    dir_only = raw.endswith("/")
    raw = raw.rstrip("/")
    if raw == "":
        raise ValueError(f"empty CODEOWNERS pattern: {pattern!r}")

    segments = raw.split("/")
    body_parts: list[str] = []
    for index, seg in enumerate(segments):
        last = index == len(segments) - 1
        if seg == "**":
            # A middle "**" spans zero or more whole directories ("a/**/b").
            # A trailing "**" ("a/**") matches everything below the directory.
            body_parts.append(".*" if last else "(?:.*/)?")
            continue
        body_parts.append(_segment_regex(seg) + ("" if last else "/"))
    body = "".join(body_parts)

    prefix = "^" if anchored else "^(?:.*/)?"
    # A pattern matches the path itself or any directory it names, so a
    # match may be followed by "/..." (the trailing-slash and plain forms
    # behave alike here).  A trailing "**" must match something below.
    tail = "$" if segments[-1] == "**" else "(?:/.*)?$"
    return re.compile(prefix + body + tail)


def parse_codeowners(text: str) -> CodeownersFile:
    """Parse CODEOWNERS ``text`` into rules, keeping source order.

    Lines that have a pattern but no owners are kept as clearing rules.
    Invalid owner handles are reported in ``invalid_owners`` as
    ``(line, handle)`` pairs and are not added to the rule's owners.

    Raises ``ValueError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError("CODEOWNERS text must be a string")

    rules: list[Rule] = []
    invalid: list[tuple[int, str]] = []
    for number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = _strip_comment(stripped).strip()
        if not body:
            continue
        parts = body.split()
        pattern, handles = parts[0], parts[1:]
        owners: list[str] = []
        for handle in handles:
            if is_valid_owner(handle):
                owners.append(handle)
            else:
                invalid.append((number, handle))
        rules.append(
            Rule(
                line=number,
                pattern=pattern,
                owners=tuple(owners),
                regex=pattern_to_regex(pattern),
            )
        )
    return CodeownersFile(rules=tuple(rules), invalid_owners=tuple(invalid))


def _match_rule(rule: Rule, path: str) -> bool:
    return rule.regex.match(path) is not None


def _normalise_path(path: str) -> str:
    """Return ``path`` as a relative POSIX path without leading ``./`` or ``/``."""
    if not isinstance(path, str):
        raise ValueError("file paths must be strings")
    cleaned = path.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned or cleaned == ".":
        raise ValueError(f"invalid repository path: {path!r}")
    return cleaned


def audit_codeowners(text: str, paths: Iterable[str]) -> dict:
    """Audit CODEOWNERS ``text`` against the repository file list ``paths``.

    Returns a dict with keys:

    * ``owners``: ``{path: tuple_of_owners}`` for every path, owners taken from
      the last matching rule (empty tuple when unowned).
    * ``unowned``: sorted list of paths with no effective owners.
    * ``owner_counts``: ``{owner: file_count}`` sorted by owner name.
    * ``coverage_percent``: owned files as a percentage of all files, rounded
      to two decimals (``100.0`` for an empty list).
    * ``dead_rules``: sorted list of ``(line, pattern)`` for rules that win no
      file, i.e. every path they match is claimed by a later rule (or they
      match nothing at all).
    * ``invalid_owners``: sorted list of ``(line, handle)`` pairs.

    Raises ``ValueError`` for a non-string ``text``, a non-iterable ``paths``
    or any path that is not a non-empty string.
    """
    parsed = parse_codeowners(text)
    normalised = sorted({_normalise_path(p) for p in paths})

    owners: dict[str, tuple[str, ...]] = {}
    # For each rule, the number of files it wins (last match).
    winners: dict[int, int] = {idx: 0 for idx in range(len(parsed.rules))}
    for path in normalised:
        winner_owners: tuple[str, ...] = ()
        for idx in range(len(parsed.rules) - 1, -1, -1):
            rule = parsed.rules[idx]
            if _match_rule(rule, path):
                winners[idx] += 1
                winner_owners = rule.owners
                break
        owners[path] = winner_owners

    unowned = [p for p in normalised if not owners[p]]

    counts: dict[str, int] = {}
    for path in normalised:
        for owner in owners[path]:
            counts[owner] = counts.get(owner, 0) + 1

    total = len(normalised)
    owned = total - len(unowned)
    coverage = 100.0 if total == 0 else round(owned * 100.0 / total, 2)

    dead = [
        (rule.line, rule.pattern)
        for idx, rule in enumerate(parsed.rules)
        if winners[idx] == 0
    ]
    dead.sort()

    return {
        "owners": owners,
        "unowned": unowned,
        "owner_counts": {k: counts[k] for k in sorted(counts)},
        "coverage_percent": coverage,
        "dead_rules": dead,
        "invalid_owners": sorted(parsed.invalid_owners),
    }
