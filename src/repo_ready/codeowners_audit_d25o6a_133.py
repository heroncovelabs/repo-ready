"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

Rules follow GitHub's CODEOWNERS semantics:

* Blank lines and lines whose first non-space character is ``#`` are ignored.
  A ``#`` later on a line starts an inline comment.
* Each rule is a pattern followed by zero or more owner handles.  A rule with
  no owners is valid and *unowns* the paths it matches.
* Precedence is last-match-wins: the last rule that matches a path decides
  its owners.
* A pattern containing a ``/`` other than a trailing one is anchored to the
  repository root.  A pattern without a slash (or with only a trailing slash)
  matches at any depth.
* A trailing ``/`` means the pattern matches a directory and everything under
  it.  A pattern without a trailing slash also matches everything under a
  matched directory.
* ``*`` matches anything except ``/``; ``?`` matches one character except
  ``/``; ``**`` matches across directories when used as a whole path segment.
* Owner handles are ``@user``, ``@org/team`` or an email address.

A rule is *dead* when every path it could match is claimed by a later rule.
Owner handles that do not match a validated form are reported as invalid.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CodeownersRule",
    "CodeownersFile",
    "parse_codeowners",
    "pattern_matches",
    "owners_for_path",
    "audit_codeowners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


@dataclass(frozen=True)
class CodeownersRule:
    """One pattern line of a CODEOWNERS file."""

    line_no: int
    pattern: str
    owners: tuple[str, ...]
    anchored: bool
    directory_only: bool


@dataclass(frozen=True)
class CodeownersFile:
    """A parsed CODEOWNERS file: ordered rules plus any invalid owner handles."""

    rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]


def _is_valid_owner(handle: str) -> bool:
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def parse_codeowners(text: str) -> CodeownersFile:
    """Parse CODEOWNERS ``text`` into rules and invalid owner handles.

    Raises ``TypeError`` when ``text`` is not a string.  A pattern that is
    empty after stripping, or that starts with ``!`` (unsupported negation),
    raises ``ValueError`` with the line number.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    rules: list[CodeownersRule] = []
    invalid: list[tuple[int, str]] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        content = stripped.split("#", 1)[0].strip()
        if not content:
            continue
        parts = content.split()
        pattern, owner_tokens = parts[0], parts[1:]
        if pattern.startswith("!"):
            raise ValueError(f"line {line_no}: negated patterns are not supported")
        if not pattern:
            raise ValueError(f"line {line_no}: empty pattern")

        owners: list[str] = []
        for token in owner_tokens:
            if _is_valid_owner(token):
                owners.append(token)
            else:
                invalid.append((line_no, token))

        directory_only = pattern.endswith("/")
        core = pattern.rstrip("/").lstrip("/") if directory_only else pattern.lstrip("/")
        if not core:
            raise ValueError(f"line {line_no}: pattern has no path component")
        anchored = "/" in pattern.rstrip("/")
        rules.append(
            CodeownersRule(
                line_no=line_no,
                pattern=core,
                owners=tuple(owners),
                anchored=anchored,
                directory_only=directory_only,
            )
        )
    return CodeownersFile(rules=tuple(rules), invalid_owners=tuple(invalid))


def _segment_regex(segment: str) -> str:
    out: list[str] = []
    for ch in segment:
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def _body_regex(pattern: str) -> str:
    """Translate the slash-separated body of a pattern into a regex fragment."""
    segments = pattern.split("/")
    last = len(segments) - 1
    out: list[str] = []
    for i, seg in enumerate(segments):
        if seg == "**":
            # A middle '**' absorbs zero or more whole directories; a trailing
            # '**' absorbs the rest of the path.
            out.append("(?:[^/]+/)*" if i < last else ".*")
        else:
            out.append(_segment_regex(seg) + ("/" if i < last else ""))
    return "".join(out)


_compiled_cache: dict[tuple[str, bool, bool], re.Pattern[str]] = {}


def _compile_rule(rule: CodeownersRule) -> re.Pattern[str]:
    key = (rule.pattern, rule.anchored, rule.directory_only)
    cached = _compiled_cache.get(key)
    if cached is None:
        head = "^" if rule.anchored else "^(?:.*/)?"
        # Directory-only rules match strictly beneath the directory; other
        # rules match the entry itself or anything beneath it.
        tail = "/.*$" if rule.directory_only else "(?:/.*)?$"
        cached = re.compile(head + _body_regex(rule.pattern) + tail)
        _compiled_cache[key] = cached
    return cached


def _normalize_path(path: str) -> str:
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    if not p or p.endswith("/"):
        raise ValueError(f"invalid repository path: {path!r}")
    return p


def pattern_matches(rule: CodeownersRule, path: str) -> bool:
    """Return True when ``rule`` matches the repository-relative ``path``.

    ``path`` is a POSIX path such as ``docs/a.md``.  Leading ``./`` and ``/``
    are removed.  Raises ``TypeError`` for non-strings and ``ValueError`` for
    empty paths or paths naming a directory (trailing ``/``).
    """
    return _compile_rule(rule).match(_normalize_path(path)) is not None


def _effective_rule(codeowners: CodeownersFile, path: str) -> CodeownersRule | None:
    # Last-match-wins: scan from the bottom and stop at the first hit.
    for rule in reversed(codeowners.rules):
        if pattern_matches(rule, path):
            return rule
    return None


def owners_for_path(codeowners: CodeownersFile, path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; empty when unowned.

    A path is unowned when no rule matches it or when the winning rule lists
    no owners.
    """
    rule = _effective_rule(codeowners, path)
    return rule.owners if rule is not None else ()


def audit_codeowners(
    codeowners: CodeownersFile,
    files: Iterable[str],
) -> dict:
    """Audit owner coverage of ``files`` against a parsed CODEOWNERS file.

    ``files`` is an iterable of repository-relative POSIX paths; duplicates
    are counted once.  Returns a dict with keys:

    * ``total_files``: number of distinct files audited.
    * ``owned_files``: files with at least one effective owner.
    * ``unowned``: sorted paths with no effective owner.
    * ``effective_owners``: ``{path: owners}`` for every audited path, sorted
      by path; ``owners`` is a tuple and empty when the path is unowned.
    * ``owner_counts``: ``{owner: count}`` sorted by owner, counting each file
      once per owner it has.
    * ``coverage_percent``: owned / total * 100, rounded to two decimals;
      ``100.0`` when there are no files.
    * ``dead_rules``: ``{line, pattern, reason}`` dicts, sorted by line, for
      rules that are never the effective rule of any audited file.  ``reason``
      is ``"shadowed"`` when the rule matches some file that a later rule
      claims, else ``"no-match"``.
    * ``invalid_owners``: ``{line, owner}`` dicts sorted by line then owner.

    Raises ``TypeError`` if ``codeowners`` is not a :class:`CodeownersFile`
    or ``files`` is not an iterable of strings; ``ValueError`` for invalid
    paths.
    """
    if not isinstance(codeowners, CodeownersFile):
        raise TypeError("codeowners must be a CodeownersFile")
    if isinstance(files, (str, bytes)) or not isinstance(files, Iterable):
        raise TypeError("files must be an iterable of path strings")

    paths = sorted({_normalize_path(p) for p in files})
    owner_counts: dict[str, int] = {}
    unowned: list[str] = []
    owned = 0
    matched_rules: set[int] = set()
    effective_rules: set[int] = set()
    effective: dict[str, tuple[str, ...]] = {}

    for path in paths:
        for rule in codeowners.rules:
            if pattern_matches(rule, path):
                matched_rules.add(rule.line_no)
        rule = _effective_rule(codeowners, path)
        if rule is not None:
            # An ownerless winning rule still decides the path, so it is live.
            effective_rules.add(rule.line_no)
        effective[path] = rule.owners if rule is not None else ()
        if rule is None or not rule.owners:
            unowned.append(path)
            continue
        owned += 1
        for owner in rule.owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    dead_rules = [
        {
            "line": rule.line_no,
            "pattern": rule.pattern,
            "reason": "shadowed" if rule.line_no in matched_rules else "no-match",
        }
        for rule in codeowners.rules
        if rule.line_no not in effective_rules
    ]
    dead_rules.sort(key=lambda item: item["line"])

    total = len(paths)
    coverage = round(owned / total * 100, 2) if total else 100.0
    return {
        "total_files": total,
        "owned_files": owned,
        "unowned": unowned,
        "effective_owners": effective,
        "owner_counts": {k: owner_counts[k] for k in sorted(owner_counts)},
        "coverage_percent": coverage,
        "dead_rules": dead_rules,
        "invalid_owners": [
            {"line": line, "owner": owner}
            for line, owner in sorted(codeowners.invalid_owners)
        ],
    }
