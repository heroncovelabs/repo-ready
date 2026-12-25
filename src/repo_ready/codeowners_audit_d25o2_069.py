"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Semantics follow GitHub's CODEOWNERS rules:

* Blank lines and lines whose first non-space character is ``#`` are ignored.
  A trailing ``#`` comment after whitespace is stripped from a rule line.
* Each rule is a pattern followed by zero or more owner handles.
* Rules are evaluated in file order and the **last matching rule wins**.
* A pattern containing a slash (other than a trailing slash) is anchored to the
  repository root; otherwise it matches at any depth (``foo`` == ``**/foo``).
* A trailing ``/`` matches a directory and everything below it.
* ``*`` matches within one path segment, ``?`` one character, and ``**``
  matches across segments.
* A rule with a pattern but no owners clears ownership for matching files.

Owner handles must be ``@user``, ``@org/team`` or an email address.

Only the Python standard library is used; all results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CodeownersRule",
    "CodeownersFile",
    "parse_codeowners",
    "match_pattern",
    "effective_owner",
    "audit_coverage",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100}$")
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One parsed rule: its 1-based line number, pattern, owners and anchoring."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    anchored: bool
    directory: bool


@dataclass(frozen=True)
class CodeownersFile:
    """A parsed CODEOWNERS file: its rules and the handles that are invalid."""

    rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]


def _is_valid_owner(handle: str) -> bool:
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def parse_codeowners(text: str) -> CodeownersFile:
    """Parse CODEOWNERS ``text`` into rules and invalid owner handles.

    Raises ``TypeError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    rules: list[CodeownersRule] = []
    invalid: list[tuple[int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Strip a trailing comment introduced by whitespace before '#'.
        body = re.split(r"\s+#", stripped, maxsplit=1)[0].strip()
        if not body:
            continue
        parts = body.split()
        pattern, owners = parts[0], tuple(parts[1:])
        for owner in owners:
            if not _is_valid_owner(owner):
                invalid.append((lineno, owner))
        directory = pattern.endswith("/")
        core = pattern.rstrip("/").lstrip("/")
        anchored = "/" in pattern.rstrip("/")
        if not core:
            continue
        rules.append(
            CodeownersRule(
                line=lineno,
                pattern=pattern,
                owners=owners,
                anchored=anchored,
                directory=directory,
            )
        )
    return CodeownersFile(rules=tuple(rules), invalid_owners=tuple(invalid))


def _glob_to_regex(glob: str) -> str:
    """Translate a CODEOWNERS glob (without anchoring) into a regex body."""
    out: list[str] = []
    i = 0
    n = len(glob)
    while i < n:
        c = glob[i]
        if c == "*":
            if i + 1 < n and glob[i + 1] == "*":
                # '**/' matches zero or more directories; '**' alone matches all.
                if i + 2 < n and glob[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


def match_pattern(pattern: str, path: str) -> bool:
    """Return True when CODEOWNERS ``pattern`` matches repo-relative ``path``.

    ``path`` must be a POSIX path without a leading ``/``. Raises ``TypeError``
    for non-string arguments and ``ValueError`` for an empty pattern or path.
    """
    if not isinstance(pattern, str) or not isinstance(path, str):
        raise TypeError("pattern and path must be strings")
    if not pattern.strip() or not path:
        raise ValueError("pattern and path must be non-empty")
    if path.startswith("/"):
        raise ValueError("path must be relative to the repository root")

    directory = pattern.endswith("/")
    core = pattern.rstrip("/")
    anchored = core.startswith("/") or "/" in core
    core = core.lstrip("/")
    if not core:
        return False
    body = _glob_to_regex(core)
    prefix = "" if anchored else "(?:.*/)?"
    # Both forms match the exact path or anything beneath a matched directory,
    # so a trailing '/' changes nothing for matching here (it is kept for
    # the directory flag on parsed rules).
    regex = f"^{prefix}{body}(?:/.*)?$"
    return re.match(regex, path) is not None


def effective_owner(parsed: CodeownersFile, path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under last-match-wins precedence.

    An empty tuple means the file is unowned (no rule matched, or the last
    matching rule lists no owners).
    """
    owners: tuple[str, ...] = ()
    for rule in parsed.rules:
        if match_pattern(rule.pattern, path):
            owners = rule.owners
    return owners


def _normalise(pattern: str) -> tuple[str, bool, bool]:
    directory = pattern.endswith("/")
    core = pattern.rstrip("/")
    anchored = core.startswith("/") or "/" in core
    return core.lstrip("/"), anchored, directory


def _dead_rule_lines(parsed: CodeownersFile) -> tuple[int, ...]:
    """Return line numbers of rules fully shadowed by a later identical pattern.

    A rule is reported dead when a later rule covers every file it could match:
    either the same normalised pattern (same glob, anchoring and directory
    flag), or an unanchored catch-all (``*`` / ``**``) which matches every path.
    """
    dead: list[int] = []
    rules = parsed.rules
    for idx, rule in enumerate(rules):
        key = _normalise(rule.pattern)
        for later in rules[idx + 1 :]:
            later_key = _normalise(later.pattern)
            catch_all = later_key[0] in ("*", "**") and not later_key[1]
            if later_key == key or catch_all:
                dead.append(rule.line)
                break
    return tuple(dead)


def audit_coverage(parsed: CodeownersFile, files: Iterable[str]) -> dict:
    """Audit ``files`` against ``parsed`` CODEOWNERS rules.

    Returns a dict with keys:

    * ``total_files``: number of distinct files audited.
    * ``owned_files``: files with at least one effective owner.
    * ``unowned``: sorted list of files without an effective owner.
    * ``owner_counts``: ``{owner: count}`` sorted by owner, counting every file
      each owner effectively owns.
    * ``coverage_percent``: owned files as a percentage of total, rounded to
      two decimals (``100.0`` when there are no files).
    * ``dead_rule_lines``: sorted line numbers of shadowed rules.
    * ``invalid_owners``: ``{"line", "owner"}`` dicts sorted by line then owner.

    Raises ``TypeError`` when ``parsed`` is not a :class:`CodeownersFile` or a
    file entry is not a string, and ``ValueError`` for an empty file entry.
    """
    if not isinstance(parsed, CodeownersFile):
        raise TypeError("parsed must be a CodeownersFile")

    unique: set[str] = set()
    for path in files:
        if not isinstance(path, str):
            raise TypeError("file paths must be strings")
        if not path:
            raise ValueError("file paths must be non-empty")
        unique.add(path)

    owner_counts: dict[str, int] = {}
    unowned: list[str] = []
    owned = 0
    for path in sorted(unique):
        owners = effective_owner(parsed, path)
        if not owners:
            unowned.append(path)
            continue
        owned += 1
        for owner in sorted(set(owners)):
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    total = len(unique)
    coverage = round(owned * 100.0 / total, 2) if total else 100.0
    return {
        "total_files": total,
        "owned_files": owned,
        "unowned": unowned,
        "owner_counts": {k: owner_counts[k] for k in sorted(owner_counts)},
        "coverage_percent": coverage,
        "dead_rule_lines": sorted(_dead_rule_lines(parsed)),
        "invalid_owners": sorted(
            ({"line": line, "owner": owner} for line, owner in parsed.invalid_owners),
            key=lambda item: (item["line"], item["owner"]),
        ),
    }
