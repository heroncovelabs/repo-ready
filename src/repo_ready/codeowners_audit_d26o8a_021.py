"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Parsing rules (following GitHub's CODEOWNERS semantics):

* Blank lines and lines whose first non-space character is ``#`` are ignored.
  A ``#`` after whitespace starts an inline comment.
* Each rule is a pattern followed by one or more owners.  Owners are
  ``@user``, ``@org/team`` or an email address.
* A pattern without a slash in its body matches a file or directory name at any
  depth (unanchored).  A pattern containing a slash that is not only trailing
  is anchored to the repository root.  A leading ``/`` anchors explicitly.
* A trailing ``/`` makes the pattern match directories only: every file below
  the directory matches.
* Glob wildcards: ``*`` matches anything except ``/``, ``?`` matches a single
  character except ``/``, ``**`` matches across directories.
* Precedence is last match wins: the last matching rule in the file decides the
  owners of a path.  A rule with no owners clears ownership for its matches.

The auditor resolves owners for a list of repository files, reports unowned
files, shadowed (dead) rules that never win for any file in the list, invalid
owner handles, deterministic per-owner file counts and coverage percentage.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "CodeownersRule",
    "CodeownersFile",
    "parse_codeowners",
    "is_valid_owner",
    "audit_codeowners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


@dataclass(frozen=True)
class CodeownersRule:
    """A single parsed CODEOWNERS rule."""

    line_no: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str] = field(compare=False, repr=False)
    anchored: bool = False
    dir_only: bool = False


@dataclass(frozen=True)
class CodeownersFile:
    """Parsed CODEOWNERS content: rules in file order plus parse problems."""

    rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]


def is_valid_owner(handle: str) -> bool:
    """Return True when ``handle`` is a valid ``@user``, ``@org/team`` or email."""
    if not isinstance(handle, str):
        return False
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def _glob_to_regex(glob: str) -> str:
    """Translate a CODEOWNERS glob body (no anchoring) into a regex fragment."""
    out: list[str] = []
    i = 0
    n = len(glob)
    while i < n:
        c = glob[i]
        if c == "*":
            if i + 1 < n and glob[i + 1] == "*":
                at_start = i == 0 or glob[i - 1] == "/"
                end = i + 2
                if at_start and end < n and glob[end] == "/":
                    # "**/" matches zero or more directories.
                    out.append("(?:.*/)?")
                    i = end + 1
                    continue
                out.append(".*")
                i = end
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            close = glob.find("]", i + 1)
            if close == -1:
                out.append(re.escape(c))
            else:
                body = glob[i + 1 : close]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = close + 1
                continue
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


def _compile_pattern(raw: str) -> tuple[re.Pattern[str], bool, bool]:
    """Compile a CODEOWNERS pattern; return ``(regex, anchored, dir_only)``."""
    body = raw
    dir_only = body.endswith("/")
    if dir_only:
        body = body.rstrip("/")
    anchored = "/" in body
    if body.startswith("/"):
        body = body[1:]
    if not body:
        raise ValueError(f"empty pattern: {raw!r}")
    if body.startswith("/") or "//" in body:
        raise ValueError(f"malformed pattern: {raw!r}")
    glob = _glob_to_regex(body)
    prefix = "" if anchored else "(?:.*/)?"
    # A match is either the path itself or any path below a matched directory.
    regex = re.compile(r"^" + prefix + glob + r"(?:/.*)?$" if not dir_only else
                       r"^" + prefix + glob + r"/.*$")
    return regex, anchored, dir_only


def parse_codeowners(text: str) -> CodeownersFile:
    """Parse CODEOWNERS ``text`` into rules and invalid owner reports.

    Raises ``TypeError`` when ``text`` is not a string.  Rules whose owner
    list is empty are kept (they clear ownership).  Malformed owner handles
    are recorded in ``invalid_owners`` as ``(line_no, handle)`` tuples and kept
    out of the rule's owners.  Line numbers are 1-based.
    """
    if not isinstance(text, str):
        raise TypeError("CODEOWNERS text must be a string")
    rules: list[CodeownersRule] = []
    invalid: list[tuple[int, str]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        content = stripped.split("#", 1)[0].strip() if " #" in stripped or "\t#" in stripped else stripped
        parts = content.split()
        if not parts:
            continue
        pattern, owner_tokens = parts[0], parts[1:]
        try:
            regex, anchored, dir_only = _compile_pattern(pattern)
        except ValueError:
            # A malformed pattern is reported as an invalid owner entry for the line.
            invalid.append((line_no, pattern))
            continue
        owners: list[str] = []
        for token in owner_tokens:
            if is_valid_owner(token):
                owners.append(token)
            else:
                invalid.append((line_no, token))
        rules.append(
            CodeownersRule(
                line_no=line_no,
                pattern=pattern,
                owners=tuple(owners),
                regex=regex,
                anchored=anchored,
                dir_only=dir_only,
            )
        )
    return CodeownersFile(rules=tuple(rules), invalid_owners=tuple(invalid))


def _winning_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule matching ``path`` (last match wins), or None."""
    for rule in reversed(rules):
        if rule.regex.match(path):
            return rule
    return None


def _normalise_files(files: Iterable[str]) -> list[str]:
    """Validate and normalise repository file paths (POSIX, relative, sorted, unique)."""
    if isinstance(files, (str, bytes)):
        raise TypeError("files must be an iterable of path strings, not a string")
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, str):
            raise TypeError(f"file path must be a string, got {type(item).__name__}")
        path = item.strip()
        if not path:
            raise ValueError("file path must not be empty")
        if path.startswith("/") or "\\" in path:
            raise ValueError(f"file path must be a relative POSIX path: {item!r}")
        seen.add(path)
    return sorted(seen)


def audit_codeowners(text: str, files: Iterable[str]) -> dict:
    """Audit CODEOWNERS ``text`` against the repository ``files`` list.

    Returns a dict with keys:

    * ``owners``: ``{path: tuple_of_owners}`` for every owned file (sorted).
    * ``unowned``: sorted list of files whose winning rule has no owners or
      that match no rule.
    * ``dead_rules``: sorted list of ``(line_no, pattern)`` for rules that
      never decide the owners of any file in ``files`` (shadowed by later rules
      or matching nothing).
    * ``invalid_owners``: sorted list of ``(line_no, handle)`` for malformed
      owner handles and malformed patterns.
    * ``owner_file_counts``: ``{owner: count}`` sorted by owner; a file owned by
      several owners counts once for each.
    * ``total_files``: number of distinct files audited.
    * ``coverage_percent``: owned files as a percentage of total files, rounded
      to two decimals (``0.0`` when ``files`` is empty).

    Raises ``TypeError`` / ``ValueError`` for malformed input.
    """
    parsed = parse_codeowners(text)
    paths = _normalise_files(files)
    rules = parsed.rules

    owners_map: dict[str, tuple[str, ...]] = {}
    unowned: list[str] = []
    winners: set[int] = set()
    counts: dict[str, int] = {}

    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is None or not rule.owners:
            if rule is not None:
                winners.add(rule.line_no)
            unowned.append(path)
            continue
        winners.add(rule.line_no)
        owners_map[path] = rule.owners
        for owner in rule.owners:
            counts[owner] = counts.get(owner, 0) + 1

    # A rule is dead when no audited file resolves to it.
    dead = sorted(
        (rule.line_no, rule.pattern) for rule in rules if rule.line_no not in winners
    )
    owned_count = len(owners_map)
    total = len(paths)
    coverage = round(100.0 * owned_count / total, 2) if total else 0.0

    return {
        "owners": dict(sorted(owners_map.items())),
        "unowned": unowned,
        "dead_rules": dead,
        "invalid_owners": sorted(parsed.invalid_owners),
        "owner_file_counts": {k: counts[k] for k in sorted(counts)},
        "total_files": total,
        "coverage_percent": coverage,
    }
