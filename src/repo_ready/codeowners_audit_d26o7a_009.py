"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

Rules follow GitHub's CODEOWNERS semantics:

* Lines are split on whitespace; a line whose first non-space character is
  ``#`` is a comment, and blank lines are ignored.  A trailing ``# comment``
  on a rule line is stripped.
* The first token is the pattern; the remaining tokens are owners.  A rule
  with no owners is valid and means "unowned" (it removes ownership).
* Owners must be ``@user``, ``@org/team`` or an email address.  Invalid
  handles are reported, not silently dropped.
* Precedence is last-match-wins: the last rule in the file matching a path
  decides the owners.
* A pattern without a slash in its body matches at any depth
  (``*.js``).  A pattern containing a slash in its body (leading or
  internal) is anchored to the repository root (``/docs/*``, ``src/app``).
  A trailing slash matches a directory and everything below it.
* ``*`` matches within one path segment, ``**`` matches across segments,
  ``?`` matches one non-slash character.  A pattern that names a directory
  (or a prefix of one) covers all files beneath it.

Dead rules are valid rules that are never the effective (last) match for
any file in the supplied file list, so they have no effect on the audit.
Detection is based on the supplied files, so results are deterministic.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "CodeownersRule",
    "CodeownersFile",
    "ParseIssue",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
    "audit_codeowners",
    "is_valid_owner",
]

UNOWNED = "<unowned>"

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9_.-]+$")
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


@dataclass(frozen=True)
class ParseIssue:
    """A problem found while parsing a CODEOWNERS file."""

    line_no: int
    text: str
    message: str


@dataclass(frozen=True)
class CodeownersRule:
    """A single parsed CODEOWNERS rule."""

    line_no: int
    pattern: str
    owners: tuple[str, ...]
    anchored: bool
    regex: re.Pattern[str] = field(compare=False, repr=False)


@dataclass(frozen=True)
class CodeownersFile:
    """Parsed CODEOWNERS content: valid rules in file order plus issues."""

    rules: tuple[CodeownersRule, ...]
    issues: tuple[ParseIssue, ...]


def is_valid_owner(owner: str) -> bool:
    """Return True for ``@user``, ``@org/team`` or an email address."""
    if not isinstance(owner, str):
        return False
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _glob_to_regex(body: str) -> str:
    """Translate a CODEOWNERS glob body (no leading slash) to a regex fragment."""
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "*":
            if i + 1 < n and body[i + 1] == "*":
                # "**/" matches zero or more directories; "**" alone matches anything.
                if i + 2 < n and body[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(ch))
        i += 1
    return "".join(out)


def _compile_pattern(pattern: str) -> tuple[re.Pattern[str], bool]:
    """Compile a CODEOWNERS pattern; return ``(regex, anchored)``.

    The regex is matched with ``fullmatch`` against a repo-relative POSIX
    path with no leading slash.
    """
    anchored = "/" in pattern.rstrip("/").lstrip("/") or pattern.startswith("/")
    body = pattern.lstrip("/")
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    prefix = "" if anchored else "(?:.*/)?"
    core = _glob_to_regex(body)
    # A pattern names a file or directory; anything beneath it also matches.
    # Trailing "/" marks a directory; a directory covers its contents, and a
    # plain name also covers its contents when it is a directory, so both
    # forms match the name itself or anything beneath it.
    del dir_only
    regex = f"{prefix}{core}(?:/.*)?"
    return re.compile(regex), anchored


def pattern_matches(pattern: str, path: str) -> bool:
    """Return True when CODEOWNERS ``pattern`` covers repo-relative ``path``."""
    if not isinstance(pattern, str) or not isinstance(path, str):
        raise TypeError("pattern and path must be strings")
    if not pattern.strip() or not path:
        return False
    regex, _ = _compile_pattern(pattern.strip())
    return regex.fullmatch(path.lstrip("/")) is not None


def parse_codeowners(text: str) -> CodeownersFile:
    """Parse CODEOWNERS ``text`` into rules (file order) and parse issues.

    Raises ``TypeError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    rules: list[CodeownersRule] = []
    issues: list[ParseIssue] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Strip an inline comment that starts at a whitespace-separated "#".
        content = re.split(r"\s+#", stripped, maxsplit=1)[0].strip()
        tokens = content.split()
        pattern = tokens[0]
        owners = tuple(tokens[1:])
        bad = [o for o in owners if not is_valid_owner(o)]
        if bad:
            issues.append(
                ParseIssue(line_no, raw, "invalid owner: " + ", ".join(bad))
            )
            continue
        anchored = "/" in pattern.rstrip("/").lstrip("/") or pattern.startswith("/")
        regex, _ = _compile_pattern(pattern)
        rules.append(CodeownersRule(line_no, pattern, owners, anchored, regex))
    return CodeownersFile(tuple(rules), tuple(issues))


def resolve_owners(parsed: CodeownersFile, path: str) -> tuple[str, ...]:
    """Return owners of ``path`` under last-match-wins; ``()`` when unowned."""
    path = path.lstrip("/")
    for rule in reversed(parsed.rules):
        if rule.regex.fullmatch(path):
            return rule.owners
    return ()


def audit_codeowners(
    text: str,
    files: Iterable[str],
) -> dict:
    """Audit CODEOWNERS ``text`` against repository ``files``.

    Returns a dict with keys:

    * ``owners``: ``{owner: count}`` for every owner that owns at least one
      file, sorted by owner name.  Files with several owners count once for
      each owner.
    * ``owners_by_file``: ``{path: [owners]}`` for every distinct file, with
      an empty list for unowned files.
    * ``unowned``: sorted list of files with no effective owner.
    * ``coverage_pct``: percentage (rounded to 2 places) of files with at
      least one owner; ``100.0`` when there are no files.
    * ``total_files``: number of distinct files audited.
    * ``invalid_owners``: ``{"line", "text", "message"}`` dicts for rules with
      malformed owner handles (those rules are not applied).
    * ``dead_rules``: line numbers of rules that can never be the effective
      match for any supplied file because a later rule matches every file
      they match.

    Raises ``TypeError`` when ``files`` contains non-strings.
    """
    parsed = parse_codeowners(text)
    file_list: list[str] = []
    for item in files:
        if not isinstance(item, str):
            raise TypeError("files must contain strings")
        file_list.append(item.lstrip("/"))
    unique_files = sorted(set(file_list))

    owner_counts: dict[str, int] = {}
    unowned: list[str] = []
    owners_by_file: dict[str, list[str]] = {}
    effective_rule_lines: set[int] = set()
    for path in unique_files:
        matched = None
        for rule in reversed(parsed.rules):
            if rule.regex.fullmatch(path):
                matched = rule
                break
        if matched is not None:
            # The winning (last) rule is effective even when it removes ownership.
            effective_rule_lines.add(matched.line_no)
        owners_by_file[path] = list(matched.owners) if matched is not None else []
        if matched is None or not matched.owners:
            unowned.append(path)
            continue
        for owner in matched.owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    # A rule is dead when no supplied file resolves to it.  Rules that
    # actually match some file but lose to a later rule are also dead.
    dead_rules = sorted(
        rule.line_no
        for rule in parsed.rules
        if rule.line_no not in effective_rule_lines
    )

    total = len(unique_files)
    covered = total - len(unowned)
    coverage = round(100.0 * covered / total, 2) if total else 100.0

    return {
        "owners": {k: owner_counts[k] for k in sorted(owner_counts)},
        "owners_by_file": owners_by_file,
        "unowned": unowned,
        "coverage_pct": coverage,
        "total_files": total,
        "invalid_owners": [
            {"line": issue.line_no, "text": issue.text, "message": issue.message}
            for issue in parsed.issues
        ],
        "dead_rules": dead_rules,
    }
