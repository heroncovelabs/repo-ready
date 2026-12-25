"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

Semantics follow GitHub's CODEOWNERS rules:

* Blank lines and lines whose first non-space character is ``#`` are ignored.
  A ``#`` after whitespace starts an inline comment only when it begins a token.
* Each rule is a pattern followed by one or more owners.  A pattern with no
  owners is an "unowning" rule: it clears ownership for matching paths.
* Patterns are matched against repository-relative POSIX paths.
  - A pattern containing a ``/`` other than a trailing one is *anchored* to the
    root (a leading ``/`` is stripped).  Otherwise it may match at any depth.
  - A trailing ``/`` matches directories: the pattern covers everything below.
  - ``*`` matches within one path segment, ``?`` one character, ``**`` any
    number of segments (``**`` as a whole segment).
* Last matching rule wins.  A file with no matching rule is unowned.
* A rule is *dead* when every file it would match is claimed by a later rule.
  This is detected over the file list supplied to the auditor.
* Owner handles must be ``@user``, ``@org/team`` or an email address.

Only the Python standard library is used; all results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "CodeownersRule",
    "CodeownersError",
    "parse_codeowners",
    "compile_pattern",
    "pattern_matches",
    "resolve_owners",
    "resolve_file_owners",
    "audit_coverage",
    "is_valid_owner",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


class CodeownersError(ValueError):
    """Raised for malformed CODEOWNERS input or invalid arguments."""


@dataclass(frozen=True)
class CodeownersRule:
    """One parsed CODEOWNERS rule.

    ``line`` is the 1-based source line number, ``pattern`` the raw pattern as
    written, ``owners`` the tuple of owner handles (empty for an unowning rule).
    """

    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str] = field(compare=False, repr=False)


def is_valid_owner(owner: str) -> bool:
    """Return True when ``owner`` is ``@user``, ``@org/team`` or an email."""
    if not isinstance(owner, str):
        return False
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS path pattern into an anchored regular expression.

    Raises ``CodeownersError`` for an empty pattern.
    """
    if not isinstance(pattern, str):
        raise CodeownersError("pattern must be a string")
    raw = pattern
    if raw == "" or raw == "/":
        raise CodeownersError("pattern must not be empty")
    if "\\" in raw:
        raise CodeownersError(f"backslash not allowed in pattern: {raw!r}")

    dir_only = raw.endswith("/")
    body = raw[:-1] if dir_only else raw
    if body == "":
        raise CodeownersError("pattern must name a path")

    # A pattern with a slash (other than a trailing one) is anchored to the root.
    anchored = "/" in body
    if body.startswith("/"):
        body = body[1:]
        if body == "":
            raise CodeownersError("pattern must name a path")

    segments = body.split("/")
    if any(seg == "" for seg in segments):
        raise CodeownersError(f"empty path segment in pattern: {raw!r}")

    parts: list[str] = []
    for index, seg in enumerate(segments):
        last = index == len(segments) - 1
        if seg == "**":
            if last:
                parts.append(".*")
            else:
                parts.append("(?:[^/]+/)*")
            continue
        if "**" in seg:
            raise CodeownersError(f"'**' must be a whole path segment: {raw!r}")
        seg_re = []
        for ch in seg:
            if ch == "*":
                seg_re.append("[^/]*")
            elif ch == "?":
                seg_re.append("[^/]")
            else:
                seg_re.append(re.escape(ch))
        body_re = "".join(seg_re)
        if last:
            parts.append(body_re)
        else:
            parts.append(body_re + "/")

    core = "".join(parts)
    # Ensure the remaining segments end on a segment boundary.  Trailing "/"
    # (directory rule) means the match must be followed by "/" + anything.
    if dir_only:
        tail = "/.*"
    else:
        tail = "(?:/.*)?"
    if anchored:
        full = "^" + core + tail + "$"
    else:
        full = "^(?:.*/)?" + core + tail + "$"
    return re.compile(full)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return True when CODEOWNERS ``pattern`` matches repository ``path``."""
    if not isinstance(path, str) or path == "":
        raise CodeownersError("path must be a non-empty string")
    return bool(compile_pattern(pattern).match(path.lstrip("/")))


def parse_codeowners(text: str) -> list[CodeownersRule]:
    """Parse CODEOWNERS ``text`` into rules, in file order.

    Raises ``CodeownersError`` on a malformed pattern or an invalid owner
    handle; the message names the 1-based line number.
    """
    if not isinstance(text, str):
        raise CodeownersError("CODEOWNERS text must be a string")
    rules: list[CodeownersRule] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        tokens: list[str] = []
        for tok in stripped.split():
            if tok.startswith("#"):
                break
            tokens.append(tok)
        pattern, owners = tokens[0], tuple(tokens[1:])
        try:
            regex = compile_pattern(pattern)
        except CodeownersError as exc:
            raise CodeownersError(f"line {lineno}: {exc}") from None
        for owner in owners:
            if not is_valid_owner(owner):
                raise CodeownersError(f"line {lineno}: invalid owner handle {owner!r}")
        rules.append(CodeownersRule(lineno, pattern, owners, regex))
    return rules


def _winning_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule matching ``path`` (last match wins), or None."""
    for rule in reversed(rules):
        if rule.regex.match(path):
            return rule
    return None


def _norm_path(path: str) -> str:
    if not isinstance(path, str) or path.strip() == "":
        raise CodeownersError("file paths must be non-empty strings")
    return path.lstrip("/")


def resolve_owners(rules: Sequence[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; an empty tuple means unowned.

    The last matching rule decides.  An unowning rule (no owners) yields ``()``.
    """
    rule = _winning_rule(rules, _norm_path(path))
    return rule.owners if rule is not None else ()


def audit_coverage(
    rules: Sequence[CodeownersRule],
    files: Iterable[str],
) -> dict:
    """Audit ownership coverage of ``files`` against ``rules``.

    Returns a dict with keys:

    * ``files_total``: number of distinct files supplied.
    * ``owned``: number of files with at least one owner.
    * ``unowned``: sorted list of files with no effective owner.
    * ``coverage_pct``: owned / total * 100, rounded to 2 places (100.0 when empty).
    * ``per_owner``: ``{owner: count}`` sorted by owner, counting files whose
      winning rule lists that owner.
    * ``dead_rules``: sorted line numbers of rules that win for no supplied file.
    * ``invalid_owners``: sorted owner handles from rules that are not valid.

    Raises ``CodeownersError`` for empty or non-string file paths.
    """
    unique = sorted({_norm_path(f) for f in files})
    per_owner: dict[str, int] = {}
    unowned: list[str] = []
    winners: set[int] = set()
    owned = 0

    for path in unique:
        rule = _winning_rule(rules, path)
        if rule is None or not rule.owners:
            unowned.append(path)
            if rule is not None:
                winners.add(rule.line)
            continue
        winners.add(rule.line)
        owned += 1
        for owner in rule.owners:
            per_owner[owner] = per_owner.get(owner, 0) + 1

    total = len(unique)
    coverage = round(owned * 100.0 / total, 2) if total else 100.0
    dead = sorted(rule.line for rule in rules if rule.line not in winners)
    invalid = sorted(
        {owner for rule in rules for owner in rule.owners if not is_valid_owner(owner)}
    )
    return {
        "files_total": total,
        "owned": owned,
        "unowned": unowned,
        "coverage_pct": coverage,
        "per_owner": dict(sorted(per_owner.items())),
        "dead_rules": dead,
        "invalid_owners": invalid,
    }


def resolve_file_owners(
    rules: Sequence[CodeownersRule],
    files: Iterable[str],
) -> dict[str, tuple[str, ...]]:
    """Resolve the effective owners of every path in ``files``.

    Returns ``{path: owners}`` with keys sorted; an empty tuple marks an
    unowned path.  Duplicate input paths collapse to one key.  Raises
    ``CodeownersError`` for an empty or non-string path.
    """
    result: dict[str, tuple[str, ...]] = {}
    for path in sorted({_norm_path(f) for f in files}):
        rule = _winning_rule(rules, path)
        result[path] = rule.owners if rule is not None else ()
    return result
