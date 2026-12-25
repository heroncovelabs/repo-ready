"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

Rules follow GitHub's CODEOWNERS semantics:

* Blank lines and lines whose first non-space character is ``#`` are ignored.
  A trailing ``#`` comment after whitespace is also stripped.
* Each rule is a pattern followed by zero or more owners.  A rule with no
  owners clears ownership for the paths it matches.
* Patterns containing a slash anywhere except at the end are *anchored* to the
  repository root (a leading ``/`` is then dropped).  Other patterns match the
  final path component at any depth, like ``.gitignore``.
* A pattern ending in ``/`` matches a directory and everything beneath it.
* ``*`` matches within one path segment, ``?`` one character, ``**`` any
  number of segments (including zero when it stands alone as a segment).
* Precedence is last-match-wins: the last rule matching a path decides.

Owner handles must be ``@user``, ``@org/team`` or an email address.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CodeownersRule",
    "CodeownersFile",
    "AuditResult",
    "parse_codeowners",
    "compile_pattern",
    "is_valid_owner",
    "resolve_owners",
    "resolve_owners_for_files",
    "audit_coverage",
]

_HANDLE_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:/[A-Za-z0-9_.-]+)?$")
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One parsed CODEOWNERS rule."""

    line_no: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str] = field(compare=False, repr=False)
    anchored: bool = False


@dataclass(frozen=True)
class CodeownersFile:
    """A parsed CODEOWNERS file: its rules in file order."""

    rules: tuple[CodeownersRule, ...]


@dataclass(frozen=True)
class AuditResult:
    """Coverage audit of a file list against a CODEOWNERS file."""

    total_files: int
    owned_files: int
    unowned: tuple[str, ...]
    shadowed_rules: tuple[int, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    per_owner: dict[str, int]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return True when ``handle`` is a ``@user``, ``@org/team`` or email owner."""
    if not isinstance(handle, str):
        return False
    return bool(_HANDLE_RE.match(handle) or _EMAIL_RE.match(handle))


def compile_pattern(pattern: str) -> tuple[re.Pattern[str], bool]:
    """Compile a CODEOWNERS pattern.

    Returns ``(regex, anchored)``.  The regex is matched with ``fullmatch``
    against a POSIX path relative to the repository root.
    """
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("pattern must be a non-empty string")
    body = pattern
    dir_only = body.endswith("/")
    if dir_only:
        body = body.rstrip("/")
    anchored = "/" in body
    if body.startswith("/"):
        body = body[1:]
    if not body:
        raise ValueError(f"pattern {pattern!r} has no path component")

    # Each segment is emitted with its separator folded in, so "**" as a whole
    # segment can match zero directories: "a/**/b" -> "a/(?:.*/)?b".
    segments = body.split("/")
    regex_text = ""
    for i, seg in enumerate(segments):
        last = i == len(segments) - 1
        if seg == "**":
            regex_text += "(?:.*/)?" if not last else ".*"
            continue
        regex_text += _segment_regex(seg)
        if not last:
            regex_text += "/"
    if not anchored:
        # Unanchored names match at any depth.
        regex_text = "(?:.*/)?" + regex_text
    # A matched directory (dir_only, or any name) also covers everything below it.
    regex_text += "(?:/.*)?"
    try:
        regex = re.compile(regex_text)
    except re.error as exc:  # pragma: no cover - defensive
        raise ValueError(f"invalid pattern {pattern!r}: {exc}") from exc
    return regex, anchored


def _segment_regex(seg: str) -> str:
    out: list[str] = []
    for ch in seg:
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def parse_codeowners(text: str) -> CodeownersFile:
    """Parse CODEOWNERS ``text`` into a :class:`CodeownersFile`.

    Owners are kept as written; use :func:`audit_coverage` to validate them.
    Raises ``ValueError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError("CODEOWNERS text must be a string")
    rules: list[CodeownersRule] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for tok in raw.split():
            if tok.startswith("#"):
                break
            tokens.append(tok)
        if not tokens:
            continue
        pattern, owners = tokens[0], tuple(tokens[1:])
        regex, anchored = compile_pattern(pattern)
        rules.append(
            CodeownersRule(
                line_no=line_no,
                pattern=pattern,
                owners=owners,
                regex=regex,
                anchored=anchored,
            )
        )
    return CodeownersFile(rules=tuple(rules))


def _normalise_path(path: str) -> str:
    if not isinstance(path, str) or not path:
        raise ValueError("file path must be a non-empty string")
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    if not p:
        raise ValueError("file path must not be empty after normalisation")
    return p


def _winning_rule(codeowners: CodeownersFile, path: str) -> CodeownersRule | None:
    """Return the last rule matching ``path`` (last match wins), or None."""
    winner: CodeownersRule | None = None
    for rule in codeowners.rules:
        if rule.regex.fullmatch(path):
            winner = rule
    return winner


def resolve_owners(codeowners: CodeownersFile, path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``.

    The last matching rule decides.  A matching rule without owners, or no
    matching rule at all, yields an empty tuple (unowned).
    """
    norm = _normalise_path(path)
    winner = _winning_rule(codeowners, norm)
    return winner.owners if winner is not None else ()


def audit_coverage(codeowners: CodeownersFile, files: Iterable[str]) -> AuditResult:
    """Audit ``files`` against ``codeowners``.

    * ``unowned``: sorted paths with no effective owner.
    * ``shadowed_rules``: line numbers of rules that never decide ownership for
      any file in the list (dead rules, or rules fully overridden by later ones).
    * ``invalid_owners``: ``(line_no, handle)`` for every malformed owner handle.
    * ``per_owner``: owner -> number of files it effectively owns, sorted by owner.
    * ``coverage_percent``: owned / total * 100 rounded to 2 places; 100.0 when
      there are no files.

    Duplicate paths are counted once.  Raises ``ValueError`` on a non-string
    ``codeowners`` argument or a malformed path.
    """
    if not isinstance(codeowners, CodeownersFile):
        raise ValueError("codeowners must be a CodeownersFile")
    paths = sorted({_normalise_path(p) for p in files})

    deciding: set[int] = set()
    unowned: list[str] = []
    counts: dict[str, int] = {}
    for path in paths:
        winner = _winning_rule(codeowners, path)
        if winner is None or not winner.owners:
            unowned.append(path)
            if winner is not None:
                deciding.add(winner.line_no)
            continue
        deciding.add(winner.line_no)
        for owner in winner.owners:
            counts[owner] = counts.get(owner, 0) + 1

    shadowed = tuple(
        rule.line_no for rule in codeowners.rules if rule.line_no not in deciding
    )
    invalid = tuple(
        (rule.line_no, owner)
        for rule in codeowners.rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    )
    total = len(paths)
    owned = total - len(unowned)
    coverage = round(owned * 100.0 / total, 2) if total else 100.0
    return AuditResult(
        total_files=total,
        owned_files=owned,
        unowned=tuple(unowned),
        shadowed_rules=shadowed,
        invalid_owners=invalid,
        per_owner={owner: counts[owner] for owner in sorted(counts)},
        coverage_percent=coverage,
    )


def resolve_owners_for_files(
    codeowners: CodeownersFile, files: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return ``{path: owners}`` for every path in ``files``, sorted by path.

    Each path is normalised as in :func:`resolve_owners`; duplicates collapse
    into one key.  Unowned paths map to an empty tuple.  Raises ``ValueError``
    for a non-CodeownersFile ``codeowners`` or a malformed path.
    """
    if not isinstance(codeowners, CodeownersFile):
        raise ValueError("codeowners must be a CodeownersFile")
    paths = sorted({_normalise_path(p) for p in files})
    return {path: resolve_owners(codeowners, path) for path in paths}
