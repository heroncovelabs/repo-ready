"""POSIX path glob matching with ``**``, negation rules and traversal rejection.

A *pattern* is a relative POSIX path whose segments may use the ``fnmatch``
wildcards ``*``, ``?`` and ``[...]``; these never match across ``/``.  A segment
that is exactly ``**`` matches zero or more whole path segments.  ``**`` used
inside a longer segment is rejected.

A *rule* is a pattern with an optional leading ``!``.  :func:`path_glob` applies
the rules in order, gitignore style: the last rule that matches a path decides
whether it is selected, so ``["src/**", "!src/gen/**"]`` selects everything under
``src`` except ``src/gen``.  A path matched by no rule is not selected.

Paths and patterns are validated strictly.  They must be non-empty ``str``
values, relative, free of control characters and backslashes, contain no empty,
``.`` or ``..`` segments and no trailing slash.  Any violation raises
:class:`PathGlobError`; nothing is silently skipped.

Results are unique and sorted by Unicode code point, so output is deterministic.
The module uses only the standard library.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "MAX_LENGTH",
    "NEGATION_PREFIX",
    "PathGlobError",
    "GlobRule",
    "validate_path",
    "validate_pattern",
    "parse_rule",
    "glob_match",
    "path_glob",
]

MAX_LENGTH = 4096
"""Longest accepted pattern or path, in characters."""

NEGATION_PREFIX = "!"
_RECURSIVE = "**"
_CURRENT = "."
_PARENT = ".."
_FORBIDDEN_CHARS = frozenset("\\")


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules, paths or argument types."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a str, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if len(value) > MAX_LENGTH:
        raise PathGlobError(f"{what} is longer than {MAX_LENGTH} characters")
    for ch in value:
        if ord(ch) < 32 or ord(ch) == 127:
            raise PathGlobError(f"{what} contains a control character: {ord(ch):#04x}")
        if ch in _FORBIDDEN_CHARS:
            raise PathGlobError(f"{what} contains a backslash: {value!r}")
    if value.startswith("/"):
        raise PathGlobError(f"{what} must be relative, got {value!r}")
    if value.endswith("/"):
        raise PathGlobError(f"{what} must not end with '/': {value!r}")
    return value


def validate_path(path: object) -> str:
    """Return ``path`` if it is a well-formed relative file path, else raise."""
    text = _check_text(path, "path")
    for segment in text.split("/"):
        if segment in ("", _CURRENT, _PARENT):
            raise PathGlobError(f"path has an invalid segment {segment!r}: {text!r}")
    return text


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob pattern, else raise."""
    text = _check_text(pattern, "pattern")
    for segment in text.split("/"):
        if segment in ("", _CURRENT, _PARENT):
            raise PathGlobError(f"pattern has an invalid segment {segment!r}: {text!r}")
        if segment != _RECURSIVE and _RECURSIVE in segment:
            raise PathGlobError(f"'**' must be a whole segment: {text!r}")
    return text


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it negates (``!``) earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        validate_pattern(self.pattern)
        if not isinstance(self.negated, bool):
            raise PathGlobError(f"negated must be a bool, got {type(self.negated).__name__}")


def parse_rule(raw: object) -> GlobRule:
    """Parse ``"!pattern"`` or ``"pattern"``; a :class:`GlobRule` passes through."""
    if isinstance(raw, GlobRule):
        return raw
    text = _check_text(raw, "rule")
    if text.startswith(NEGATION_PREFIX):
        return GlobRule(validate_pattern(text[len(NEGATION_PREFIX):]), negated=True)
    return GlobRule(validate_pattern(text), negated=False)


def glob_match(pattern: object, path: object) -> bool:
    """Return True when the validated ``path`` matches the validated ``pattern``."""
    pat = validate_pattern(pattern).split("/")
    segs = validate_path(path).split("/")
    n, m = len(pat), len(segs)
    # reach[j] == True means pat[i:] matches segs[j:]; computed from the end.
    reach = [False] * (m + 1)
    reach[m] = True
    for i in range(n - 1, -1, -1):
        nxt = [False] * (m + 1)
        if pat[i] == _RECURSIVE:
            # Zero segments (reach[j]) or one more segment consumed by "**" (nxt[j+1]).
            for j in range(m, -1, -1):
                nxt[j] = reach[j] or (j < m and nxt[j + 1])
        else:
            for j in range(m):
                nxt[j] = fnmatchcase(segs[j], pat[i]) and reach[j + 1]
        reach = nxt
    return reach[0]


def path_glob(rules: Sequence[object], paths: Sequence[object]) -> tuple[str, ...]:
    """Return the sorted, unique paths selected by the ordered ``rules``.

    ``rules`` and ``paths`` must be lists or tuples (a bare ``str`` is rejected).
    Each rule is a ``"pattern"``, a ``"!pattern"`` or a :class:`GlobRule`.  A
    path is selected when the last rule matching it is not negated.  Every
    rule and path is validated before any matching happens.
    """
    if isinstance(rules, (str, bytes)) or not isinstance(rules, (list, tuple)):
        raise PathGlobError(f"rules must be a list or tuple, got {type(rules).__name__}")
    if isinstance(paths, (str, bytes)) or not isinstance(paths, (list, tuple)):
        raise PathGlobError(f"paths must be a list or tuple, got {type(paths).__name__}")
    parsed = [parse_rule(rule) for rule in rules]
    checked = {validate_path(path) for path in paths}
    selected = []
    for path in sorted(checked):
        verdict = False
        for rule in parsed:
            if glob_match(rule.pattern, path):
                verdict = not rule.negated
        if verdict:
            selected.append(path)
    return tuple(selected)
