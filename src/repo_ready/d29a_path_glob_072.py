"""POSIX path glob matching with ``**``, negation, traversal rejection and sorted output.

Patterns and paths are relative, ``/``-separated strings.  Matching works one
path segment at a time:

* ``*``, ``?`` and ``[...]`` (including ``[!...]``) never cross ``/``;
* a segment that is exactly ``**`` matches zero or more whole segments;
* a pattern beginning with ``!`` is a negation rule.

Rules are applied in order and the last rule that matches a path decides
whether it is selected, so ``["src/**/*.py", "!src/gen/**"]`` selects every
Python file under ``src`` except those under ``src/gen``.  A path that no
positive rule selects is never returned.

Invalid input raises :class:`GlobError` (a ``ValueError``).  Paths and
patterns must be normalized: no absolute paths, no empty, ``.`` or ``..``
segments, no backslashes and no NUL characters.  Only the standard library is
used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "GlobError",
    "GlobRule",
    "glob_paths",
    "match_path",
    "parse_rule",
]

_RECURSIVE = "**"
_NEGATION = "!"
_FORBIDDEN_CHARS = frozenset("\\\0")


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rule collections."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{what} must be a str, got {type(value).__name__}")
    return value


def _split_segments(text: str, what: str, *, allow_empty_body: bool) -> tuple[str, ...]:
    """Validate a relative POSIX path or pattern body and split it into segments."""
    if text == "":
        if allow_empty_body:
            return ()
        raise GlobError(f"{what} must not be empty")
    if text.startswith("/"):
        raise GlobError(f"{what} must be relative, got {text!r}")
    bad = _FORBIDDEN_CHARS.intersection(text)
    if bad:
        raise GlobError(f"{what} contains forbidden character(s) {sorted(bad)!r}: {text!r}")
    segments = tuple(text.split("/"))
    for segment in segments:
        if segment == "":
            raise GlobError(f"{what} has an empty segment (leading, trailing or doubled '/'): {text!r}")
        if segment in (".", ".."):
            raise GlobError(f"{what} must not contain '.' or '..' segments: {text!r}")
    return segments


def _validate_path(path: object) -> tuple[str, ...]:
    text = _check_text(path, "path")
    return _split_segments(text, "path", allow_empty_body=False)


@dataclass(frozen=True)
class GlobRule:
    """A validated glob rule: a pattern and whether it negates earlier matches."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if type(self.negated) is not bool:
            raise GlobError(f"negated must be a bool, got {type(self.negated).__name__}")
        text = _check_text(self.pattern, "pattern")
        _split_segments(text, "pattern", allow_empty_body=False)

    @property
    def segments(self) -> tuple[str, ...]:
        return _split_segments(self.pattern, "pattern", allow_empty_body=False)

    def matches(self, path: str) -> bool:
        """Return True when ``path`` matches this rule's pattern (ignoring negation)."""
        return _segments_match(self.segments, _validate_path(path))


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    value = _check_text(text, "rule")
    if value.startswith(_NEGATION):
        return GlobRule(pattern=value[1:], negated=True)
    return GlobRule(pattern=value, negated=False)


def _segments_match(pattern: Sequence[str], path: Sequence[str]) -> bool:
    """Set-based matcher: ``reachable`` holds the path offsets consumed so far."""
    count = len(path)
    reachable = {0}
    for segment in pattern:
        if not reachable:
            return False
        if segment == _RECURSIVE:
            reachable = set(range(min(reachable), count + 1))
        else:
            reachable = {
                offset + 1
                for offset in reachable
                if offset < count and fnmatchcase(path[offset], segment)
            }
    return count in reachable


def match_path(pattern: str, path: str) -> bool:
    """Return True when the POSIX ``path`` matches the glob ``pattern``.

    The pattern is used as-is: a leading ``!`` is an ordinary character here.
    Use :func:`glob_paths` (or :func:`parse_rule`) for negation.
    """
    return GlobRule(pattern=pattern, negated=False).matches(path)


def _coerce_rules(rules: object) -> tuple[GlobRule, ...]:
    if isinstance(rules, (str, bytes, bytearray, Mapping)) or not isinstance(rules, Iterable):
        raise GlobError(f"rules must be a sequence of str or GlobRule, got {type(rules).__name__}")
    result: list[GlobRule] = []
    for item in rules:
        if isinstance(item, GlobRule):
            result.append(item)
        elif isinstance(item, str):
            result.append(parse_rule(item))
        else:
            raise GlobError(f"rule must be a str or GlobRule, got {type(item).__name__}")
    return tuple(result)


def _coerce_paths(paths: object) -> dict[str, tuple[str, ...]]:
    if isinstance(paths, (str, bytes, bytearray, Mapping)) or not isinstance(paths, Iterable):
        raise GlobError(f"paths must be an iterable of str, got {type(paths).__name__}")
    return {item: _validate_path(item) for item in paths}


def glob_paths(rules: Iterable[str | GlobRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``rules``.

    Each path is tested against every rule in order; the last matching rule
    wins.  A positive rule selects the path, a negated rule (``"!pattern"``)
    removes it.  Paths matched by no rule are not returned.  Empty ``rules``
    or ``paths`` give an empty tuple.
    """
    compiled = _coerce_rules(rules)
    candidates = _coerce_paths(paths)
    selected: list[str] = []
    for path in sorted(candidates):
        segments = candidates[path]
        decision = False
        for rule in compiled:
            if _segments_match(rule.segments, segments):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(selected)
