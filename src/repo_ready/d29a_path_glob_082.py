"""POSIX-style glob matching for repository-relative paths (variant d29a-082).

Patterns and paths are plain ``str`` values using ``/`` as the separator.

Matching rules:

* ``*`` matches any run of characters within one path segment, ``?`` matches
  exactly one character, and ``[...]`` matches one character from a class
  (``[!...]`` or ``[^...]`` negates it, ``a-z`` denotes a range).
* A segment that is exactly ``**`` matches zero or more whole segments.
* Wildcards never match a leading ``.`` of a segment unless the pattern names
  the dot explicitly (POSIX pathname expansion rule), and ``**`` never descends
  into dot-segments through wildcards.
* A pattern prefixed with ``!`` is a negation rule.  Rules are applied in
  order and the last rule that matches a path decides whether it is kept, so
  a path is returned only if it matches at least one positive rule and its
  last matching rule is positive.

Malformed input is rejected with :class:`PathGlobError` (a ``ValueError``);
values of the wrong Python type raise ``TypeError``.  Rejected inputs include
absolute paths, empty segments, ``.``/``..`` segments (traversal), backslashes,
NUL or other control characters, over-long values, and malformed brackets or
misplaced ``**``.  Results are returned sorted by code point and de-duplicated.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "MAX_TEXT_LENGTH",
    "GlobRule",
    "PathGlobError",
    "parse_rule",
    "parse_rules",
    "path_glob",
    "validate_path",
    "validate_pattern",
    "glob_match",
]

MAX_TEXT_LENGTH = 4096
"""Longest accepted pattern or path, in characters."""

_NEGATION = "!"
_RECURSIVE = "**"
_DOT = "."
_DOTDOT = ".."
_SEPARATOR = "/"
_BACKSLASH = "\\"
_CLASS_NEGATORS = ("!", "^")


class PathGlobError(ValueError):
    """Raised for malformed patterns, paths or rules."""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if len(value) > MAX_TEXT_LENGTH:
        raise PathGlobError(f"{what} exceeds {MAX_TEXT_LENGTH} characters")
    for ch in value:
        if ch == "\x00" or ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise PathGlobError(f"{what} contains a control character: {ch!r}")
        if ch == _BACKSLASH:
            raise PathGlobError(f"{what} must use '/' separators, not backslashes")
    return value


def _split_segments(text: str, what: str) -> list[str]:
    if text.startswith(_SEPARATOR):
        raise PathGlobError(f"{what} must be relative: {text!r}")
    if text.endswith(_SEPARATOR):
        raise PathGlobError(f"{what} must not end with '/': {text!r}")
    segments = text.split(_SEPARATOR)
    for seg in segments:
        if seg == "":
            raise PathGlobError(f"{what} contains an empty segment: {text!r}")
        if seg == _DOT or seg == _DOTDOT:
            raise PathGlobError(f"{what} contains a '{seg}' segment: {text!r}")
    return segments


def validate_path(path: object) -> str:
    """Return ``path`` if it is a canonical repository-relative path.

    Raises ``TypeError`` for non-``str`` values and :class:`PathGlobError` for
    empty, absolute, traversing (``..``), non-canonical or malformed paths.
    """
    text = _check_text(path, "path")
    _split_segments(text, "path")
    return text


def _compile_class(body: str, text: str) -> tuple[str, bool, tuple[tuple[str, str], ...]]:
    """Parse the inside of ``[...]``; ``body`` excludes the brackets."""
    negated = bool(body) and body[0] in _CLASS_NEGATORS
    i = 1 if negated else 0
    ranges: list[tuple[str, str]] = []
    while i < len(body):
        lo = body[i]
        if i + 2 < len(body) and body[i + 1] == "-":
            hi = body[i + 2]
            if hi < lo:
                raise PathGlobError(f"reversed range in bracket expression: {text!r}")
            ranges.append((lo, hi))
            i += 3
        else:
            ranges.append((lo, lo))
            i += 1
    if not ranges:
        raise PathGlobError(f"empty bracket expression: {text!r}")
    return ("C", negated, tuple(ranges))


def _compile_segment(seg: str, text: str) -> tuple[tuple, ...]:
    """Turn one pattern segment into a tuple of matcher tokens."""
    tokens: list[tuple] = []
    i = 0
    n = len(seg)
    while i < n:
        ch = seg[i]
        if ch == "*":
            tokens.append(("*",))
        elif ch == "?":
            tokens.append(("?",))
        elif ch == "[":
            end = i + 1
            if end < n and seg[end] in _CLASS_NEGATORS:
                end += 1
            if end < n and seg[end] == "]":  # ']' first is a literal member
                end += 1
            while end < n and seg[end] != "]":
                end += 1
            if end >= n:
                raise PathGlobError(f"unclosed bracket expression: {text!r}")
            tokens.append(_compile_class(seg[i + 1 : end], text))
            i = end
        elif ch == "]":
            raise PathGlobError(f"unmatched ']': {text!r}")
        else:
            tokens.append(("L", ch))
        i += 1
    return tuple(tokens)


def _compile_pattern_body(text: str) -> tuple[tuple[tuple, ...] | str, ...]:
    """Compile a pattern (without negation) into segment matchers.

    A segment equal to ``**`` is returned as the string ``"**"``.
    """
    compiled: list[tuple[tuple, ...] | str] = []
    for seg in _split_segments(text, "pattern"):
        if _RECURSIVE in seg:
            if seg != _RECURSIVE:
                raise PathGlobError(f"'**' must be a whole segment: {text!r}")
            compiled.append(_RECURSIVE)
        else:
            compiled.append(_compile_segment(seg, text))
    return tuple(compiled)


def validate_pattern(pattern: object) -> str:
    """Return ``pattern`` if it is a well-formed glob (no negation prefix).

    Raises ``TypeError`` for non-``str`` values and :class:`PathGlobError` for
    malformed patterns.
    """
    text = _check_text(pattern, "pattern")
    if text.startswith(_NEGATION):
        raise PathGlobError(f"pattern must not start with '!'; use a negated GlobRule: {text!r}")
    _compile_pattern_body(text)
    return text


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern plus whether it negates (``!``) the match."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError(f"pattern must be str, not {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise TypeError(f"negated must be bool, not {type(self.negated).__name__}")
        validate_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return True if this rule's pattern matches ``path``."""
        return glob_match(self.pattern, path)


def parse_rule(text: object) -> GlobRule:
    """Parse ``"!pattern"`` or ``"pattern"`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise TypeError(f"rule must be str, not {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    if not body:
        raise PathGlobError(f"rule has no pattern after '!': {text!r}")
    return GlobRule(pattern=body, negated=negated)


def parse_rules(texts: object) -> tuple[GlobRule, ...]:
    """Parse an iterable of rule strings (order preserved)."""
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Iterable):
        raise TypeError("rules must be an iterable of str, not " + type(texts).__name__)
    return tuple(parse_rule(item) for item in texts)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _token_matches(token: tuple, ch: str, leading: bool) -> bool:
    kind = token[0]
    if leading and ch == _DOT:
        # wildcards never match a leading dot; only an explicit dot does
        if kind == "L":
            return token[1] == _DOT
        if kind == "C":
            return not token[1] and any(lo <= _DOT <= hi for lo, hi in token[2])
        return False
    if kind == "L":
        return token[1] == ch
    if kind == "?":
        return True
    if kind == "C":
        inside = any(lo <= ch <= hi for lo, hi in token[2])
        return inside != token[1]
    raise AssertionError(f"unexpected token {token!r}")  # pragma: no cover


def _segment_matches(tokens: tuple[tuple, ...], name: str) -> bool:
    count = len(name)

    @lru_cache(maxsize=None)
    def rec(ti: int, ni: int) -> bool:
        if ti == len(tokens):
            return ni == count
        token = tokens[ti]
        if token[0] == "*":
            if rec(ti + 1, ni):
                return True
            if ni < count and not (ni == 0 and name[0] == _DOT):
                return rec(ti, ni + 1)
            return False
        if ni >= count:
            return False
        if not _token_matches(token, name[ni], ni == 0):
            return False
        return rec(ti + 1, ni + 1)

    try:
        return rec(0, 0)
    finally:
        rec.cache_clear()


def _path_matches(pattern: tuple, segments: tuple[str, ...]) -> bool:
    @lru_cache(maxsize=None)
    def rec(pi: int, si: int) -> bool:
        if pi == len(pattern):
            return si == len(segments)
        part = pattern[pi]
        if part == _RECURSIVE:
            if rec(pi + 1, si):
                return True
            if si < len(segments) and not segments[si].startswith(_DOT):
                return rec(pi, si + 1)
            return False
        if si >= len(segments):
            return False
        if not _segment_matches(part, segments[si]):
            return False
        return rec(pi + 1, si + 1)

    try:
        return rec(0, 0)
    finally:
        rec.cache_clear()


def glob_match(pattern: object, path: object) -> bool:
    """Return True if the validated ``path`` matches the validated ``pattern``."""
    pat = _compile_pattern_body(validate_pattern(pattern))
    text = validate_path(path)
    return _path_matches(pat, tuple(text.split(_SEPARATOR)))


def path_glob(
    paths: object,
    rules: object,
) -> tuple[str, ...]:
    """Return the sorted, unique ``paths`` selected by ``rules``.

    ``rules`` is an iterable whose items are pattern strings (``"!"`` prefix
    negates) or :class:`GlobRule` instances.  Rules apply in order; the last
    rule matching a path decides it, and a path needs a final positive match.
    Every path is validated even if no rule matches it.  Empty ``paths`` or
    ``rules`` yield ``()``.
    """
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of str, not " + type(paths).__name__)
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise TypeError("rules must be an iterable, not " + type(rules).__name__)

    compiled: list[tuple[bool, tuple]] = []
    for item in rules:
        rule: GlobRule
        if isinstance(item, GlobRule):
            rule = item
        elif isinstance(item, str):
            rule = parse_rule(item)
        else:
            raise TypeError(f"rule must be str or GlobRule, not {type(item).__name__}")
        compiled.append((rule.negated, _compile_pattern_body(validate_pattern(rule.pattern))))

    selected: set[str] = set()
    for raw in paths:
        text = validate_path(raw)
        segments = tuple(text.split(_SEPARATOR))
        keep = False
        for negated, pat in compiled:
            if _path_matches(pat, segments):
                keep = not negated
        if keep:
            selected.add(text)
    return tuple(sorted(selected))

