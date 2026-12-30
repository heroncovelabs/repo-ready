"""POSIX-style glob matching for repository-relative paths (variant d30b-032).

Patterns and paths are ``/``-separated, relative and normalised:

* no empty segments, no leading ``/``, no trailing ``/``;
* no ``.`` or ``..`` segments (traversal is rejected, not resolved);
* no NUL characters and no backslashes.

Within a segment, ``*``, ``?`` and ``[...]`` never match ``/``.  A segment
that is exactly ``**`` matches zero or more whole segments.  As in POSIX
shells, a wildcard does not match a leading ``.`` in a name unless the
pattern segment itself starts with ``.``; ``**`` never descends into hidden
names either.

:func:`path_glob` evaluates an ordered list of rules.  A rule written as
``!pattern`` is a negation.  Each path is included only if the last rule
matching it is a positive rule, so later negations carve exceptions out of
earlier includes.  The result is de-duplicated and sorted by code point, so
the output is deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "GlobError",
    "GlobRule",
    "parse_rule",
    "validate_path",
    "match_path",
    "path_glob",
]

_RECURSIVE = "**"
_NEGATION = "!"
_WILDCARD_START = frozenset("*?[")


class GlobError(ValueError):
    """Raised for malformed patterns, malformed paths or wrong argument types."""


@dataclass(frozen=True)
class GlobRule:
    """A validated glob pattern and whether it negates earlier matches."""

    pattern: str
    negated: bool = False


def _check_common(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise GlobError(f"{what} must be a str, not {type(value).__name__}")
    if value == "":
        raise GlobError(f"{what} must not be empty")
    if "\x00" in value:
        raise GlobError(f"{what} must not contain NUL characters: {value!r}")
    if "\\" in value:
        raise GlobError(f"{what} must not contain backslashes: {value!r}")
    if value.startswith("/"):
        raise GlobError(f"{what} must be relative, not absolute: {value!r}")
    if value.endswith("/"):
        raise GlobError(f"{what} must not end with '/': {value!r}")
    return value


def _split_checked(value: str, what: str) -> tuple[str, ...]:
    segments = tuple(value.split("/"))
    for seg in segments:
        if seg == "":
            raise GlobError(f"{what} must not contain empty segments: {value!r}")
        if seg in (".", ".."):
            raise GlobError(f"{what} must not contain '.' or '..' segments: {value!r}")
    return segments


def validate_path(path: object) -> str:
    """Return ``path`` if it is a valid normalised relative path, else raise :class:`GlobError`."""
    value = _check_common(path, "path")
    _split_checked(value, "path")
    return value


def parse_rule(text: object) -> GlobRule:
    """Parse ``text`` (optionally prefixed with ``!``) into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a str, not {type(text).__name__}")
    negated = text.startswith(_NEGATION)
    body = text[1:] if negated else text
    if body.startswith(_NEGATION):
        raise GlobError(f"rule may carry only one leading '!': {text!r}")
    value = _check_common(body, "pattern")
    segments = _split_checked(value, "pattern")
    for seg in segments:
        if seg != _RECURSIVE and _RECURSIVE in seg:
            raise GlobError(f"'**' must be a whole path segment: {text!r}")
    return GlobRule(pattern=value, negated=negated)


def _segment_matches(pattern: str, name: str) -> bool:
    if name.startswith(".") and not pattern.startswith("."):
        if pattern[:1] in _WILDCARD_START:
            return False
    return fnmatchcase(name, pattern)


def _match_segments(pat: tuple[str, ...], names: tuple[str, ...]) -> bool:
    memo: dict[tuple[int, int], bool] = {}

    def go(pi: int, si: int) -> bool:
        key = (pi, si)
        if key in memo:
            return memo[key]
        if pi == len(pat):
            result = si == len(names)
        elif pat[pi] == _RECURSIVE:
            result = go(pi + 1, si) or (
                si < len(names) and not names[si].startswith(".") and go(pi, si + 1)
            )
        else:
            result = (
                si < len(names)
                and _segment_matches(pat[pi], names[si])
                and go(pi + 1, si + 1)
            )
        memo[key] = result
        return result

    return go(0, 0)


def match_path(pattern: str, path: str) -> bool:
    """Return whether the glob ``pattern`` (without ``!``) matches ``path``."""
    rule = parse_rule(pattern)
    if rule.negated:
        raise GlobError("match_path takes a pattern without '!'; use path_glob for negations")
    value = validate_path(path)
    return _match_segments(tuple(rule.pattern.split("/")), tuple(value.split("/")))


def _check_sequence(value: object, what: str) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise GlobError(f"{what} must be a list or tuple, not {type(value).__name__}")
    return value


def path_glob(rules: object, paths: object) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ordered ``rules``.

    ``rules`` is a list or tuple of strings; ``!`` marks a negation.  ``paths``
    is a list or tuple of valid relative paths.  With no rules nothing matches.
    Invalid rules or paths raise :class:`GlobError`.
    """
    parsed = tuple(parse_rule(r) for r in _check_sequence(rules, "rules"))
    checked = [validate_path(p) for p in _check_sequence(paths, "paths")]
    compiled = [(tuple(r.pattern.split("/")), r.negated) for r in parsed]
    selected: set[str] = set()
    for path in set(checked):
        names = tuple(path.split("/"))
        included = False
        for pat, negated in compiled:
            if _match_segments(pat, names):
                included = not negated
        if included:
            selected.add(path)
    return tuple(sorted(selected))
