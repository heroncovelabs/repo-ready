"""Parse HTTP ``Cache-Control`` header values into typed directives.

Pure standard library.  :func:`parse_cache_control` takes the field value of a
``Cache-Control`` header and returns a frozen :class:`CacheControl` record with
the directives this module understands:

- ``max-age`` and ``s-maxage`` -- non-negative delta-seconds, as ``int``;
- ``no-store`` and ``public`` -- flags that take no argument;
- ``private`` -- a flag, optionally restricted to a list of field names
  (``private="Set-Cookie, X-Token"``).

Syntax follows RFC 9110 / RFC 9111: the value is a comma-separated list of
directives (empty list elements are allowed and skipped), each a token name
optionally followed by ``=`` and a token or quoted-string argument, with no
whitespace around ``=``.  Directive names and field names are
case-insensitive and are normalised to lower case.  Unrecognised directives
are syntax-checked and then ignored, as RFC 9111 requires.  Delta-seconds
larger than ``2**31`` are clamped to ``2**31`` (RFC 9111 section 1.2.2).

Any malformed input raises :class:`CacheControlError` (a ``ValueError``):
invalid characters, unterminated quoted strings, missing or non-numeric
arguments, arguments on flag directives, a directive given more than once,
and ``public`` combined with ``private``.  A non-``str`` value raises
``TypeError``.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

__all__ = ["CacheControl", "CacheControlError", "MAX_DELTA_SECONDS", "parse_cache_control"]

MAX_DELTA_SECONDS = 2**31
"""Upper bound delta-seconds values are clamped to."""

_TCHARS = frozenset("!#$%&'*+-.^_`|~" + string.ascii_letters + string.digits)
_OWS = " \t"
_DELTA_SECONDS = re.compile(r"[0-9]+")
_KNOWN = frozenset({"max-age", "s-maxage", "no-store", "private", "public"})


class CacheControlError(ValueError):
    """Raised when a ``Cache-Control`` value is malformed."""


@dataclass(frozen=True)
class CacheControl:
    """The typed directives of one ``Cache-Control`` header value."""

    max_age: int | None = None
    s_maxage: int | None = None
    no_store: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False


def parse_cache_control(value: str) -> CacheControl:
    """Parse a ``Cache-Control`` field value into a :class:`CacheControl`.

    ``private_fields`` holds the lower-cased, de-duplicated field names of a
    ``private="..."`` argument in sorted order, so equal headers always parse
    to equal records.
    """
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control value must be str, not {type(value).__name__}")

    seen: dict[str, str | None] = {}
    for name, argument in _scan_directives(value):
        if name not in _KNOWN:
            continue
        if name in seen:
            raise CacheControlError(f"duplicate directive {name!r}")
        seen[name] = argument

    if "public" in seen and "private" in seen:
        raise CacheControlError("'public' and 'private' are mutually exclusive")
    for flag in ("no-store", "public"):
        if seen.get(flag) is not None:
            raise CacheControlError(f"directive {flag!r} takes no argument")

    return CacheControl(
        max_age=_delta_seconds(seen, "max-age"),
        s_maxage=_delta_seconds(seen, "s-maxage"),
        no_store="no-store" in seen,
        private="private" in seen,
        private_fields=_field_names(seen.get("private")),
        public="public" in seen,
    )


def _delta_seconds(seen: dict[str, str | None], name: str) -> int | None:
    if name not in seen:
        return None
    argument = seen[name]
    if argument is None:
        raise CacheControlError(f"directive {name!r} requires a delta-seconds argument")
    if not _DELTA_SECONDS.fullmatch(argument):
        raise CacheControlError(f"directive {name!r} has invalid delta-seconds {argument!r}")
    return min(int(argument), MAX_DELTA_SECONDS)


def _field_names(argument: str | None) -> tuple[str, ...]:
    if argument is None:
        return ()
    names = [part.strip(_OWS) for part in argument.split(",")]
    names = [name for name in names if name]
    if not names:
        raise CacheControlError("directive 'private' has an empty field-name list")
    for name in names:
        if not _is_token(name):
            raise CacheControlError(f"directive 'private' has invalid field name {name!r}")
    return tuple(sorted({name.lower() for name in names}))


def _is_token(text: str) -> bool:
    return bool(text) and all(char in _TCHARS for char in text)


def _scan_directives(text: str) -> list[tuple[str, str | None]]:
    """Split ``text`` into ``(lower-cased name, argument or None)`` pairs."""
    directives: list[tuple[str, str | None]] = []
    pos = 0
    end = len(text)
    while True:
        pos = _skip_ows(text, pos)
        if pos == end:
            return directives
        if text[pos] == ",":
            pos += 1
            continue
        name, pos = _scan_token(text, pos, "directive name")
        argument: str | None = None
        if pos < end and text[pos] == "=":
            pos += 1
            if pos < end and text[pos] == '"':
                argument, pos = _scan_quoted_string(text, pos)
            else:
                argument, pos = _scan_token(text, pos, f"argument of {name.lower()!r}")
        pos = _skip_ows(text, pos)
        if pos < end and text[pos] != ",":
            raise CacheControlError(f"unexpected character {text[pos]!r} at position {pos}")
        directives.append((name.lower(), argument))


def _skip_ows(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in _OWS:
        pos += 1
    return pos


def _scan_token(text: str, pos: int, what: str) -> tuple[str, int]:
    start = pos
    while pos < len(text) and text[pos] in _TCHARS:
        pos += 1
    if pos == start:
        found = repr(text[pos]) if pos < len(text) else "end of input"
        raise CacheControlError(f"expected {what} at position {pos}, found {found}")
    return text[start:pos], pos


def _scan_quoted_string(text: str, pos: int) -> tuple[str, int]:
    start = pos
    pos += 1  # opening quote
    chars: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == '"':
            return "".join(chars), pos + 1
        if char == "\\":
            pos += 1
            if pos == len(text):
                break
            char = text[pos]
        if not _is_quoted_char(char):
            raise CacheControlError(f"invalid character {char!r} in quoted string at position {pos}")
        chars.append(char)
        pos += 1
    raise CacheControlError(f"unterminated quoted string starting at position {start}")


def _is_quoted_char(char: str) -> bool:
    code = ord(char)
    return char == "\t" or 0x20 <= code <= 0x7E or 0x80 <= code <= 0xFF
