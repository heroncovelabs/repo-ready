"""Parse HTTP ``Cache-Control`` header values into typed directives.

The parser understands the response directives ``max-age``, ``s-maxage``,
``no-store``, ``private`` and ``public`` (RFC 9111, section 5.2).  Other
directives are syntactically checked and then ignored, as RFC 9111 requires
of recipients that do not understand them.

Malformed values raise :class:`ValueError` rather than being guessed at:

* ``max-age`` and ``s-maxage`` must be a non-negative integer written as
  ``1*DIGIT``, optionally inside a quoted string; duplicates must agree.
* ``no-store``, ``public`` and ``private`` must not carry an argument, except
  that ``private`` may carry a quoted list of field names.
* Directive names must be HTTP tokens, and quoted strings must be closed.

Directive names are case-insensitive.  Field names inside ``private="..."``
are lower-cased, de-duplicated and sorted so the result is deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_DELTA_RE = re.compile(r"[0-9]+")

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage"})
_FLAG_DIRECTIVES = frozenset({"no-store", "public"})


@dataclass(frozen=True)
class CacheControl:
    """Typed view of one ``Cache-Control`` header value.

    ``max_age`` and ``s_maxage`` are ``None`` when the directive is absent.
    ``private_fields`` holds the lower-cased field names given as
    ``private="..."``; it is empty for a bare ``private`` directive, which
    applies to the whole response.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    no_store: bool = False
    private: bool = False
    public: bool = False
    private_fields: tuple[str, ...] = ()


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted strings.

    Raises:
        ValueError: if a quoted string is not closed.
    """
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if in_quotes:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_quotes = False
        elif char == ",":
            parts.append("".join(current))
            current = []
        else:
            if char == '"':
                in_quotes = True
            current.append(char)
    if in_quotes:
        raise ValueError("Cache-Control has an unterminated quoted string")
    parts.append("".join(current))
    return parts


def _unquote(raw: str) -> str:
    """Return the content of a quoted string, resolving backslash escapes.

    Raises:
        ValueError: if ``raw`` is not exactly one quoted string.
    """
    if len(raw) < 2 or raw[0] != '"' or raw[-1] != '"':
        raise ValueError("expected a quoted string")
    body = raw[1:-1]
    out: list[str] = []
    escaped = False
    for char in body:
        if escaped:
            out.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            raise ValueError("unescaped quote inside quoted string")
        else:
            out.append(char)
    if escaped:
        raise ValueError("dangling escape inside quoted string")
    return "".join(out)


def _parse_delta_seconds(name: str, raw: str) -> int:
    """Parse the value of ``max-age``/``s-maxage``.

    Raises:
        ValueError: if the value is missing, not digits, or not well formed.
    """
    if not raw:
        raise ValueError(f"{name} requires a value")
    text = _unquote(raw) if raw.startswith('"') else raw
    if not _DELTA_RE.fullmatch(text):
        raise ValueError(f"{name} must be a non-negative integer")
    return int(text)


def _parse_private_fields(raw: str) -> tuple[str, ...]:
    """Parse the quoted field-name list of ``private="..."``.

    Raises:
        ValueError: if the list is not quoted, is empty, or holds a non-token.
    """
    if not raw.startswith('"'):
        raise ValueError("private field list must be a quoted string")
    names: set[str] = set()
    for item in _unquote(raw).split(","):
        field = item.strip().lower()
        if not _TOKEN_RE.fullmatch(field):
            raise ValueError(f"invalid field name in private list: {item.strip()!r}")
        names.add(field)
    if not names:
        raise ValueError("private field list must not be empty")
    return tuple(sorted(names))


def parse_cache_control(header: str) -> CacheControl:
    """Parse a ``Cache-Control`` header value into a :class:`CacheControl`.

    Empty or whitespace-only input yields the default (no directives).
    Empty list elements such as ``"no-cache,,public"`` are skipped.

    Raises:
        TypeError: if ``header`` is not a string.
        ValueError: if any directive is malformed: an invalid name, an
            unterminated or invalid quoted string, a missing, non-numeric or
            conflicting ``max-age``/``s-maxage`` value, or an argument given to
            a directive that takes none.  Messages never include the header.
    """
    if not isinstance(header, str):
        raise TypeError("header must be a str")

    max_age: int | None = None
    s_maxage: int | None = None
    no_store = False
    private = False
    public = False
    private_fields: set[str] = set()

    for part in _split_directives(header):
        item = part.strip()
        if not item:
            continue
        name_text, has_value, raw_value = item.partition("=")
        name = name_text.strip().lower()
        if not _TOKEN_RE.fullmatch(name):
            raise ValueError("invalid Cache-Control directive name")
        value = raw_value.strip()
        if has_value and not value:
            raise ValueError(f"{name} has an empty value")

        if name in _DELTA_DIRECTIVES:
            if not has_value:
                raise ValueError(f"{name} requires a value")
            seconds = _parse_delta_seconds(name, value)
            if name == "max-age":
                if max_age is not None and max_age != seconds:
                    raise ValueError("conflicting max-age directives")
                max_age = seconds
            else:
                if s_maxage is not None and s_maxage != seconds:
                    raise ValueError("conflicting s-maxage directives")
                s_maxage = seconds
        elif name in _FLAG_DIRECTIVES:
            if has_value:
                raise ValueError(f"{name} does not take a value")
            if name == "no-store":
                no_store = True
            else:
                public = True
        elif name == "private":
            private = True
            if has_value:
                private_fields.update(_parse_private_fields(value))
        # Any other directive is valid syntax that this parser does not use.

    return CacheControl(
        max_age=max_age,
        s_maxage=s_maxage,
        no_store=no_store,
        private=private,
        public=public,
        private_fields=tuple(sorted(private_fields)),
    )
