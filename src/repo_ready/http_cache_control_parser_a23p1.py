"""Parse HTTP ``Cache-Control`` headers into typed directives.

Supported directives: ``max-age``, ``s-maxage`` (non-negative integer
delta-seconds, optionally quoted), and the flags ``no-store``, ``private``,
``public`` (which take no argument). Directive names are case-insensitive.

Parsing is fail-closed: unknown directives, empty items, duplicate directives,
malformed or missing values, values on flags, and non-string input all raise
``CacheControlError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["CacheControl", "CacheControlError", "parse_cache_control"]

_TOKEN_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_DIGITS_RE = re.compile(r"^[0-9]+$")
_VALUE_DIRECTIVES = ("max-age", "s-maxage")
_FLAG_DIRECTIVES = ("no-store", "private", "public")


class CacheControlError(ValueError):
    """Raised when a Cache-Control header is malformed or unsupported."""


@dataclass(frozen=True)
class CacheControl:
    """Typed Cache-Control directives."""

    max_age: int | None = None
    s_maxage: int | None = None
    no_store: bool = False
    private: bool = False
    public: bool = False

    def to_dict(self) -> dict[str, int | bool | None]:
        return {
            "max_age": self.max_age,
            "s_maxage": self.s_maxage,
            "no_store": self.no_store,
            "private": self.private,
            "public": self.public,
        }


def _split_items(header: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if in_quotes:
            current.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
            continue
        if ch == '"':
            in_quotes = True
            current.append(ch)
        elif ch == ",":
            items.append("".join(current))
            current = []
        else:
            current.append(ch)
    if in_quotes:
        raise CacheControlError("unterminated quoted string")
    items.append("".join(current))
    return items


def _parse_seconds(name: str, raw: str) -> int:
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        raw = raw[1:-1]
    if not raw.isascii() or _DIGITS_RE.match(raw) is None:
        raise CacheControlError(f"invalid value for {name}: {raw!r}")
    return int(raw)


def parse_cache_control(header: str) -> CacheControl:
    """Parse a Cache-Control header value into a :class:`CacheControl`."""
    if not isinstance(header, str):
        raise CacheControlError("header must be a string")
    if header.strip() == "":
        raise CacheControlError("empty Cache-Control header")
    seen: dict[str, int | bool] = {}
    for item in _split_items(header):
        item = item.strip(" \t")
        if item == "":
            raise CacheControlError("empty directive")
        name, sep, value = item.partition("=")
        name = name.strip(" \t")
        if sep:
            value = value.strip(" \t")
        if _TOKEN_RE.match(name) is None:
            raise CacheControlError(f"invalid directive name: {name!r}")
        name = name.lower()
        if name in seen:
            raise CacheControlError(f"duplicate directive: {name}")
        if name in _VALUE_DIRECTIVES:
            if not sep:
                raise CacheControlError(f"missing value for {name}")
            seen[name] = _parse_seconds(name, value)
        elif name in _FLAG_DIRECTIVES:
            if sep:
                raise CacheControlError(f"{name} does not take a value")
            seen[name] = True
        else:
            raise CacheControlError(f"unknown directive: {name}")
    if "public" in seen and "private" in seen:
        raise CacheControlError("public and private are mutually exclusive")
    return CacheControl(
        max_age=seen.get("max-age"),  # type: ignore[arg-type]
        s_maxage=seen.get("s-maxage"),  # type: ignore[arg-type]
        no_store="no-store" in seen,
        private="private" in seen,
        public="public" in seen,
    )
