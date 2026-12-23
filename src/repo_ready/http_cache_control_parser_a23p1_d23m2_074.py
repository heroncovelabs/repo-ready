"""Parse HTTP Cache-Control headers into typed directives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

_FLAGS = ("no-store", "private", "public")
_NUMERIC = ("max-age", "s-maxage")


class CacheControlError(ValueError):
    """Raised when a Cache-Control header is malformed or unsupported."""


@dataclass(frozen=True)
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    no_store: bool = False
    private: bool = False
    public: bool = False


def _split(header: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    quoted = False
    for ch in header:
        if ch == '"':
            quoted = not quoted
        if ch == "," and not quoted:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if quoted:
        raise CacheControlError("unterminated quoted string")
    parts.append("".join(cur))
    return parts


def _parse_delta(name: str, value: str) -> int:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not value or not (value.isascii() and value.isdigit()):
        raise CacheControlError(f"invalid value for {name}: {value!r}")
    return int(value)


def parse_cache_control(header: str) -> CacheControl:
    """Parse a Cache-Control header value; raise CacheControlError if invalid."""
    if not isinstance(header, str):
        raise CacheControlError("header must be a string")
    if not header.strip():
        raise CacheControlError("empty header")
    seen = set()
    nums = {}
    flags = {}
    for raw in _split(header):
        item = raw.strip(" \t")
        if not item:
            raise CacheControlError("empty directive")
        name, eq, value = item.partition("=")
        name = name.strip(" \t").lower()
        value = value.strip(" \t")
        if name in seen:
            raise CacheControlError(f"duplicate directive: {name}")
        if name in _NUMERIC:
            if not eq:
                raise CacheControlError(f"{name} requires a value")
            nums[name] = _parse_delta(name, value)
        elif name in _FLAGS:
            if eq:
                raise CacheControlError(f"{name} does not take a value")
            flags[name] = True
        else:
            raise CacheControlError(f"unknown directive: {name!r}")
        seen.add(name)
    return CacheControl(
        max_age=nums.get("max-age"),
        s_maxage=nums.get("s-maxage"),
        no_store=flags.get("no-store", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
    )
