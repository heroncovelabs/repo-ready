"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: list = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors


def _split(header: str) -> list:
    parts, cur, quoted = [], [], False
    for ch in header:
        if ch == '"':
            quoted = not quoted
        if ch == "," and not quoted:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header; malformed age values are recorded in errors."""
    cc = CacheControl()
    if header is None:
        return cc
    if not isinstance(header, str):
        cc.errors.append("header is not a string")
        return cc
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if name in _AGE_DIRECTIVES:
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            if not sep or not value.isascii() or not value.isdigit():
                cc.errors.append(f"invalid {name} value: {value!r}")
                continue
            setattr(cc, name.replace("-", "_"), int(value))
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
        # unknown extension directives are ignored per RFC 9111 section 5.2.3
    return cc


def freshness_lifetime(response: CacheControl, shared: bool = True) -> int:
    """Freshness lifetime in seconds; s-maxage overrides max-age for shared caches.

    A malformed freshness directive yields 0 (treated as stale).
    """
    bad = {e.split()[1] for e in response.errors if e.startswith("invalid ")}
    if shared and "s-maxage" in bad:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in bad:
        return 0
    return response.max_age if response.max_age is not None else 0


def current_age(age_header: int = 0, apparent_age: int = 0, resident_time: int = 0) -> int:
    """RFC 9111 section 4.2.3: corrected initial age plus time resident."""
    vals = (age_header, apparent_age, resident_time)
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in vals):
        raise ValueError("ages must be non-negative integers")
    return max(age_header, apparent_age) + resident_time


def decide(
    response_header: Optional[str],
    age: int = 0,
    request_header: Optional[str] = None,
    shared: bool = True,
) -> str:
    """Return one of store_fresh, revalidate, serve_stale, bypass."""
    if not isinstance(age, int) or isinstance(age, bool) or age < 0:
        raise ValueError("age must be a non-negative integer")
    resp = parse_cache_control(response_header)
    req = parse_cache_control(request_header)
    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.no_cache or req.no_cache:
        return REVALIDATE
    lifetime = freshness_lifetime(resp, shared)
    if req.max_age is not None and req.max_age < lifetime:
        lifetime = req.max_age
    if age < lifetime:
        return STORE_FRESH
    swr = resp.stale_while_revalidate
    if swr is not None and "stale-while-revalidate" not in resp.errors and age < lifetime + swr:
        return SERVE_STALE
    return REVALIDATE
