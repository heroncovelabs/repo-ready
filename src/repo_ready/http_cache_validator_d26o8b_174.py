"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_INT_RE = re.compile(r"[0-9]+", re.ASCII)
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
    errors: List[str] = field(default_factory=list)

    @property
    def malformed(self) -> bool:
        return bool(self.errors)


def _split(header: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    quoted = False
    escaped = False
    for ch in header:
        if quoted and escaped:
            escaped = False
        elif quoted and ch == "\\":
            escaped = True
        elif ch == '"':
            quoted = not quoted
        elif ch == "," and not quoted:
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur))
    return parts


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header; never raises. Problems go to ``errors``."""
    cc = CacheControl()
    if not isinstance(header, str) or not header.strip():
        return cc
    seen = set()
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, eq, value = item.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1]
        if name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            if not eq or not _INT_RE.fullmatch(value):
                cc.errors.append("invalid %s value: %r" % (name, value if eq else None))
                continue
            setattr(cc, name.replace("-", "_"), int(value))
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
    return cc


def freshness_lifetime(response: CacheControl, shared: bool = True) -> int:
    """Seconds of freshness; 0 when unspecified or malformed."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    age_header: Optional[int] = None,
    date: Optional[float] = None,
    request_time: Optional[float] = None,
    response_time: Optional[float] = None,
    now: float = 0.0,
) -> float:
    """RFC 9111 section 4.2.3 age calculation (epoch seconds)."""
    if response_time is None:
        response_time = now
    if request_time is None:
        request_time = response_time
    age_value = age_header if isinstance(age_header, int) and age_header >= 0 else 0
    apparent = max(0.0, response_time - date) if date is not None else 0.0
    delay = max(0.0, response_time - request_time)
    initial = max(apparent, age_value + delay)
    return initial + max(0.0, now - response_time)


def decide(
    response: CacheControl,
    request: Optional[CacheControl] = None,
    age: float = 0,
    shared: bool = True,
) -> str:
    """Return one of store_fresh, revalidate, serve_stale, bypass."""
    request = request or CacheControl()
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE
    if response.malformed:
        return REVALIDATE
    lifetime = freshness_lifetime(response, shared)
    if request.max_age is not None and age > request.max_age:
        return REVALIDATE
    if age < lifetime:
        return STORE_FRESH
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return SERVE_STALE
    return REVALIDATE
