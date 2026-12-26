"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_MAX_DELTA = 2**31
_INT_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
    "must-revalidate": "must_revalidate",
}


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
    must_revalidate: bool = False
    extensions: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)


def _split(header: str) -> list:
    parts, cur, quoted, esc = [], [], False, False
    for ch in header:
        if quoted:
            cur.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
            cur.append(ch)
        elif ch == ",":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _delta(value: str) -> Optional[int]:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not value or not (value.isascii() and value.isdigit()):
        return None
    return min(int(value), _MAX_DELTA)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control value; malformed directives are recorded in
    ``errors`` and ignored, never raised."""
    cc = CacheControl()
    if header is None or not isinstance(header, str):
        if header is not None:
            cc.errors.append("header is not a string")
        return cc
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, eq, value = item.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if not name:
            cc.errors.append(f"empty directive name: {item!r}")
        elif name in _INT_DIRECTIVES:
            parsed = _delta(value) if eq else None
            if parsed is None:
                cc.errors.append(f"invalid delta-seconds for {name}: {value!r}")
            else:
                setattr(cc, name.replace("-", "_"), parsed)
        elif name in _FLAGS:
            setattr(cc, _FLAGS[name], True)
        else:
            cc.extensions[name] = value.strip('"') if eq else True
    return cc


def freshness_lifetime(
    response: CacheControl, shared: bool = True, expires_delta: Optional[int] = None
) -> int:
    """Freshness lifetime in seconds. s-maxage overrides max-age for shared
    caches only; ``expires_delta`` is Expires minus Date as a fallback."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_delta is not None and not isinstance(expires_delta, bool):
        return max(0, int(expires_delta))
    return 0


def current_age(
    age_header: Optional[int] = None,
    date_delta: int = 0,
    response_delay: int = 0,
    resident_time: int = 0,
) -> int:
    """RFC 9111 section 4.2.3. ``date_delta`` = response_time - Date."""
    age_value = max(0, age_header or 0)
    apparent = max(0, date_delta)
    initial = max(apparent, age_value + max(0, response_delay))
    return initial + max(0, resident_time)


def decide_action(
    response: CacheControl,
    request: Optional[CacheControl] = None,
    age: int = 0,
    shared: bool = True,
    expires_delta: Optional[int] = None,
) -> str:
    """Return store_fresh, revalidate, serve_stale or bypass."""
    request = request or CacheControl()
    age = max(0, age)
    if response.no_store or request.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if response.no_cache or request.no_cache:
        return REVALIDATE
    lifetime = freshness_lifetime(response, shared, expires_delta)
    fresh = age < lifetime
    if fresh and response.immutable:
        return STORE_FRESH
    if fresh and request.max_age is not None and age > request.max_age:
        return REVALIDATE
    if request.max_age == 0:
        return REVALIDATE
    if fresh:
        return STORE_FRESH
    if response.must_revalidate or (shared and response.s_maxage is not None):
        return REVALIDATE
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return SERVE_STALE
    return REVALIDATE
