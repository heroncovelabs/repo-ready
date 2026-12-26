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
    unknown: list = field(default_factory=list)


def _parse_delta(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    v = value.strip()
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        v = v[1:-1]
    if not v or not v.isascii() or not v.isdigit():
        return None
    return int(v)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header; never raises on malformed input.

    Malformed age directives are ignored and reported in ``errors``.
    """
    cc = CacheControl()
    if header is None or not isinstance(header, str):
        return cc
    for raw in header.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            parsed = _parse_delta(value if sep else None)
            if parsed is None:
                cc.errors.append(f"malformed {name}: {item!r}")
                continue
            attr = name.replace("-", "_")
            if attr == "smaxage":
                attr = "s_maxage"
            setattr(cc, attr, parsed)
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
        else:
            cc.unknown.append(name)
    return cc


def freshness_lifetime(response: CacheControl, shared: bool = True) -> int:
    """Seconds of freshness; s-maxage overrides max-age for shared caches.

    A malformed/missing lifetime yields 0 (treated as stale).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    now: float,
    response_time: float,
    date: Optional[float] = None,
    age_header: Optional[int] = None,
    request_time: Optional[float] = None,
) -> int:
    """RFC 9111 section 4.2.3 current age in whole seconds."""
    apparent = max(0.0, response_time - date) if date is not None else 0.0
    age_value = age_header if isinstance(age_header, int) and age_header >= 0 else 0
    delay = max(0.0, response_time - request_time) if request_time is not None else 0.0
    initial = max(apparent, age_value + delay)
    return int(max(0.0, initial + max(0.0, now - response_time)))


def decide_action(
    response_header: Optional[str],
    age: int,
    request_header: Optional[str] = None,
    shared: bool = True,
) -> str:
    """Return one of store_fresh, revalidate, serve_stale, bypass."""
    resp = parse_cache_control(response_header)
    req = parse_cache_control(request_header)
    if not isinstance(age, int) or age < 0:
        age = 0 if isinstance(age, int) else 0
    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.no_cache or req.no_cache:
        return REVALIDATE
    lifetime = freshness_lifetime(resp, shared)
    if req.max_age is not None and age > req.max_age:
        return REVALIDATE
    if age < lifetime:
        return STORE_FRESH
    if resp.immutable and age < lifetime:
        return STORE_FRESH
    swr = resp.stale_while_revalidate
    if swr is not None and age - lifetime < swr:
        return SERVE_STALE
    return REVALIDATE
