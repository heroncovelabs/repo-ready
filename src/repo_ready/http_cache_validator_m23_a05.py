"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public")
_INT_RE = re.compile(r"^[0-9]+$")


@dataclass(frozen=True)
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    # Age directives present but malformed (negative / non-integer / empty).
    malformed: Tuple[str, ...] = field(default_factory=tuple)
    unknown: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split(header: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    quoted = False
    for ch in header:
        if ch == '"':
            quoted = not quoted
        if ch == "," and not quoted:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    if not isinstance(header, str):
        return CacheControl()
    values = {}
    flags = set()
    malformed: List[str] = []
    unknown: List[str] = []
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if name in _AGE_DIRECTIVES:
            if name in values or name in malformed:
                continue  # first occurrence wins
            if sep and _INT_RE.match(value):
                values[name] = int(value)
            else:
                malformed.append(name)
        elif name in _FLAGS:
            flags.add(name)
        elif name:
            unknown.append(name)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
        unknown=tuple(unknown),
    )


def freshness_lifetime(response: CacheControl, shared: bool = True) -> int:
    """Seconds of freshness; malformed or missing lifetime means 0 (stale)."""
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    return response.max_age if response.max_age is not None else 0


def current_age(
    now: float,
    response_time: float,
    date: Optional[float] = None,
    age_header: int = 0,
    response_delay: float = 0,
) -> int:
    """RFC 9111 section 4.2.3 age calculation (timestamps in epoch seconds)."""
    apparent = max(0.0, response_time - date) if date is not None else 0.0
    corrected = max(0, age_header) + max(0.0, response_delay)
    initial = max(apparent, corrected)
    resident = max(0.0, now - response_time)
    return int(initial + resident)


def decide(
    response_header: Optional[str],
    age: int,
    request_header: Optional[str] = None,
    shared: bool = True,
) -> CacheDecision:
    """Return a deterministic cache action for a stored response of given age."""
    resp = parse_cache_control(response_header)
    req = parse_cache_control(request_header)
    age = max(0, int(age))
    lifetime = freshness_lifetime(resp, shared)

    def out(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if resp.no_store or req.no_store:
        return out(BYPASS, "no-store")
    if shared and resp.private:
        return out(BYPASS, "private response in shared cache")
    if resp.no_cache or req.no_cache:
        return out(REVALIDATE, "no-cache")
    if "max-age" in req.malformed:
        return out(REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return out(REVALIDATE, "older than request max-age")
    if age < lifetime:
        return out(STORE_FRESH, "fresh")
    swr = resp.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return out(SERVE_STALE, "stale-while-revalidate")
    return out(REVALIDATE, "stale")
