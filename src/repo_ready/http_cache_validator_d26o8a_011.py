"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

Pure standard library.  :func:`parse_cache_control` parses a header
case-insensitively; malformed age directives (negative, non-integer, empty)
are ignored and reported in ``CacheControl.errors`` instead of raising.
:func:`decide` returns one of :data:`ACTIONS` for a stored response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_INT = re.compile(r"[0-9]+")
_SPLIT = re.compile(r',(?=(?:[^"]*"[^"]*")*[^"]*$)')


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CacheDecision:
    """The action with the numbers it was derived from."""

    action: str
    lifetime: int
    age: int
    reason: str


def parse_cache_control(header: object) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    if not isinstance(header, str):
        return CacheControl()
    values: dict[str, int] = {}
    flags: set[str] = set()
    errors: list[str] = []
    for part in _SPLIT.split(header):
        part = part.strip()
        if not part:
            continue
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if name in _AGE_DIRECTIVES:
            if not sep or not _INT.fullmatch(value):
                errors.append(f"malformed {name} value: {value!r}")
            else:
                values.setdefault(name, int(value))
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool = True) -> int:
    """Freshness lifetime in seconds; s-maxage overrides max-age in shared caches."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    return response.max_age if response.max_age is not None else 0


def current_age(age_header: object = 0, resident_time: int = 0) -> int:
    """Current age: the Age header (invalid or negative counts as 0) plus residency."""
    base = 0
    if isinstance(age_header, int) and not isinstance(age_header, bool):
        base = max(age_header, 0)
    elif isinstance(age_header, str) and _INT.fullmatch(age_header.strip()):
        base = int(age_header.strip())
    extra = resident_time if isinstance(resident_time, int) and resident_time > 0 else 0
    return base + extra


def decide(
    response_header: object,
    request_header: object = None,
    *,
    age_header: object = 0,
    resident_time: int = 0,
    shared: bool = True,
) -> CacheDecision:
    """Decide how a cache should treat a stored response."""
    resp = parse_cache_control(response_header)
    req = parse_cache_control(request_header)
    age = current_age(age_header, resident_time)
    lifetime = freshness_lifetime(resp, shared=shared)

    if resp.no_store or req.no_store:
        return CacheDecision(BYPASS, lifetime, age, "no-store")
    if shared and resp.private:
        return CacheDecision(BYPASS, lifetime, age, "private response in shared cache")
    if resp.no_cache or req.no_cache:
        return CacheDecision(REVALIDATE, lifetime, age, "no-cache")
    if req.max_age is not None and age > req.max_age:
        return CacheDecision(REVALIDATE, lifetime, age, "older than request max-age")
    if age < lifetime:
        return CacheDecision(STORE_FRESH, lifetime, age, "fresh")
    window = resp.stale_while_revalidate or 0
    if not resp.immutable and age < lifetime + window:
        return CacheDecision(SERVE_STALE, lifetime, age, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, lifetime, age, "stale")
