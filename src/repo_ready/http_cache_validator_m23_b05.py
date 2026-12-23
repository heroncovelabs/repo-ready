"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

from dataclasses import dataclass, field

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    unknown: tuple[str, ...] = ()
    errors: tuple[str, ...] = field(default=())


def _parse_delta(value: str) -> int | None:
    v = value.strip()
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        v = v[1:-1]
    if not v or not (v.isascii() and v.isdigit()):
        return None
    return int(v)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header; never raises. Problems go in ``errors``."""
    if not header or not isinstance(header, str):
        return CacheControl()
    ages: dict[str, int] = {}
    flags: dict[str, bool] = {}
    unknown: list[str] = []
    errors: list[str] = []
    for raw in header.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            parsed = _parse_delta(value) if sep else None
            if parsed is None:
                errors.append(f"malformed {name}: {value.strip()!r}")
            elif name not in ages:
                ages[name] = parsed
        elif name in _FLAGS:
            flags[name] = True
        else:
            unknown.append(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        immutable=flags.get("immutable", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        unknown=tuple(unknown),
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, shared: bool) -> int:
    """Seconds of freshness; s-maxage overrides max-age for shared caches.

    A malformed freshness directive yields 0 (treated as stale).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(age_header: str | int | None = None, resident_time_s: int = 0) -> int:
    """Age header value (invalid/negative -> 0) plus time resident in cache."""
    base = 0
    if isinstance(age_header, int) and not isinstance(age_header, bool):
        base = max(age_header, 0)
    elif isinstance(age_header, str):
        parsed = _parse_delta(age_header)
        base = parsed if parsed is not None else 0
    return base + max(int(resident_time_s), 0)


def decide_cache_action(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool = True,
    age_header: str | int | None = None,
    resident_time_s: int = 0,
) -> str:
    """Return one of store_fresh, revalidate, serve_stale, bypass."""
    resp = parse_cache_control(response_header)
    req = parse_cache_control(request_header)
    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.errors and resp.max_age is None and resp.s_maxage is None:
        return REVALIDATE
    if resp.no_cache or req.no_cache:
        return REVALIDATE
    age = current_age(age_header, resident_time_s)
    lifetime = freshness_lifetime(resp, shared)
    if resp.errors and any(
        e.startswith(("malformed s-maxage", "malformed max-age")) for e in resp.errors
    ):
        lifetime = 0
    if req.max_age is not None and age > req.max_age and not resp.immutable:
        return REVALIDATE
    if age < lifetime or (resp.immutable and lifetime > 0 and age <= lifetime):
        return STORE_FRESH
    swr = resp.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return SERVE_STALE
    return REVALIDATE
