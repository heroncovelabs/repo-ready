"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a header value into a :class:`CacheControl`
(directive names are case-insensitive).  Malformed delta-seconds values
(negative, non-integer) are ignored and recorded in ``errors`` instead of
raising.  ``decide`` combines response and request directives into one of
the deterministic actions :data:`STORE_FRESH`, :data:`REVALIDATE`,
:data:`SERVE_STALE` or :data:`BYPASS`.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "CacheControl",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_SECONDS = ("max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public", "must-revalidate", "only-if-cached")


@dataclass
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    only_if_cached: bool = False
    extensions: dict[str, str | None] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _split(value: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quoted = False
    escaped = False
    for ch in value:
        if quoted and escaped:
            escaped = False
        elif quoted and ch == "\\":
            escaped = True
        elif ch == '"':
            quoted = not quoted
        elif ch == "," and not quoted:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _delta(raw: str | None) -> int | None:
    if raw is None:
        return None
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    if not raw or not (raw.isascii() and raw.isdigit()):
        return None
    return int(raw)


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    cc = CacheControl()
    if not isinstance(value, str):
        return cc
    for part in _split(value):
        name, eq, raw = part.partition("=")
        name = name.strip().lower()
        raw_v = raw.strip() if eq else None
        if name in _SECONDS:
            if name == "max-stale" and raw_v is None:
                cc.max_stale = 2**62  # any staleness acceptable
                continue
            n = _delta(raw_v)
            if n is None:
                cc.errors.append(f"invalid {name}: {raw_v!r}")
                continue
            attr = name.replace("-", "_")
            if getattr(cc, attr) is None:  # first occurrence wins
                setattr(cc, attr, n)
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
        elif name:
            if raw_v is not None and len(raw_v) >= 2 and raw_v[0] == raw_v[-1] == '"':
                raw_v = raw_v[1:-1]
            cc.extensions[name] = raw_v
    return cc


def _coerce(h: CacheControl | str | None) -> CacheControl:
    return h if isinstance(h, CacheControl) else parse_cache_control(h)


def freshness_lifetime(response: CacheControl | str | None, shared: bool = False) -> int:
    """Seconds the response stays fresh; s-maxage overrides max-age in shared caches."""
    cc = _coerce(response)
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(age_header: int | str | None = None, resident_time: int = 0) -> int:
    """Current age: validated Age header (0 if malformed) plus time in cache."""
    base = 0
    if age_header is not None and not isinstance(age_header, bool):
        parsed = _delta(str(age_header))
        base = parsed if parsed is not None else 0
    return base + max(0, int(resident_time))


def decide(
    response: CacheControl | str | None,
    request: CacheControl | str | None = None,
    *,
    age: int = 0,
    shared: bool = False,
) -> str:
    """Return one of store_fresh, revalidate, serve_stale or bypass."""
    resp = _coerce(response)
    req = _coerce(request)
    age = age if isinstance(age, int) and age > 0 else 0

    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.no_cache or req.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(resp, shared)
    if req.max_age is not None:
        lifetime = min(lifetime, req.max_age)
    min_fresh = req.min_fresh or 0
    if age + min_fresh < lifetime:
        return STORE_FRESH

    staleness = age - lifetime
    must = resp.must_revalidate or (shared and resp.s_maxage is not None)
    if not must:
        if resp.stale_while_revalidate is not None and staleness < resp.stale_while_revalidate:
            return SERVE_STALE
        if req.max_stale is not None and staleness <= req.max_stale:
            return SERVE_STALE
    return REVALIDATE
