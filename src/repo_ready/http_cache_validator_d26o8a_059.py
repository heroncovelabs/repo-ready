"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

from dataclasses import dataclass, field

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)


@dataclass
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    errors: list[str] = field(default_factory=list)


def _parse_delta(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return int(value)


def _split(header: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    quoted = False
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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control value; never raises. Problems go in ``errors``."""
    cc = CacheControl()
    if header is None or not isinstance(header, str):
        return cc
    seen: set[str] = set()
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, eq, value = item.partition("=")
        name = name.strip().lower()
        if not name:
            cc.errors.append(f"empty directive name: {item!r}")
            continue
        if name in seen:
            continue  # first occurrence wins
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            num = _parse_delta(value if eq else None)
            if num is None:
                cc.errors.append(f"invalid {name} value: {value.strip()!r}")
                continue
            setattr(cc, name.replace("-", "_"), num)
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
    return cc


def _invalid(cc: CacheControl, name: str) -> bool:
    return any(e.startswith(f"invalid {name} ") for e in cc.errors)


def freshness_lifetime(cc: CacheControl, shared: bool = True) -> int:
    """Freshness lifetime in seconds (0 when absent or malformed)."""
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if shared and _invalid(cc, "s-maxage"):
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    now: float,
    response_time: float,
    date_value: float | None = None,
    age_value: int | None = None,
    request_time: float | None = None,
) -> float:
    """RFC 9111 section 4.2.3 age calculation (seconds)."""
    apparent = max(0.0, response_time - date_value) if date_value is not None else 0.0
    delay = max(0.0, response_time - request_time) if request_time is not None else 0.0
    corrected = (age_value if age_value is not None and age_value >= 0 else 0) + delay
    initial = max(apparent, corrected)
    return initial + max(0.0, now - response_time)


def decide(
    response_cc: CacheControl,
    age: float,
    shared: bool = True,
    request_cc: CacheControl | None = None,
) -> str:
    """Return store_fresh, revalidate, serve_stale or bypass."""
    req = request_cc or CacheControl()
    if response_cc.no_store or req.no_store:
        return BYPASS
    if shared and response_cc.private:
        return BYPASS
    if response_cc.no_cache or req.no_cache:
        return REVALIDATE
    age = max(0.0, float(age))
    lifetime = freshness_lifetime(response_cc, shared)
    if req.max_age is not None and age > req.max_age:
        return REVALIDATE
    if age < lifetime:
        return STORE_FRESH
    must = response_cc.must_revalidate or (shared and response_cc.proxy_revalidate)
    swr = response_cc.stale_while_revalidate
    if not must and swr is not None and age - lifetime < swr:
        return SERVE_STALE
    return REVALIDATE
