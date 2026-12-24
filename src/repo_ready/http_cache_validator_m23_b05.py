"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

Pure standard library.  :func:`parse_cache_control` parses a header value
case-insensitively into a :class:`CacheControl`.  Malformed values of the
age directives (negative, non-integer, empty) never raise: the directive is
dropped, an entry is added to ``errors`` and freshness treats it as absent
for ``stale-while-revalidate`` and as zero lifetime for ``max-age`` and
``s-maxage`` (RFC 9111 section 4.2.1: invalid means stale).
"""

from __future__ import annotations

from dataclasses import dataclass, field

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public")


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
    errors: list[str] = field(default_factory=list)
    malformed: set[str] = field(default_factory=set)


def _split(header: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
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


def _parse_delta(value: str) -> int:
    v = value.strip()
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        v = v[1:-1]
    if not v or not v.isascii() or not v.isdigit():
        raise ValueError(value)
    return int(v)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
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
        name, eq, value = item.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            if not eq:
                cc.errors.append(f"{name}: missing value")
                cc.malformed.add(name)
                continue
            try:
                num = _parse_delta(value)
            except ValueError:
                cc.errors.append(f"{name}: invalid delta-seconds {value.strip()!r}")
                cc.malformed.add(name)
                continue
            setattr(cc, name.replace("-", "_").replace("s_maxage", "s_maxage"), num)
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
        # unknown directives are ignored per RFC 9111 section 5.2.3
    return cc


def freshness_lifetime(response: CacheControl, shared: bool = True) -> int:
    """Seconds the response stays fresh (0 when absent or malformed)."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(age_header: int | str | None = None, resident_time: int = 0) -> int:
    """Age = Age header (invalid -> 0) plus time spent in cache (>= 0)."""
    base = 0
    if isinstance(age_header, bool):
        base = 0
    elif isinstance(age_header, int):
        base = max(age_header, 0)
    elif isinstance(age_header, str):
        try:
            base = _parse_delta(age_header)
        except ValueError:
            base = 0
    extra = resident_time if isinstance(resident_time, int) and resident_time > 0 else 0
    return base + extra


def decide(
    response_cc: str | CacheControl | None,
    request_cc: str | CacheControl | None = None,
    age: int = 0,
    shared: bool = True,
) -> str:
    """Return store_fresh, revalidate, serve_stale or bypass."""
    resp = response_cc if isinstance(response_cc, CacheControl) else parse_cache_control(response_cc)
    req = request_cc if isinstance(request_cc, CacheControl) else parse_cache_control(request_cc)
    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.no_cache or req.no_cache:
        return REVALIDATE
    age = max(age, 0) if isinstance(age, int) and not isinstance(age, bool) else 0
    lifetime = freshness_lifetime(resp, shared)
    if req.max_age is not None:
        lifetime = min(lifetime, req.max_age)
    if age < lifetime:
        return STORE_FRESH
    if resp.immutable and age < freshness_lifetime(resp, shared):
        return STORE_FRESH
    swr = resp.stale_while_revalidate
    if swr is not None and age - lifetime < swr:
        return SERVE_STALE
    return REVALIDATE
