"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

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
    errors: List[str] = field(default_factory=list)
    malformed: List[str] = field(default_factory=list)  # malformed age directives


def _split(header: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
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


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header. Never raises; problems go in ``errors``."""
    cc = CacheControl()
    if header is None or not isinstance(header, str):
        return cc
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, eq, value = item.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if name in _AGE_DIRECTIVES:
            if value.startswith('"') and value.endswith('"') and len(value) >= 2:
                value = value[1:-1]
            if not eq or not (value.isascii() and value.isdigit()):
                cc.errors.append(f"invalid {name} value: {value!r}")
                cc.malformed.append(name)
                continue
            setattr(cc, name.replace("-", "_"), int(value))
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
        # unknown directives are ignored per RFC 9111 section 4.2.1
    return cc


def freshness_lifetime(
    response: CacheControl, shared: bool = True, expires_in_s: Optional[int] = None
) -> int:
    """Freshness lifetime in seconds; malformed freshness info means 0 (stale)."""
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires_in_s is not None:
        return max(0, int(expires_in_s))
    return 0


def current_age(
    age_header: Optional[int] = None,
    date_age_s: int = 0,
    response_delay_s: int = 0,
    resident_time_s: int = 0,
) -> int:
    """RFC 9111 4.2.3: corrected age. date_age_s = now - Date (apparent age)."""
    apparent = max(0, int(date_age_s))
    age_val = age_header if isinstance(age_header, int) and age_header >= 0 else 0
    corrected = max(apparent, age_val + max(0, int(response_delay_s)))
    return corrected + max(0, int(resident_time_s))


def decide(
    response_header: Optional[str],
    request_header: Optional[str] = None,
    *,
    shared: bool = True,
    age_s: int = 0,
    expires_in_s: Optional[int] = None,
) -> str:
    """Return store_fresh, revalidate, serve_stale or bypass."""
    resp = parse_cache_control(response_header)
    req = parse_cache_control(request_header)
    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    age = max(0, int(age_s))
    lifetime = freshness_lifetime(resp, shared, expires_in_s)
    if resp.no_cache or req.no_cache:
        return REVALIDATE
    if req.max_age is not None and age > req.max_age:
        return REVALIDATE
    if age < lifetime or (resp.immutable and age <= lifetime):
        return STORE_FRESH
    swr = resp.stale_while_revalidate
    if swr is not None and "stale-while-revalidate" not in resp.malformed:
        if age - lifetime < swr:
            return SERVE_STALE
    return REVALIDATE
