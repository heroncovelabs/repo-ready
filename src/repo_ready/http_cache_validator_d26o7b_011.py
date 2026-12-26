"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` parses a header value case-insensitively into a
:class:`CacheControl`.  Malformed delta-seconds (negative, non-integer) are
ignored and recorded in ``errors`` instead of raising.  ``decide`` returns one
of ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.
Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_SECONDS = ("max-age", "s-maxage", "stale-while-revalidate")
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


def _split(value: str) -> list:
    parts, cur, quoted, esc = [], [], False, False
    for ch in value:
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


def parse_cache_control(value: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    cc = CacheControl()
    if not isinstance(value, str):
        return cc
    for raw in _split(value):
        raw = raw.strip()
        if not raw:
            continue
        name, eq, arg = raw.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if name in _SECONDS:
            if len(arg) >= 2 and arg[0] == arg[-1] == '"':
                arg = arg[1:-1]
            if not eq or not (arg.isascii() and arg.isdigit()):
                cc.errors.append(f"invalid {name}: {raw!r}")
                continue
            setattr(cc, name.replace("-", "_"), int(arg))
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
    return cc


def freshness_lifetime(cc: CacheControl, shared: bool = True) -> int:
    """Freshness lifetime in seconds (0 when no explicit lifetime)."""
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(age_header=None, now: float = 0.0, response_time: float = 0.0,
                date_value: Optional[float] = None) -> int:
    """Current age: max(apparent, corrected) age plus residence time."""
    try:
        age = int(str(age_header).strip()) if age_header is not None else 0
    except ValueError:
        age = 0
    if age < 0:
        age = 0
    apparent = max(0.0, response_time - date_value) if date_value is not None else 0.0
    resident = max(0.0, now - response_time)
    return int(max(apparent, age) + resident)


def decide(response_cc, age: int = 0, shared: bool = True,
           request_cc=None) -> str:
    """Return the cache action for a response of the given current age."""
    resp = response_cc if isinstance(response_cc, CacheControl) else parse_cache_control(response_cc)
    req = request_cc if isinstance(request_cc, CacheControl) else parse_cache_control(request_cc)
    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.no_cache or req.no_cache:
        return REVALIDATE
    age = max(0, int(age))
    lifetime = freshness_lifetime(resp, shared)
    if req.max_age is not None and age > req.max_age:
        return REVALIDATE
    if age < lifetime:
        return STORE_FRESH
    if resp.stale_while_revalidate is not None and (
            age - lifetime) <= resp.stale_while_revalidate:
        return SERVE_STALE
    return REVALIDATE
