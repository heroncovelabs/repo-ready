"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a header value into a :class:`CacheControl`.
Directive names are case-insensitive, quoted-string arguments are accepted, and
malformed directives (negative, non-integer or empty delta-seconds) are
recorded in ``CacheControl.errors`` and ignored instead of raising.

``decide`` combines a parsed response (and optional request) with the current
age to produce one of the deterministic actions ``store_fresh``,
``revalidate``, ``serve_stale`` or ``bypass`` for a shared or private cache.
Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

__all__ = [
    "BYPASS",
    "CacheControl",
    "CacheDecision",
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

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error", "max-stale", "min-fresh"}
)
_MAX_DELTA = 2**31  # RFC 9111 section 1.2.2: clamp overflow to 2^31


@dataclass
class CacheControl:
    """Parsed Cache-Control header."""

    directives: Dict[str, Optional[str]] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: int
    age: int


def _split(header: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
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
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return parts


def _delta(name: str, value: Optional[str]) -> Optional[int]:
    if value is None:
        raise ValueError("missing value")
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        raise ValueError("invalid delta-seconds %r" % value)
    return min(int(value), _MAX_DELTA)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control value; never raises on malformed input."""
    cc = CacheControl()
    if not isinstance(header, str):
        if header is not None:
            cc.errors.append("header is not a string")
        return cc
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        value_opt: Optional[str] = value.strip() if sep else None
        if not name:
            cc.errors.append("empty directive name")
            continue
        if name in _DELTA_DIRECTIVES:
            try:
                number = _delta(name, value_opt)
            except ValueError as exc:
                cc.errors.append("%s: %s" % (name, exc))
                continue
            cc.directives.setdefault(name, value_opt)
            if name == "max-age" and cc.max_age is None:
                cc.max_age = number
            elif name == "s-maxage" and cc.s_maxage is None:
                cc.s_maxage = number
            elif name == "stale-while-revalidate" and cc.stale_while_revalidate is None:
                cc.stale_while_revalidate = number
            continue
        if value_opt is not None and len(value_opt) >= 2 and value_opt[0] == value_opt[-1] == '"':
            value_opt = value_opt[1:-1]
        cc.directives.setdefault(name, value_opt)
        if name == "no-cache":
            cc.no_cache = True
        elif name == "no-store":
            cc.no_store = True
        elif name == "immutable":
            cc.immutable = True
        elif name == "private":
            cc.private = True
        elif name == "public":
            cc.public = True
        elif name == "must-revalidate":
            cc.must_revalidate = True
        elif name == "proxy-revalidate":
            cc.proxy_revalidate = True
    return cc


def freshness_lifetime(cc: CacheControl, shared: bool = True) -> int:
    """Freshness lifetime in seconds; s-maxage overrides max-age in shared caches."""
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    age_header: Optional[object] = None,
    now: float = 0,
    response_time: float = 0,
    date_value: Optional[float] = None,
    request_time: Optional[float] = None,
) -> int:
    """RFC 9111 section 4.2.3 current age; invalid Age values count as 0."""
    age_value = 0
    if age_header is not None:
        text = str(age_header).strip()
        if text.isascii() and text.isdigit():
            age_value = min(int(text), _MAX_DELTA)
    apparent = 0.0
    if date_value is not None:
        apparent = max(0.0, response_time - date_value)
    req = request_time if request_time is not None else response_time
    response_delay = max(0.0, response_time - req)
    corrected_initial = max(apparent, age_value + response_delay)
    resident = max(0.0, now - response_time)
    return int(corrected_initial + resident)


def decide(
    response: Optional[str],
    age: int = 0,
    shared: bool = True,
    request: Optional[str] = None,
) -> CacheDecision:
    """Decide the cache action for a stored response of the given age."""
    resp = parse_cache_control(response)
    req = parse_cache_control(request)
    try:
        age = max(0, int(age))
    except (TypeError, ValueError):
        age = 0
    lifetime = freshness_lifetime(resp, shared)

    def out(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if resp.no_store or req.no_store:
        return out(BYPASS, "no-store")
    if shared and resp.private:
        return out(BYPASS, "private response in shared cache")
    if req.no_cache or resp.no_cache:
        return out(REVALIDATE, "no-cache")
    if req.max_age is not None and age > req.max_age:
        return out(REVALIDATE, "request max-age exceeded")
    if resp.immutable and age <= lifetime:
        return out(STORE_FRESH, "immutable and fresh")
    if age < lifetime:
        if req.directives.get("min-fresh") is not None:
            try:
                if lifetime - age < int(req.directives["min-fresh"] or 0):
                    return out(REVALIDATE, "request min-fresh not satisfied")
            except ValueError:
                pass
        return out(STORE_FRESH, "fresh")
    must = resp.must_revalidate or (shared and resp.proxy_revalidate)
    if shared and resp.s_maxage is not None:
        must = True  # s-maxage implies proxy-revalidate
    staleness = age - lifetime
    if (
        not must
        and resp.stale_while_revalidate is not None
        and staleness <= resp.stale_while_revalidate
    ):
        return out(SERVE_STALE, "within stale-while-revalidate")
    return out(REVALIDATE, "stale")
