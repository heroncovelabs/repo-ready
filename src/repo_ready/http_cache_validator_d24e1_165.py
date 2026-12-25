"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
    "only-if-cached",
    "no-transform",
)
_UNBOUNDED = 2**63


@dataclass
class CacheControl:
    """Parsed Cache-Control header."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    max_stale: Optional[int] = None
    min_fresh: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    only_if_cached: bool = False
    no_transform: bool = False
    extensions: Dict[str, Optional[str]] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


def _split(header: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    quoted = False
    escape = False
    for ch in header:
        if quoted:
            cur.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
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


def _delta_seconds(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    v = value.strip()
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        v = v[1:-1]
    if not v or not v.isascii() or not v.isdigit():
        return None
    return int(v)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value; never raises on malformed input."""
    cc = CacheControl()
    if not header or not isinstance(header, str):
        return cc
    for raw in _split(header):
        raw = raw.strip()
        if not raw:
            continue
        name, sep, value = raw.partition("=")
        name = name.strip().lower()
        value_s: Optional[str] = value.strip() if sep else None
        if not name:
            cc.errors.append(f"empty directive name: {raw!r}")
            continue
        attr = name.replace("-", "_")
        if name in _DELTA_DIRECTIVES:
            if name == "max-stale" and value_s is None:
                cc.max_stale = _UNBOUNDED
                continue
            secs = _delta_seconds(value_s)
            if secs is None:
                cc.errors.append(f"invalid delta-seconds for {name}: {value_s!r}")
                continue
            if getattr(cc, attr) is None:  # first occurrence wins
                setattr(cc, attr, secs)
        elif name in _FLAG_DIRECTIVES:
            setattr(cc, attr, True)
        else:
            cc.extensions[name] = value_s
    return cc


@dataclass
class Decision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def freshness_lifetime(resp: CacheControl, shared: bool = False) -> int:
    """Freshness lifetime in seconds; s-maxage overrides max-age for shared caches."""
    if shared and resp.s_maxage is not None:
        return resp.s_maxage
    if resp.max_age is not None:
        return resp.max_age
    return 0


def current_age(
    age_header: Optional[object] = None,
    response_time: float = 0.0,
    now: float = 0.0,
    date_value: Optional[float] = None,
    request_time: Optional[float] = None,
) -> int:
    """RFC 9111 section 4.2.3 age calculation. Malformed Age values count as 0."""
    age = _delta_seconds(str(age_header)) if age_header is not None else None
    if age is None:
        age = 0
    if request_time is None:
        request_time = response_time
    apparent = 0.0
    if date_value is not None:
        apparent = max(0.0, response_time - date_value)
    corrected_initial = max(apparent, age + max(0.0, response_time - request_time))
    resident = max(0.0, now - response_time)
    return int(corrected_initial + resident)


def decide(
    response_cache_control: Optional[str],
    request_cache_control: Optional[str] = None,
    age: int = 0,
    shared: bool = False,
) -> Decision:
    """Return a deterministic cache action for a stored response.

    ``age`` is the current age in seconds. Actions: store_fresh (serve from
    cache as fresh), revalidate, serve_stale, bypass (do not use or store).
    """
    resp = parse_cache_control(response_cache_control)
    req = parse_cache_control(request_cache_control)
    age = max(0, int(age))
    life = freshness_lifetime(resp, shared)

    def d(action: str, reason: str) -> Decision:
        return Decision(action, life, age, reason)

    if resp.no_store or req.no_store:
        return d(BYPASS, "no-store")
    if shared and resp.private:
        return d(BYPASS, "private response in shared cache")
    if req.no_cache or resp.no_cache:
        return d(REVALIDATE, "no-cache")

    if resp.immutable and age < life:
        return d(STORE_FRESH, "immutable and fresh")

    req_life = life
    if req.max_age is not None:
        req_life = min(req_life, req.max_age)
    if age + (req.min_fresh or 0) < req_life:
        return d(STORE_FRESH, "fresh")

    must = resp.must_revalidate or (shared and resp.proxy_revalidate)
    if not must:
        if req.max_stale is not None and age >= life and age - life <= req.max_stale:
            return d(SERVE_STALE, "client accepts stale (max-stale)")
        if (
            resp.stale_while_revalidate is not None
            and req.max_age is None
            and age - life < resp.stale_while_revalidate
        ):
            return d(SERVE_STALE, "within stale-while-revalidate")
    return d(REVALIDATE, "stale")
