"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a header value into a :class:`CacheControl`;
malformed or negative/non-integer delta-seconds are ignored (and recorded in
``errors``) instead of raising.  ``decide`` returns one of the deterministic
actions ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "CacheControl",
    "parse_cache_control",
    "freshness_lifetime",
    "current_age",
    "decide",
    "STORE_FRESH",
    "REVALIDATE",
    "SERVE_STALE",
    "BYPASS",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error",
                     "max-stale", "min-fresh")
_FLAGS = ("no-cache", "no-store", "private", "public", "immutable",
          "must-revalidate", "proxy-revalidate", "no-transform", "only-if-cached")
_DIGITS = re.compile(r"[0-9]+")
_UNBOUNDED = 2 ** 63


@dataclass
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    stale_if_error: Optional[int] = None
    max_stale: Optional[int] = None
    min_fresh: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    extensions: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)


def _split(value: str):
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


def _delta(raw: str) -> Optional[int]:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    if not _DIGITS.fullmatch(raw):
        return None
    return int(raw)


def parse_cache_control(header) -> CacheControl:
    """Parse a Cache-Control value (str, list of str, or None); never raises."""
    cc = CacheControl()
    if header is None:
        return cc
    if isinstance(header, (list, tuple)):
        header = ",".join(str(h) for h in header)
    elif not isinstance(header, str):
        cc.errors.append("header is not a string")
        return cc
    for part in _split(header):
        part = part.strip()
        if not part:
            continue
        name, eq, val = part.partition("=")
        name = name.strip().lower()
        if not name:
            cc.errors.append(f"malformed directive: {part!r}")
            continue
        if name in _DELTA_DIRECTIVES:
            attr = name.replace("-", "_")
            if name == "max-stale" and not eq:
                cc.max_stale = _UNBOUNDED
                continue
            n = _delta(val) if eq else None
            if n is None:
                cc.errors.append(f"invalid delta-seconds for {name}: {val.strip()!r}")
            elif getattr(cc, attr) is None:  # first occurrence wins
                setattr(cc, attr, n)
        elif name in _FLAGS:
            setattr(cc, name.replace("-", "_"), True)
        else:
            cc.extensions[name] = val.strip().strip('"') if eq else True
    return cc


def freshness_lifetime(response: CacheControl, shared: bool = True,
                       expires_in: Optional[int] = None) -> int:
    """Seconds the response stays fresh; s-maxage overrides max-age for shared caches."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_in is not None:
        return max(0, int(expires_in))
    return 0


def current_age(age_header=0, response_time: float = 0, now: float = 0) -> int:
    """Age = Age header (if valid) plus time elapsed since the response was received."""
    base = _delta(str(age_header)) if age_header is not None else 0
    base = base or 0
    elapsed = max(0, now - response_time)
    return int(base + elapsed)


def decide(response_cc, age: int = 0, request_cc=None, shared: bool = True,
           expires_in: Optional[int] = None) -> str:
    """Return the cache action for a stored response."""
    resp = response_cc if isinstance(response_cc, CacheControl) else parse_cache_control(response_cc)
    req = request_cc if isinstance(request_cc, CacheControl) else parse_cache_control(request_cc)
    age = max(0, int(age))

    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if req.no_cache or resp.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(resp, shared, expires_in)
    if resp.immutable and resp.max_age is None and resp.s_maxage is None:
        lifetime = max(lifetime, 31536000)
    if req.max_age is not None:
        lifetime = min(lifetime, req.max_age)
    margin = req.min_fresh or 0
    if lifetime - age > margin:
        return STORE_FRESH

    staleness = max(0, age - lifetime)
    if resp.must_revalidate or (shared and resp.proxy_revalidate):
        return REVALIDATE
    if req.max_stale is not None and margin == 0 and staleness <= req.max_stale:
        return SERVE_STALE
    if resp.stale_while_revalidate is not None and staleness <= resp.stale_while_revalidate:
        return SERVE_STALE
    return REVALIDATE
