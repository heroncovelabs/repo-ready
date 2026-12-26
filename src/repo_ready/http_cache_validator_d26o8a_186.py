"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"^[0-9]+$")


@dataclass
class CacheDirectives:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: list = field(default_factory=list)
    extensions: dict = field(default_factory=dict)


def _split(header: str) -> list:
    parts, cur, quoted, esc = [], [], False, False
    for ch in header:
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


def parse_cache_control(header: Optional[str]) -> CacheDirectives:
    """Parse a Cache-Control value. Never raises; problems go in ``errors``.

    A malformed or conflicting age directive is dropped and recorded, and
    ``freshness_lifetime`` then treats the response as immediately stale.
    """
    d = CacheDirectives()
    if not isinstance(header, str):
        if header is not None:
            d.errors.append("header is not a string")
        return d
    bad = set()
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, eq, value = item.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if not name:
            d.errors.append(f"empty directive name: {item!r}")
            continue
        if eq and len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if name in _AGE_DIRECTIVES:
            if not eq or not _DIGITS.match(value) or not value.isascii():
                d.errors.append(f"malformed {name}: {item!r}")
                bad.add(name)
                continue
            num = int(value)
            attr = name.replace("-", "_")
            cur = getattr(d, attr)
            if name in bad or (cur is not None and cur != num):
                d.errors.append(f"conflicting {name}")
                bad.add(name)
                setattr(d, attr, None)
                continue
            setattr(d, attr, num)
        elif name in _FLAGS:
            setattr(d, name.replace("-", "_"), True)
        else:
            d.extensions[name] = value if eq else None
    # a malformed duplicate invalidates any earlier valid value
    for name in bad:
        setattr(d, name.replace("-", "_"), None)
    return d


def freshness_lifetime(resp: CacheDirectives, shared: bool,
                       expires_in: Optional[float] = None) -> int:
    """Seconds of freshness. 0 when absent, malformed or unknown."""
    if shared and resp.s_maxage is not None:
        return resp.s_maxage
    if resp.max_age is not None:
        return resp.max_age
    if expires_in is not None and expires_in > 0:
        return int(expires_in)
    return 0


def current_age(age_header: Optional[object] = None, date: Optional[float] = None,
                response_time: float = 0.0, now: float = 0.0,
                response_delay: float = 0.0) -> float:
    """RFC 9111 section 4.2.3 age calculation (epoch seconds)."""
    age_value = 0.0
    if age_header is not None:
        text = str(age_header).strip()
        if _DIGITS.match(text) and text.isascii():
            age_value = float(int(text))
    apparent = max(0.0, response_time - date) if date is not None else 0.0
    initial = max(apparent, age_value) + max(0.0, response_delay)
    return initial + max(0.0, now - response_time)


def decide(request_header: Optional[str], response_header: Optional[str], *,
           shared: bool, age: float, expires_in: Optional[float] = None) -> str:
    """Return store_fresh, revalidate, serve_stale or bypass."""
    req = parse_cache_control(request_header)
    resp = parse_cache_control(response_header)
    if req.no_store or resp.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if req.no_cache or resp.no_cache:
        return REVALIDATE
    lifetime = freshness_lifetime(resp, shared, expires_in)
    if req.max_age is not None:
        lifetime = min(lifetime, req.max_age)
    if age < lifetime:
        return STORE_FRESH
    return _stale(resp, req, lifetime, age)


def _stale(resp: CacheDirectives, req: CacheDirectives, lifetime: float,
           age: float) -> str:
    swr = resp.stale_while_revalidate
    if swr is not None and req.max_age is None and age - lifetime < swr:
        return SERVE_STALE
    return REVALIDATE
