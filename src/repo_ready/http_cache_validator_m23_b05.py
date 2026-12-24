"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

Pure standard library.  :func:`parse_cache_control` parses a header value
case-insensitively into a :class:`CacheControl`.  Malformed delta-seconds
(negative, non-integer, empty) never raise: the directive is recorded in
``errors`` and treated as zero seconds (stale) for freshness purposes.

:func:`decide` returns one of ``store_fresh``, ``revalidate``,
``serve_stale`` or ``bypass``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    # Age directives present but malformed (treated as 0 seconds).
    malformed: tuple = ()
    errors: tuple = field(default_factory=tuple)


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


def _delta(value: str) -> Optional[int]:
    v = value.strip()
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        v = v[1:-1]
    if not v or not v.isascii() or not v.isdigit():
        return None
    return int(v)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad content."""
    if header is None or not isinstance(header, str):
        return CacheControl()
    values: dict = {}
    flags: set = set()
    malformed: list = []
    errors: list = []
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, eq, val = item.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            parsed = _delta(val) if eq else None
            if parsed is None:
                if name not in malformed:
                    malformed.append(name)
                errors.append(f"malformed {name}: {item!r}")
                values[name] = 0
            elif name in values and name not in malformed:
                # Duplicate: keep the most conservative (smallest) value.
                values[name] = min(values[name], parsed)
            elif name not in malformed:
                values[name] = parsed
        elif name in _FLAGS:
            flags.add(name)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, shared: bool = True) -> int:
    """Seconds the response is fresh; s-maxage overrides max-age (shared only)."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(age_header: object = 0, resident_time_s: object = 0) -> int:
    """Current age: Age header plus time resident; invalid input counts as 0."""
    total = 0
    for v in (age_header, resident_time_s):
        if isinstance(v, bool):
            continue
        if isinstance(v, str):
            v = _delta(v)
        if isinstance(v, (int, float)) and v >= 0 and v == v and v != float("inf"):
            total += int(v)
    return total


def decide(
    response_header: Optional[str],
    request_header: Optional[str] = None,
    age_header: object = 0,
    resident_time_s: object = 0,
    shared: bool = True,
) -> str:
    """Deterministic cache action for a stored response."""
    resp = parse_cache_control(response_header)
    req = parse_cache_control(request_header)
    if resp.no_store or req.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if resp.no_cache or req.no_cache:
        return REVALIDATE
    age = current_age(age_header, resident_time_s)
    lifetime = freshness_lifetime(resp, shared)
    if req.max_age is not None and age > req.max_age:
        return REVALIDATE
    if age < lifetime or (resp.immutable and lifetime > 0 and age >= 0 and age < lifetime):
        return STORE_FRESH
    swr = resp.stale_while_revalidate or 0
    if age - lifetime < swr:
        return SERVE_STALE
    return REVALIDATE
