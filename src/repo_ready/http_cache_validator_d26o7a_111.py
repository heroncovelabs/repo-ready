"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DIGITS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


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
    errors: Tuple[str, ...] = field(default_factory=tuple)


def _split(header: str):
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


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control value; malformed directives are recorded in errors."""
    if header is None or not isinstance(header, str):
        return CacheControl()
    values: dict = {}
    errors = []
    for raw in _split(header):
        item = raw.strip()
        if not item:
            continue
        name, sep, val = item.partition("=")
        name = name.strip().lower()
        val = val.strip()
        if name in _AGE_DIRECTIVES:
            if len(val) >= 2 and val[0] == val[-1] == '"':
                val = val[1:-1]
            if not sep or not _DIGITS.fullmatch(val):
                errors.append(f"malformed {name}: {item!r}")
                continue
            num = int(val)
            if name in values and values[name] != num:
                errors.append(f"conflicting {name}")
                values[name] = min(values[name], num)
            else:
                values[name] = num
        elif name in _FLAGS:
            values[_FLAGS[name]] = True
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache=values.get("no_cache", False),
        no_store=values.get("no_store", False),
        immutable=values.get("immutable", False),
        private=values.get("private", False),
        public=values.get("public", False),
        errors=tuple(errors),
    )


def freshness_lifetime(
    cc: CacheControl,
    shared: bool = True,
    expires: Optional[float] = None,
    date: Optional[float] = None,
) -> int:
    """Freshness lifetime in seconds (s-maxage > max-age > Expires - Date > 0)."""
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    age_header: Optional[str],
    date: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """RFC 9111 section 4.2.3 current age; invalid Age header counts as 0."""
    age_value = 0
    if isinstance(age_header, str) and _DIGITS.fullmatch(age_header.strip()):
        age_value = int(age_header.strip())
    apparent = max(0.0, response_time - date)
    corrected = age_value + max(0.0, response_time - request_time)
    initial = max(apparent, corrected)
    return int(max(0.0, initial + (now - response_time)))


def decide_action(
    response: CacheControl,
    age: int,
    lifetime: int,
    shared: bool = True,
    request: Optional[CacheControl] = None,
) -> str:
    """Return store_fresh, revalidate, serve_stale or bypass."""
    request = request or CacheControl()
    if response.no_store or request.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if response.no_cache or request.no_cache:
        return REVALIDATE
    if request.max_age is not None and age > request.max_age:
        return REVALIDATE
    if age < lifetime:
        return STORE_FRESH
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return SERVE_STALE
    return REVALIDATE
