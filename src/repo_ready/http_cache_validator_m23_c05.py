"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

from dataclasses import dataclass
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
    errors: tuple = ()
    unknown: tuple = ()


def _split(header: str) -> list:
    parts, cur, quoted, esc = [], [], False, False
    for ch in header:
        if esc:
            cur.append(ch)
            esc = False
        elif quoted and ch == "\\":
            cur.append(ch)
            esc = True
        elif ch == '"':
            quoted = not quoted
            cur.append(ch)
        elif ch == "," and not quoted:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _delta_seconds(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        raw = raw[1:-1]
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    return int(raw)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header; never raises. Problems go to ``errors``."""
    if not isinstance(header, str):
        return CacheControl()
    vals: dict = {}
    errors, unknown = [], []
    for part in _split(header):
        part = part.strip()
        if not part:
            continue
        name, eq, value = part.partition("=")
        name = name.strip().lower()
        value = value.strip() if eq else None
        if not name:
            errors.append(f"empty directive name: {part!r}")
            continue
        if name in _AGE_DIRECTIVES:
            secs = _delta_seconds(value)
            if secs is None:
                errors.append(f"invalid {name} value: {value!r}")
            elif name not in vals:
                vals[name] = secs
        elif name in _FLAGS:
            vals[name] = True
        else:
            unknown.append(name)
    return CacheControl(
        max_age=vals.get("max-age"),
        s_maxage=vals.get("s-maxage"),
        stale_while_revalidate=vals.get("stale-while-revalidate"),
        no_cache=vals.get("no-cache", False),
        no_store=vals.get("no-store", False),
        immutable=vals.get("immutable", False),
        private=vals.get("private", False),
        public=vals.get("public", False),
        errors=tuple(errors),
        unknown=tuple(unknown),
    )


def freshness_lifetime(response: CacheControl, shared: bool = True, default: int = 0) -> int:
    """s-maxage overrides max-age for shared caches only."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return default


def current_age(age_header: int = 0, date_age: int = 0, response_delay: int = 0, resident_time: int = 0) -> int:
    """RFC 9111 section 4.2.3. Negative inputs are clamped to zero."""
    apparent = max(0, date_age)
    corrected = max(0, age_header) + max(0, response_delay)
    return max(apparent, corrected) + max(0, resident_time)


def decide(
    response: CacheControl,
    request: Optional[CacheControl] = None,
    age: int = 0,
    shared: bool = True,
    default_lifetime: int = 0,
) -> str:
    """Return one of store_fresh, revalidate, serve_stale, bypass."""
    request = request or CacheControl()
    age = max(0, age)
    if response.no_store or request.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if response.no_cache or request.no_cache:
        return REVALIDATE
    if request.max_age is not None and age > request.max_age:
        return REVALIDATE
    lifetime = freshness_lifetime(response, shared, default_lifetime)
    if age < lifetime:
        return STORE_FRESH
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return SERVE_STALE
    return REVALIDATE
