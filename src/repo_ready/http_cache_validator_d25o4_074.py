"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a header value into a :class:`CacheControl`.
Directive names are case-insensitive.  Delta-seconds directives (``max-age``,
``s-maxage``, ``stale-while-revalidate``) with negative, non-integer or
otherwise malformed values are ignored and recorded in ``errors`` rather than
raising.  ``decide`` returns one of ``store_fresh``, ``revalidate``,
``serve_stale`` or ``bypass``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAGS = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")
_MAX_DELTA = 2**31  # RFC 9111 section 1.2.2: clamp overflowing values


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    extensions: dict[str, str | None] = field(default_factory=dict)
    errors: tuple[str, ...] = ()


def _split(value: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    quoted = escaped = False
    for ch in value:
        if quoted:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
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
    return [p.strip() for p in parts if p.strip()]


def _unquote(v: str) -> str:
    if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
        return re.sub(r"\\(.)", r"\1", v[1:-1])
    return v


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    if not isinstance(header, str) or not header.strip():
        return CacheControl()
    nums: dict[str, int] = {}
    flags: dict[str, bool] = {}
    ext: dict[str, str | None] = {}
    errors: list[str] = []
    for part in _split(header):
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        value = _unquote(raw.strip()) if sep else None
        if not name:
            errors.append("empty directive name")
        elif name in _DELTA_DIRECTIVES:
            if name in nums:
                errors.append(f"duplicate {name}")
            elif value is None or not _DIGITS.fullmatch(value):
                errors.append(f"invalid {name}")
            else:
                nums[name] = min(int(value), _MAX_DELTA)
        elif name in _FLAGS:
            flags[name] = True  # any "=value" on a flag directive is ignored
        else:
            ext.setdefault(name, value)
    return CacheControl(
        max_age=nums.get("max-age"),
        s_maxage=nums.get("s-maxage"),
        stale_while_revalidate=nums.get("stale-while-revalidate"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        immutable=flags.get("immutable", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        extensions=ext,
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, shared: bool = False) -> int:
    """Seconds of freshness; ``s-maxage`` overrides ``max-age`` in shared caches."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    age_header: int | str | None = None,
    response_time: float = 0,
    now: float = 0,
    date_value: float | None = None,
) -> int:
    """Current age per RFC 9111 section 4.2.3 (simplified, no request delay)."""
    age_value = 0
    if isinstance(age_header, int) and not isinstance(age_header, bool):
        age_value = max(age_header, 0)
    elif isinstance(age_header, str) and _DIGITS.fullmatch(age_header.strip()):
        age_value = min(int(age_header.strip()), _MAX_DELTA)
    apparent = 0.0
    if date_value is not None:
        apparent = max(0.0, response_time - date_value)
    corrected = max(apparent, float(age_value))
    return int(max(0.0, corrected + (now - response_time)))


def is_storable(response: CacheControl, shared: bool = False) -> bool:
    if response.no_store:
        return False
    if shared and response.private:
        return False
    return True


def decide(
    response: CacheControl | str | None,
    request: CacheControl | str | None = None,
    shared: bool = False,
    age: int = 0,
) -> str:
    """Return the cache action for a stored response of the given ``age``."""
    if not isinstance(response, CacheControl):
        response = parse_cache_control(response)
    if not isinstance(request, CacheControl):
        request = parse_cache_control(request)
    age = max(int(age), 0)
    # no-store (request or response) always wins.
    if request.no_store or not is_storable(response, shared):
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE
    lifetime = freshness_lifetime(response, shared)
    if request.max_age is not None and age > request.max_age:
        return REVALIDATE
    if age < lifetime:
        return STORE_FRESH
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return SERVE_STALE
    return REVALIDATE
