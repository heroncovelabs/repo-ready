"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` field value into a
``CacheControl`` record.  Directive names are matched case-insensitively,
commas inside quoted strings are respected and the first occurrence of a
repeated directive wins.  Age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; anything else is
dropped and its name recorded in ``CacheControl.invalid`` instead of raising.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` combines them into one of four deterministic
``CacheAction`` values for a shared or private cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


class CacheAction(str, Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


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
    invalid: frozenset[str] = frozenset()


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control field value; malformed age values are recorded, not raised."""
    values: dict[str, int] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    seen: set[str] = set()
    for item in _split_directives(header or ""):
        name, _, raw_value = item.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(raw_value)
            if seconds is None:
                invalid.add(name)
            else:
                values[name] = seconds
        elif name in FLAG_DIRECTIVES:
            # Qualified forms such as no-cache="Set-Cookie" are treated as unqualified.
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
        invalid=frozenset(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both fall back to
    ``expires - date``.  Invalid freshness information makes the response stale.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_value: int = 0,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3)."""
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    lifetime: int,
) -> CacheAction:
    """Choose how a cache should handle ``response`` for ``request``.

    Precedence: ``no-store`` (either side) and ``private`` in a shared cache
    bypass the cache; response ``no-cache`` forces revalidation; a fresh
    response is served unless the request's ``no-cache`` or ``max-age``
    demands otherwise (``immutable`` exempts fresh responses from request
    ``no-cache``); a stale response within ``stale-while-revalidate`` is
    served stale; everything else is revalidated.
    """
    if request.no_store or response.no_store:
        return CacheAction.BYPASS
    if shared and response.private:
        return CacheAction.BYPASS
    if response.no_cache:
        return CacheAction.REVALIDATE
    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return CacheAction.REVALIDATE
    if request.max_age is not None and age > request.max_age:
        return CacheAction.REVALIDATE
    if fresh:
        return CacheAction.STORE_FRESH
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return CacheAction.SERVE_STALE
    return CacheAction.REVALIDATE


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    items: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            items.append("".join(current))
            current = []
            continue
        current.append(char)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _parse_delta_seconds(raw: str) -> int | None:
    """Parse ``1*DIGIT`` (optionally quoted); return None when malformed."""
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)
