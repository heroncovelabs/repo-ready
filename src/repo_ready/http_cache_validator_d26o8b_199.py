"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, quoted values are accepted, and malformed delta-seconds
values (negative, non-integer, missing) are recorded in ``errors`` instead of
raising.

``evaluate`` combines both headers with the response timing to compute the
freshness lifetime (RFC 9111 section 4.2.1), the current age (section 4.2.3)
and one deterministic action:

* ``bypass``      - the response must not be stored or served from cache.
* ``store_fresh`` - the cached response is fresh and may be used as-is.
* ``serve_stale`` - stale, but within ``stale-while-revalidate`` (RFC 5861).
* ``revalidate``  - the cache must contact the origin before reuse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: values too large to represent are treated as 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; delta values are ``None`` when absent or malformed."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: Tuple[str, ...] = ()
    errors: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: Optional[int]
    current_age: int


def _split_directives(header: str) -> List[str]:
    """Split on commas that are not inside a quoted-string."""
    parts: List[str] = []
    current: List[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return a non-negative integer, or ``None`` if *raw* is not valid delta-seconds."""
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value; never raises on malformed input."""
    if not header:
        return CacheControl()

    deltas: Dict[str, Optional[int]] = {}
    flags = set()
    malformed: List[str] = []
    errors: List[str] = []

    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = raw_value if sep else None
        if name in _DELTA_DIRECTIVES:
            # RFC 9111 section 4.2.1: use the first occurrence of a directive.
            if name in deltas or name in malformed:
                continue
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                malformed.append(name)
                errors.append(f"{name}: invalid delta-seconds {value!r}")
            else:
                deltas[name] = seconds
        elif name in ("no-cache", "no-store", "immutable", "private", "public"):
            # Field-name arguments of no-cache/private are treated as the
            # unqualified form, which RFC 9111 permits as the safe choice.
            flags.add(name)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
        errors=tuple(errors),
    )


def parse_age(header: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header; ``None`` if absent or malformed (RFC 9111 section 5.1)."""
    return _parse_delta_seconds(header)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: Optional[int] = None,
    expires: Optional[int] = None,
) -> Optional[int]:
    """Return the freshness lifetime in seconds, or ``None`` if it is unknown or invalid.

    A shared cache prefers ``s-maxage`` over ``max-age``; both take precedence
    over ``Expires - Date``. A malformed directive that would have been used
    makes the lifetime invalid, so the response is treated as stale.
    """
    candidates = (("s-maxage", response.s_maxage),) if shared else ()
    candidates += (("max-age", response.max_age),)
    for name, value in candidates:
        if value is not None:
            return value
        if name in response.malformed:
            return None
    if expires is not None and date is not None:
        return max(0, expires - date)
    return None


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    age: Optional[int] = None,
) -> int:
    """Compute the current age per RFC 9111 section 4.2.3."""
    date_value = response_time if date is None else date
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def evaluate(
    response_header: Optional[str],
    *,
    request_header: Optional[str] = None,
    shared: bool,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    expires: Optional[int] = None,
    age_header: Optional[str] = None,
    has_authorization: bool = False,
) -> CacheDecision:
    """Decide how a shared or private cache may use a stored response.

    Times are integer seconds since the epoch. Precedence is: ``no-store``
    (request or response), shared-cache restrictions, ``no-cache``, then
    freshness, ``stale-while-revalidate`` and finally revalidation.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=parse_age(age_header),
    )

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return decide(BYPASS, "no-store directive present")
    if shared and response.private:
        return decide(BYPASS, "private response in shared cache")
    if shared and has_authorization and not (response.public or response.s_maxage is not None):
        return decide(BYPASS, "authorized request without public or s-maxage")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache")
    if lifetime is None:
        return decide(REVALIDATE, "no valid freshness lifetime")

    fresh = age < lifetime
    # RFC 8246: an immutable response is not revalidated while fresh.
    if not (fresh and response.immutable):
        if request.no_cache:
            return decide(REVALIDATE, "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return decide(REVALIDATE, "older than request max-age")
    if fresh:
        return decide(STORE_FRESH, "response is fresh")
    if age < lifetime + (response.stale_while_revalidate or 0):
        return decide(SERVE_STALE, "within stale-while-revalidate window")
    return decide(REVALIDATE, "response is stale")
