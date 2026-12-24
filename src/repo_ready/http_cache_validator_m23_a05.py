"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Implements the parts of RFC 9111 (plus ``stale-while-revalidate`` from
RFC 5861 and ``immutable`` from RFC 8246) needed to answer one question for a
stored response: may it be served as-is, served stale while revalidating in
the background, must it be revalidated, or must the cache be bypassed?

Parsing is lenient and never raises.  Directive names are case-insensitive,
arguments may be tokens or quoted strings, and the first occurrence of a
directive wins.  Age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) whose argument is not a non-negative integer are
recorded in :attr:`CacheControl.invalid` instead of being applied; an invalid
freshness directive makes the response stale (RFC 9111 section 4.2.1).

Qualified ``private="..."`` and ``no-cache="..."`` forms are treated as their
unqualified forms, which RFC 9111 sections 5.2.2.4 and 5.2.2.7 permit.

All times are seconds since the epoch; HTTP-date parsing is left to callers.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are capped to this.
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)


@dataclass(frozen=True)
class CacheControl:
    """The recognised directives of one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split a header on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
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
    return parts


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer argument, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    seen: dict[str, str | None] = {}
    for part in _split_directives(header or ""):
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if name and name not in seen:
            seen[name] = value if sep else None

    ages: dict[str, int | None] = {}
    invalid: set[str] = set()
    for name in _AGE_DIRECTIVES:
        if name not in seen:
            ages[name] = None
            continue
        ages[name] = _parse_delta_seconds(seen[name])
        if ages[name] is None:
            invalid.add(name)

    flags = {name.replace("-", "_"): name in seen for name in _FLAG_DIRECTIVES}
    return CacheControl(
        max_age=ages["max-age"],
        s_maxage=ages["s-maxage"],
        stale_while_revalidate=ages["stale-while-revalidate"],
        invalid=frozenset(invalid),
        **flags,
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime (RFC 9111 section 4.2.1).

    ``s-maxage`` overrides ``max-age`` for shared caches, which in turn
    overrides ``Expires``.  No heuristic freshness is applied.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the stored response's age (RFC 9111 section 4.2.3).

    A malformed ``Age`` header is ignored, as section 5.1 recommends.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    first_age = (age_header or "").split(",")[0]
    age_value = _parse_delta_seconds(first_age) or 0

    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    expires: float | None = None,
    age_header: str | None = None,
    has_authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a request.

    ``shared`` selects shared-cache rules (``s-maxage``, ``private``,
    ``proxy-revalidate`` and the ``Authorization`` restriction of RFC 9111
    section 3.5).  Fresh ``immutable`` responses ignore request-initiated
    revalidation (``no-cache`` and ``max-age``) as described in RFC 8246.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        now=now,
        response_time=response_time,
        request_time=request_time,
        date=date,
        age_header=age_header,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    explicitly_shareable = (
        response.public or response.must_revalidate or response.s_maxage is not None
    )
    if shared and has_authorization and not explicitly_shareable:
        return result(BYPASS, "authorized request in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    if age < lifetime:
        if response.immutable:
            return result(STORE_FRESH, "fresh immutable")
        if request.no_cache:
            return result(REVALIDATE, "request no-cache")
        # A malformed request max-age is treated as max-age=0.
        request_max_age = 0 if "max-age" in request.invalid else request.max_age
        if request_max_age is not None and age > request_max_age:
            return result(REVALIDATE, "request max-age exceeded")
        return result(STORE_FRESH, "fresh")

    stale_allowed = not (
        request.no_cache
        or response.must_revalidate
        or (shared and response.proxy_revalidate)
    )
    window = response.stale_while_revalidate
    if stale_allowed and window is not None and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
