"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Implements the freshness model of RFC 9111 (sections 4.2 and 5.2) together with
the ``stale-while-revalidate`` (RFC 5861) and ``immutable`` (RFC 8246)
extensions.  Directive names are matched case-insensitively.

Malformed delta-seconds values (negative, fractional, non-numeric or missing)
never raise: the directive is dropped and its name is recorded in
:attr:`CacheControl.malformed`.  A malformed freshness directive makes the
response stale, as RFC 9111 section 4.2.1 encourages, so the cache revalidates
instead of trusting it.

Qualified ``private="..."`` and ``no-cache="..."`` forms are treated like their
unqualified forms, which is the conservative reading.  All timestamps are POSIX
seconds; callers parse HTTP-dates themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: values too large to represent are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DIRECTIVE_SPLIT_RE = re.compile(r',(?=(?:[^"]*"[^"]*")*[^"]*$)')
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "immutable", "private", "public"})


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one request or response ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` with the figures it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; unknown directives are ignored.

    When a directive repeats, its first occurrence wins.
    """
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for part in _DIRECTIVE_SPLIT_RE.split(header or ""):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name in _DELTA_DIRECTIVES and name not in deltas:
            value = raw_value.strip().strip('"') if sep else None
            seconds = _parse_delta_seconds(value)
            deltas[name] = seconds
            if seconds is None:
                malformed.append(name)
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
    )


def parse_age(header: str | None) -> int:
    """Parse an ``Age`` field value; invalid values are ignored (RFC 9111 5.1)."""
    first = (header or "").split(",")[0].strip()
    return _parse_delta_seconds(first) or 0


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    No heuristic freshness is applied: without explicit information the
    response is immediately stale.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3)."""
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = parse_age(age_header) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    request_header: str | None = None,
    date: float | None = None,
    expires: float | None = None,
    age_header: str | None = None,
) -> CacheDecision:
    """Decide whether a stored response may satisfy a request.

    Precedence: ``no-store`` (request or response) and ``private`` in a shared
    cache bypass the cache; response ``no-cache``, request ``no-cache`` (unless
    the response is fresh and ``immutable``) and an age above the request
    ``max-age`` force revalidation; a fresh response is served; a stale response
    within its ``stale-while-revalidate`` window is served stale, except when
    ``s-maxage`` applies, which implies ``proxy-revalidate`` for shared caches.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age_header=age_header,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    must_revalidate = shared and response.s_maxage is not None
    swr = response.stale_while_revalidate
    if swr is not None and not must_revalidate and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
