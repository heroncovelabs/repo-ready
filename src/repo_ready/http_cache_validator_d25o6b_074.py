"""Parse HTTP Cache-Control headers and decide what a cache should do (RFC 9111).

:func:`parse_cache_control` turns a request or response ``Cache-Control``
field value into a :class:`CacheControl`.  Directive names are matched
case-insensitively and unknown directives are ignored.  Delta-seconds
arguments (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers; anything else (negative, fractional, missing or
non-numeric values) is recorded in :attr:`CacheControl.malformed` instead of
raising.  Following RFC 9111 section 4.2.1, a response whose applicable
freshness directive is malformed is treated as stale.

:func:`decide` combines the parsed request and response directives with the
response's current age (see :func:`current_age`) into one of four actions:

* ``store_fresh`` - the stored response is fresh and may be served as is;
* ``revalidate`` - the response must be validated with the origin first;
* ``serve_stale`` - the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
* ``bypass`` - the response must not be stored or served from this cache.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: values above 2**31 are replaced by 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"\d+")
_DIRECTIVE_RE = re.compile(
    r'\s*(?P<name>[^=,\s]+)\s*(?:=\s*(?P<value>"(?:[^"\\]|\\.)*"|[^,]*))?\s*(?:,|$)'
)
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` field value.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``malformed`` in header order.
    """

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
    """The action a cache should take and the numbers that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if invalid.

    A quoted value is accepted (RFC 9111 section 5.2) and large values are
    capped at :data:`MAX_DELTA_SECONDS`.
    """
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` field value.

    When a delta-seconds directive appears more than once, the first
    occurrence wins (RFC 9111 section 4.2.1).
    """
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name = match.group("name").lower()
        if name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name in _DELTA_DIRECTIVES and name not in deltas:
            seconds = parse_delta_seconds(match.group("value"))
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


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    Shared caches prefer ``s-maxage`` over ``max-age``.  A malformed
    applicable directive, or no explicit lifetime at all, yields ``0`` so the
    response is treated as stale.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    response_time: float,
    now: float,
    request_time: float | None = None,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 section 4.2.3).

    Times are POSIX timestamps.  ``request_time`` defaults to
    ``response_time`` and ``date`` to ``response_time``.  An invalid ``Age``
    field value is ignored (RFC 9111 section 5.1); for a list-based value
    only the first member is used.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    age_value = 0
    if age_header is not None:
        age_value = parse_delta_seconds(age_header.split(",")[0]) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    age: int,
    *,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle ``response`` for ``request``.

    Precedence: ``no-store`` (request or response) bypasses the cache, as
    does ``private`` in a shared cache; response ``no-cache`` forces
    revalidation; a fresh response is served unless the request asks for
    revalidation (``no-cache``, or a ``max-age`` the age exceeds), which
    ``immutable`` overrides; a stale response within its
    ``stale-while-revalidate`` window is served stale; otherwise the
    response is revalidated.  A malformed request ``max-age`` counts as 0.
    """
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    request_max_age = request.max_age
    if request_max_age is None and "max-age" in request.malformed:
        request_max_age = 0
    client_wants_validation = request.no_cache or (
        request_max_age is not None and age > request_max_age
    )

    if age < lifetime:
        if response.immutable:
            return result(STORE_FRESH, "fresh immutable response")
        if client_wants_validation:
            return result(REVALIDATE, "request requires validation")
        return result(STORE_FRESH, "fresh response")

    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr and not client_wants_validation:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale response")
