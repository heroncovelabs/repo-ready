"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value (request or
response) into a :class:`CacheControl`.  Directive names are matched
case-insensitively and quoted values are unquoted.  Delta-seconds values
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be non-negative
integers; anything else is recorded in ``CacheControl.malformed`` instead of
raising.  Following RFC 9111 section 4.2.1, the first occurrence of a
repeated directive wins and a malformed ``max-age``/``s-maxage`` makes the
response stale (freshness lifetime of zero).

``freshness_lifetime`` and ``current_age`` implement sections 4.2.1 and
4.2.3, and ``decide`` folds everything into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: ``no-cache`` on the request or response, a stale response
  outside its ``stale-while-revalidate`` window, or a response older than
  the request's ``max-age``;
- ``serve_stale``: a stale response within its ``stale-while-revalidate``
  window;
- ``store_fresh``: a fresh response that can be served from cache.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds fields are ``None`` when absent or malformed; the names of
    malformed directives are listed, in header order, in ``malformed``.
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
    """Outcome of :func:`decide` with the numbers that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative integer seconds, or ``None`` if invalid."""
    if value is None:
        return None
    value = value.strip()
    if not value.isascii() or not value.isdigit():
        return None
    return int(value)


def _split_directives(header: str) -> list[tuple[str, str | None]]:
    directives: list[tuple[str, str | None]] = []
    for part in header.split(","):
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if not sep:
            directives.append((name, None))
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        directives.append((name, value))
    return directives


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    if not header:
        return CacheControl()
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for name, value in _split_directives(header):
        if name in _DELTA_DIRECTIVES:
            if name in deltas:
                continue
            seconds = parse_delta_seconds(value)
            if seconds is None:
                malformed.append(name)
            deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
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
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    A shared cache prefers ``s-maxage`` over ``max-age``; ``Expires - Date``
    (epoch seconds) is the fallback.  Malformed or missing freshness
    information yields ``0``, i.e. the response is stale.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.malformed:
        return 0
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int = 0,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3."""
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    *,
    request_header: str | None = None,
    shared: bool = False,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    expires: float | None = None,
    age_header: str | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response.

    ``shared`` selects shared-cache semantics (``s-maxage`` applies and
    ``private`` responses are not stored).  A malformed ``Age`` header is
    ignored.  Directive precedence is fixed, so the result is deterministic.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=parse_delta_seconds(age_header) or 0,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if age < lifetime:
        if request.max_age is not None and age > request.max_age and not response.immutable:
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness < window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
