"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, commas inside quoted strings do not split directives, and
the first occurrence of a repeated directive wins.  Age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be non-negative
integers (optionally quoted); malformed values are never raised as errors but
are dropped and listed in :attr:`CacheControl.invalid`.  Following RFC 9111
section 4.2.1, a response with invalid freshness information is treated as
stale.

``decide`` combines a :class:`StoredResponse`, the current time and an
optional request ``Cache-Control`` header into a :class:`CacheDecision` whose
action is one of:

- ``bypass``: ``no-store`` on the request or response, or ``private`` in a
  shared cache; the response must not be stored or served from cache;
- ``revalidate``: the response must be validated with the origin first;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background.

Only the Python standard library is used, and identical inputs always yield
identical decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "StoredResponse",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are capped to 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "proxy-revalidate",
    "immutable",
    "private",
    "public",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Age directives are ``None`` when absent or malformed; the names of
    malformed directives are listed in ``invalid``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class StoredResponse:
    """A cached response and the timing facts needed to judge its freshness.

    Times are seconds since the epoch.  ``date`` and ``expires`` are the
    parsed ``Date`` and ``Expires`` header values; ``age`` is the raw ``Age``
    header value.  A missing ``date`` defaults to ``response_time``.
    """

    cache_control: str | None
    request_time: float
    response_time: float
    date: float | None = None
    expires: float | None = None
    age: str | None = None


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures that led to it."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def _split_directives(header: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if escaped:
            escaped = False
        elif in_quotes and ch == "\\":
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(raw: str | None) -> int | None:
    """Return a non-negative integer of seconds, or ``None`` if malformed."""
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control header value."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value if sep else None)
            if seconds is None:
                invalid.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(
    cc: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both prefer either
    over ``Expires - Date``.  Malformed freshness directives and responses
    without explicit freshness information yield ``0`` (stale).
    """
    if shared:
        if cc.s_maxage is not None:
            return cc.s_maxage
        if "s-maxage" in cc.invalid:
            return 0
    if cc.max_age is not None:
        return cc.max_age
    if "max-age" in cc.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(response: StoredResponse, now: float) -> float:
    """Current age in seconds (RFC 9111 section 4.2.3).

    A malformed ``Age`` header is ignored rather than raised.
    """
    date = response.response_time if response.date is None else response.date
    age_value = _parse_delta_seconds(response.age) or 0
    apparent_age = max(0.0, response.response_time - date)
    response_delay = response.response_time - response.request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response.response_time
    return corrected_initial_age + resident_time


def decide(
    response: StoredResponse,
    now: float,
    *,
    request_cache_control: str | None = None,
    shared: bool = False,
) -> CacheDecision:
    """Decide how a shared or private cache should handle ``response``.

    Rules are applied in order: ``no-store`` (request or response) and
    ``private`` in a shared cache bypass the cache; response ``no-cache``
    forces revalidation; a fresh response is served unless the request
    demands revalidation via ``no-cache`` or an exceeded ``max-age`` (both
    ignored while an ``immutable`` response is fresh); a stale response within
    its ``stale-while-revalidate`` window is served stale unless
    ``must-revalidate`` (or ``proxy-revalidate`` in a shared cache) applies;
    anything else is revalidated.
    """
    cc = parse_cache_control(response.cache_control)
    req = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(
        cc, shared=shared, date=response.date, expires=response.expires
    )
    age = current_age(response, now)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if cc.no_store:
        return result(BYPASS, "response no-store")
    if req.no_store:
        return result(BYPASS, "request no-store")
    if shared and cc.private:
        return result(BYPASS, "private response in shared cache")
    if cc.no_cache:
        return result(REVALIDATE, "response no-cache")

    if age < lifetime:
        if not cc.immutable:
            if req.no_cache:
                return result(REVALIDATE, "request no-cache")
            if req.max_age is not None and age > req.max_age:
                return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")

    if cc.must_revalidate or (shared and cc.proxy_revalidate):
        return result(REVALIDATE, "stale and must revalidate")
    swr = cc.stale_while_revalidate
    if swr is not None and age < lifetime + swr and not req.no_cache:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
