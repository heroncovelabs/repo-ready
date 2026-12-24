"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The module parses request and response ``Cache-Control`` header values into a
:class:`CacheControl` record, computes the freshness lifetime (RFC 9111
§4.2.1) and current age (§4.2.3) of a stored response, and maps the result to
one of four deterministic cache actions:

``store_fresh``
    The response may be stored and served without contacting the origin.
``revalidate``
    The response must be validated with the origin before it is used.
``serve_stale``
    The response is stale but may be served while it is revalidated in the
    background (RFC 5861 ``stale-while-revalidate``).
``bypass``
    The cache must not store or serve the response.

Malformed directive values (negative, fractional or non-numeric
delta-seconds) never raise: they are recorded in
:attr:`CacheControl.malformed` and the affected value is treated as absent.
A response whose freshness directive is malformed is considered stale, as
RFC 9111 §4.2.1 recommends for invalid freshness information.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 §1.2.2: delta-seconds too large to represent are capped at 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"}
)
_FRESHNESS_DIRECTIVES = frozenset({"max-age", "s-maxage"})


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; durations are delta-seconds."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    no_cache_fields: tuple[str, ...] = ()
    private_fields: tuple[str, ...] = ()
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` with the figures it was based on."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _split_directives(header: str) -> list[str]:
    """Split a header value on commas that are not inside quoted strings."""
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
    return [part.strip() for part in parts if part.strip()]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Return non-negative integer seconds, or ``None`` if ``value`` is invalid."""
    if value is None:
        return None
    value = _unquote(value.strip())
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _field_names(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    names = (name.strip().lower() for name in _unquote(value).split(","))
    return tuple(name for name in names if name)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value case-insensitively.

    Unknown directives are ignored. When a directive repeats, the first
    occurrence wins (RFC 9111 §4.2.1). Invalid delta-seconds values are listed
    in ``malformed`` and left unset.
    """
    if not header:
        return CacheControl()
    seen: set[str] = set()
    deltas: dict[str, int] = {}
    flags: dict[str, bool] = {}
    fields: dict[str, tuple[str, ...]] = {}
    malformed: list[str] = []
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if sep else None
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None:
                malformed.append(name)
            else:
                deltas[name] = seconds
        elif name in ("no-cache", "private"):
            flags[name] = True
            fields[name] = _field_names(value)
        elif name in ("no-store", "immutable", "public", "must-revalidate", "proxy-revalidate"):
            flags[name] = True
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        max_stale=deltas.get("max-stale"),
        min_fresh=deltas.get("min-fresh"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        immutable=flags.get("immutable", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        must_revalidate=flags.get("must-revalidate", False),
        proxy_revalidate=flags.get("proxy-revalidate", False),
        no_cache_fields=fields.get("no-cache", ()),
        private_fields=fields.get("private", ()),
        malformed=tuple(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 §4.2.1).

    ``s-maxage`` overrides ``max-age`` for shared caches only; ``Expires``
    minus ``Date`` (epoch seconds) is the fallback. A malformed freshness
    directive, or no freshness information at all, yields ``0`` (stale).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.malformed:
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
    age: str | int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 §4.2.3).

    ``age`` is the raw ``Age`` header value; an invalid value is ignored.
    Times are epoch seconds; a missing ``Date`` is taken as ``response_time``.
    """
    age_value = parse_delta_seconds(str(age)) if age is not None else None
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    *,
    shared: bool,
    age_seconds: int,
    request_header: str | None = None,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose a cache action for a stored response that is ``age_seconds`` old.

    Precedence: ``no-store`` (request or response) and unqualified ``private``
    in a shared cache bypass the cache; unqualified response ``no-cache``
    forces revalidation; a fresh response is served unless the request asks
    for revalidation (``immutable`` responses ignore request ``no-cache``
    while fresh, per RFC 8246); a stale response may be served within its
    ``stale-while-revalidate`` window unless revalidation is mandatory.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    age_seconds = max(0, age_seconds)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age_seconds)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private and not response.private_fields:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache and not response.no_cache_fields:
        return result(REVALIDATE, "response no-cache")

    if age_seconds < lifetime:
        if request.no_cache and not response.immutable:
            return result(REVALIDATE, "request no-cache")
        if request.max_age is not None and age_seconds > request.max_age:
            return result(REVALIDATE, "request max-age exceeded")
        if request.min_fresh is not None and lifetime - age_seconds < request.min_fresh:
            return result(REVALIDATE, "request min-fresh not met")
        return result(STORE_FRESH, "fresh")

    # RFC 9111 §5.2.2.10: s-maxage implies proxy-revalidate for shared caches.
    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate
    if (
        not must_revalidate
        and not request.no_cache
        and window is not None
        and age_seconds - lifetime <= window
    ):
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
