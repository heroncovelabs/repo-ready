"""Parse ``Cache-Control`` headers and decide how an HTTP cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header -- a string, or several header lines -- into a :class:`CacheControl`.
Directive names are case-insensitive, values may be tokens or quoted strings,
and commas inside quoted strings do not split directives.  When a directive
appears more than once the first occurrence wins (RFC 9111 §4.2.1).  Unknown
extension directives are ignored (§5.2.3).  The field-name arguments of
qualified ``no-cache`` and ``private`` are not interpreted: the directive is
treated as if unqualified, which is the more conservative reading.

The delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers (§1.2.2); values
above 2**31 are clamped to 2**31.  A missing, negative, fractional or
otherwise non-numeric value never raises: the directive is dropped and its
name recorded in :attr:`CacheControl.invalid`.  An invalid ``max-age`` (or,
for a shared cache, ``s-maxage``) makes the response stale, as RFC 9111
§4.2.1 encourages for invalid freshness information.

:func:`freshness_lifetime` and :func:`current_age` implement §4.2.1 and
§4.2.3.  :func:`decide_cache_action` combines them into one
:class:`CacheAction`, checked in this order:

``bypass``
    The request or response carries ``no-store``, or a shared cache sees a
    ``private`` response.  ``no-store`` takes precedence over every other
    directive.
``revalidate``
    The response carries ``no-cache``.
``store_fresh``
    The response is fresh and the request accepts it.  A request
    ``no-cache``, or a request ``max-age`` lower than the response's age,
    forces revalidation -- unless the response is ``immutable``, which
    suppresses revalidation while it is fresh.
``serve_stale``
    The response is stale but still within its ``stale-while-revalidate``
    window, the request does not demand a fresher response, and neither
    ``must-revalidate`` nor (for a shared cache) ``proxy-revalidate``
    forbids serving it stale.  The cache serves it and revalidates in the
    background.
``revalidate``
    Every other case.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_QUOTED_PAIR_RE = re.compile(r"\\(.)")
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "private", "public", "immutable", "must-revalidate", "proxy-revalidate"}
)


class CacheAction(str, Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is not a non-negative integer."""
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header, given as one string or as several header lines."""
    if header is None:
        return CacheControl()
    text = header if isinstance(header, str) else ",".join(header)
    seen: set[str] = set()
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for item in _split_directives(text):
        name, sep, raw_value = item.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value.strip()) if sep else None)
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
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 §4.2.1).

    ``expires`` and ``date`` are the ``Expires`` and ``Date`` header values as
    epoch seconds; they are used only when no ``max-age`` (or, for a shared
    cache, ``s-maxage``) is present.  No heuristic freshness is applied.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
) -> float:
    """Return the response's current age in seconds (RFC 9111 §4.2.3).

    All times are epoch seconds; ``age_value`` is the parsed ``Age`` header.
    """
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide_cache_action(
    response_header: str | Iterable[str] | None,
    request_header: str | Iterable[str] | None = None,
    *,
    age: float = 0,
    shared: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache may use a stored response that is ``age`` seconds old."""
    if age < 0:
        raise ValueError(f"age must be non-negative, got {age}")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def decision(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action=action, freshness_lifetime=lifetime, current_age=age, reason=reason)

    if response.no_store:
        return decision(CacheAction.BYPASS, "response has no-store")
    if request.no_store:
        return decision(CacheAction.BYPASS, "request has no-store")
    if shared and response.private:
        return decision(CacheAction.BYPASS, "shared cache cannot store a private response")
    if response.no_cache:
        return decision(CacheAction.REVALIDATE, "response has no-cache")

    fresh = age < lifetime
    client_wants_fresher = request.no_cache or (request.max_age is not None and age > request.max_age)
    if fresh and (response.immutable or not client_wants_fresher):
        return decision(CacheAction.STORE_FRESH, "response is fresh")
    if fresh:
        return decision(CacheAction.REVALIDATE, "request demands a fresher response")
    if client_wants_fresher:
        return decision(CacheAction.REVALIDATE, "response is stale and request demands a fresher response")
    if response.must_revalidate or (shared and response.proxy_revalidate):
        return decision(CacheAction.REVALIDATE, "response is stale and must be revalidated")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision(CacheAction.SERVE_STALE, "response is within its stale-while-revalidate window")
    return decision(CacheAction.REVALIDATE, "response is stale")


def _split_directives(text: str) -> list[str]:
    """Split a header on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in text:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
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
        return _QUOTED_PAIR_RE.sub(r"\1", value[1:-1])
    return value
