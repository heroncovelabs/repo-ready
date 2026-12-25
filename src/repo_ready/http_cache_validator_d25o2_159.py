"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861
(``stale-while-revalidate``).  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` header -- a string, an iterable of field lines, or
``None`` -- into a :class:`CacheControl`.  Directive names are matched
case-insensitively, commas inside quoted arguments (``private="a, b"``) do
not split directives, and quoted delta-seconds (``max-age="60"``) are
accepted as RFC 9111 section 5.2 recommends.

The delta-seconds directives are ``max-age``, ``s-maxage`` and
``stale-while-revalidate``.  An argument that is missing, negative or not an
integer (``max-age=-1``, ``max-age=1.5``, ``max-age=abc``) leaves the value
``None`` and records the directive name in :attr:`CacheControl.malformed`;
nothing raises.  Values above 2**31 are clamped to 2**31 (RFC 9111 section
1.2.2).  A malformed freshness directive makes the response stale (RFC 9111
section 4.2.1), so the cache revalidates instead of trusting it.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3; times are numbers of seconds (for example Unix
timestamps).  :func:`decide_cache_action` combines them into one of four
actions:

``bypass``
    ``no-store`` on the request or response, or ``private`` on a response
    seen by a shared cache: the response must not be stored or served from
    cache.  ``no-store`` takes precedence over every other directive.
``revalidate``
    ``no-cache`` on the request or response, a stale response, or a fresh
    response older than the request's ``max-age``.
``store_fresh``
    The response is fresh and may be stored and served without contacting
    the origin.  A fresh ``immutable`` response ignores the request's
    ``max-age`` limit (RFC 8246), but not its ``no-cache``.
``serve_stale``
    The response is stale but still inside its ``stale-while-revalidate``
    window: serve it now and revalidate in the background.

Shared caches use ``s-maxage`` in place of ``max-age``; private caches ignore
``s-maxage`` and may store ``private`` responses.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")
DELTA_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
BOOLEAN_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
MAX_DELTA_SECONDS = 2**31


@dataclasses.dataclass(frozen=True)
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
    malformed: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    """The outcome of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
    for char in header:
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


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if invalid."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not (value.isascii() and value.isdigit()):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header; multiple field lines are combined."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)
    seconds: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for directive in _split_directives(header):
        name, has_value, value = directive.partition("=")
        name = name.strip().lower()
        if name in DELTA_SECONDS_DIRECTIVES:
            parsed = _parse_delta_seconds(value.strip() if has_value else None)
            if parsed is None:
                if name not in malformed:
                    malformed.append(name)
            else:
                seconds.setdefault(name, parsed)
        elif name in BOOLEAN_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=None if "max-age" in malformed else seconds.get("max-age"),
        s_maxage=None if "s-maxage" in malformed else seconds.get("s-maxage"),
        stale_while_revalidate=(
            None
            if "stale-while-revalidate" in malformed
            else seconds.get("stale-while-revalidate")
        ),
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
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    ``s-maxage`` wins in a shared cache, then ``max-age``, then
    ``Expires - Date``.  A malformed directive that would have applied yields
    0, as does a response with no explicit lifetime (no heuristics are used).
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | None = None,
) -> float:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    ``age`` is the raw ``Age`` header; an invalid value is ignored.  A missing
    ``date`` is taken to be ``response_time``.
    """
    age_value = _parse_delta_seconds(age.strip()) if age is not None else None
    apparent_age = max(0, response_time - (response_time if date is None else date))
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: float,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache handles ``response`` of current ``age`` seconds."""
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision("bypass", "no-store forbids storing the response")
    if shared and response.private:
        return decision("bypass", "shared cache must not store a private response")
    if response.no_cache or request.no_cache:
        return decision("revalidate", "no-cache requires validation before use")
    if age < lifetime:
        if (
            request.max_age is not None
            and age > request.max_age
            and not response.immutable
        ):
            return decision("revalidate", "response is older than request max-age")
        return decision("store_fresh", "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision("serve_stale", "stale within stale-while-revalidate window")
    return decision("revalidate", "response is stale")
