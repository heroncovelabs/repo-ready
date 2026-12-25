"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` field value (or several field lines) into a
:class:`CacheControl`.  Directive names are matched case-insensitively, and
the recognised directives are ``max-age``, ``s-maxage``, ``no-cache``,
``no-store``, ``stale-while-revalidate``, ``immutable``, ``private`` and
``public``; anything else is ignored, as RFC 9111 section 5.2.3 requires.

The age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
take delta-seconds: a non-negative integer, optionally quoted.  A negative,
fractional, non-numeric or missing value, or a directive repeated with a
different value, is malformed: the directive's value stays ``None`` and its
name is listed in :attr:`CacheControl.malformed`.  Parsing never raises.

:func:`freshness_lifetime` and :func:`current_age` follow sections 4.2.1 and
4.2.3.  :func:`decide_cache_action` combines them into one of four
deterministic actions, checked in this order:

``bypass``
    ``no-store`` appears in the request or the response, or a shared cache
    sees a ``private`` response.  The response must not be stored or served
    from cache.
``revalidate``
    The response (or, unless the response is fresh and ``immutable``, the
    request) carries ``no-cache``; the request's ``max-age`` is below the
    current age of a mutable response; or the response is stale beyond any
    ``stale-while-revalidate`` window.  A malformed response ``max-age``
    (or ``s-maxage`` in a shared cache) makes the response stale.
``store_fresh``
    The response is fresh and may be stored and served as is.
``serve_stale``
    The response is stale, but within its ``stale-while-revalidate`` window:
    serve it now and revalidate in the background.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

DELTA_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped here.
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
    """What a cache should do with a stored response, and why."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed.

    Surrounding whitespace and one pair of double quotes are tolerated;
    values beyond :data:`MAX_DELTA_SECONDS` are capped to it.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    quoted = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value, or several field lines, safely."""
    if header is None:
        return CacheControl()
    lines = [header] if isinstance(header, str) else list(header)
    values: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for line in lines:
        for directive in _split_directives(line):
            name, has_value, raw = directive.partition("=")
            name = name.strip().lower()
            if name in FLAG_DIRECTIVES:
                flags.add(name)
            elif name in DELTA_SECONDS_DIRECTIVES:
                seconds = parse_delta_seconds(raw) if has_value else None
                if name in values and values[name] != seconds:
                    seconds = None
                values[name] = seconds
                if seconds is None and name not in malformed:
                    malformed.append(name)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``.  Without a usable
    directive -- absent or malformed -- the lifetime is 0, so the response is
    stale and must be revalidated.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: str | None = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  ``date_value`` is the parsed ``Date``
    header (defaulting to ``response_time``) and ``age_value`` the raw ``Age``
    header, which is ignored when malformed.
    """
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (parse_delta_seconds(age_value) or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide what a shared or private cache does with a stored response."""
    if not isinstance(request, CacheControl):
        request = parse_cache_control(request)
    if not isinstance(response, CacheControl):
        response = parse_cache_control(response)
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(0, age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store:
        return decision("bypass", "response has no-store")
    if request.no_store:
        return decision("bypass", "request has no-store")
    if shared and response.private:
        return decision("bypass", "shared cache cannot store a private response")
    if response.no_cache:
        return decision("revalidate", "response has no-cache")

    fresh = age < lifetime
    if not (fresh and response.immutable):
        if request.no_cache:
            return decision("revalidate", "request has no-cache")
        if request.max_age is not None and age > request.max_age:
            return decision("revalidate", "response is older than request max-age")
    if fresh:
        return decision("store_fresh", "response is fresh")

    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return decision("serve_stale", "response is within stale-while-revalidate")
    return decision("revalidate", "response is stale")
