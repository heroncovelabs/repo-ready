"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
field value into a :class:`CacheControl`.  Directive names are matched
case-insensitively; unknown directives are ignored.  The delta-seconds
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must carry
a non-negative integer, optionally quoted; a missing, negative or
non-integer value is never raised as an error -- the directive's value is
left as ``None`` and its name is recorded in :attr:`CacheControl.invalid`.
When a directive repeats, its first occurrence wins (RFC 9111 section 4.2.1).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  :func:`decide_cache_action` combines them into a
:class:`CacheDecision` whose action is one of :data:`ACTIONS`, checked in
this order:

``bypass``
    ``no-store`` on the request or the response, or a ``private`` response
    held by a shared cache.
``revalidate``
    A response ``no-cache``, a malformed freshness directive (an invalid
    lifetime makes the response stale), a request ``no-cache`` or a request
    ``max-age`` the current age exceeds -- unless the response is fresh and
    ``immutable``, which skips request-driven revalidation.
``store_fresh``
    The current age is below the freshness lifetime.
``serve_stale``
    The response is stale by no more than its ``stale-while-revalidate``
    window; serve it while revalidating in the background.
``revalidate``
    Any other stale response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

#: RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` field value."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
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


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative delta-seconds value, or ``None`` when malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` field value."""
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(header or ""):
        name, has_value, value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in invalid:
                continue
            seconds = parse_delta_seconds(value if has_value else None)
            if seconds is None:
                invalid.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # A field-name list (``no-cache="Set-Cookie"``) is treated as the
            # unqualified directive, which is the conservative reading.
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
        invalid=tuple(invalid),
    )


def _has_invalid_lifetime(response: CacheControl, *, shared: bool) -> bool:
    """Whether the directive that would set the lifetime is malformed."""
    if shared and response.s_maxage is not None:
        return False
    if shared and "s-maxage" in response.invalid:
        return True
    return response.max_age is None and "max-age" in response.invalid


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Seconds a response stays fresh; ``s-maxage`` applies to shared caches.

    A response without a usable lifetime directive has a lifetime of zero.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
) -> int:
    """Compute a stored response's current age (RFC 9111 section 4.2.3).

    ``date_value`` is the response ``Date``, ``request_time`` and
    ``response_time`` bracket the request that fetched it, ``now`` is the
    current time (all in seconds since the epoch) and ``age_value`` is the
    response ``Age`` header.
    """
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide_cache_action(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache handles a stored response whose current age is ``age``."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision("bypass", "no-store")
    if shared and response.private:
        return decision("bypass", "private response in a shared cache")
    if response.no_cache:
        return decision("revalidate", "response no-cache")
    if _has_invalid_lifetime(response, shared=shared):
        return decision("revalidate", "malformed freshness directive")

    fresh = age < lifetime
    if not (fresh and response.immutable):
        if request.no_cache:
            return decision("revalidate", "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return decision("revalidate", "older than request max-age")
    if fresh:
        return decision("store_fresh", "fresh")

    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return decision("serve_stale", "within stale-while-revalidate")
    return decision("revalidate", "stale")
