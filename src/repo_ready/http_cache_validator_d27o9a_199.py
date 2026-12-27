"""RFC 9111 Cache-Control parsing and cache freshness decisions.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record (directive names are matched
case-insensitively).  :func:`decide` combines request and response directives
with the response timing data and returns a :class:`CacheDecision` whose
``action`` is one of :data:`ACTIONS`:

- ``store_fresh``: the response may be stored and served as fresh;
- ``revalidate``: the stored response must be revalidated before use;
- ``serve_stale``: the stale response may be served while it is revalidated
  in the background (``stale-while-revalidate``);
- ``bypass``: the response must not be stored or served from cache.

Malformed delta-seconds values (negative, non-integer, empty or quoted junk)
for ``max-age``, ``s-maxage`` and ``stale-while-revalidate`` are ignored
rather than raising, and recorded in :attr:`CacheControl.malformed`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "freshness_lifetime",
    "current_age",
    "decide",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate", "proxy-revalidate", "immutable", "private", "public", "must-understand"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``flags`` holds lower-cased boolean directive names; ``deltas`` maps the
    delta-seconds directives to valid non-negative integers; ``malformed``
    lists the names of delta-seconds directives whose value was rejected.
    """

    flags: frozenset[str] = frozenset()
    deltas: dict[str, int] = field(default_factory=dict)
    malformed: tuple[str, ...] = ()

    def has(self, name: str) -> bool:
        """Return ``True`` when the boolean directive ``name`` is present."""
        return name.lower() in self.flags

    def delta(self, name: str) -> int | None:
        """Return the valid delta-seconds value for ``name`` or ``None``."""
        return self.deltas.get(name.lower())


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`.

    ``freshness_lifetime`` and ``current_age`` are in seconds; ``fresh`` tells
    whether the stored response is within its freshness lifetime.
    """

    action: str
    fresh: bool
    freshness_lifetime: int
    current_age: int
    reason: str


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def _parse_delta(value: str) -> int | None:
    text = _unquote(value.strip())
    if not text or not text.isdigit() or not text.isascii():
        return None
    return int(text)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value.

    ``None`` or an empty string yields no directives.  Unknown directives are
    ignored.  Empty list elements (for example ``"max-age=5,,no-cache"``) are
    skipped.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    flags: set[str] = set()
    deltas: dict[str, int] = {}
    malformed: list[str] = []
    for element in header.split(","):
        element = element.strip()
        if not element:
            continue
        name, has_value, value = element.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            if not has_value:
                malformed.append(name)
                continue
            number = _parse_delta(value)
            if number is None:
                malformed.append(name)
            elif name not in deltas:
                deltas[name] = number
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(frozenset(flags), deltas, tuple(malformed))


def freshness_lifetime(response: CacheControl, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without a usable directive the lifetime is ``0``.
    """
    if shared and response.delta("s-maxage") is not None:
        return response.delta("s-maxage")  # type: ignore[return-value]
    return response.delta("max-age") or 0


def current_age(
    *,
    age_header: int | None,
    date_time: int,
    response_time: int,
    request_time: int,
    now: int,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3, simplified).

    ``date_time`` is the origin Date, ``response_time``/``request_time`` the
    times the response was received and the request was sent.  Negative
    apparent ages are clamped to zero; a negative ``age_header`` is ignored.
    """
    for name, value in (
        ("date_time", date_time),
        ("response_time", response_time),
        ("request_time", request_time),
        ("now", now),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if response_time < request_time:
        raise ValueError("response_time must not be before request_time")
    if now < response_time:
        raise ValueError("now must not be before response_time")
    apparent_age = max(0, response_time - date_time)
    corrected_age = age_header if isinstance(age_header, int) and not isinstance(age_header, bool) and age_header >= 0 else 0
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, corrected_age + response_delay)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    *,
    request: CacheControl,
    response: CacheControl,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Decide what a cache should do with a response.

    ``age`` is the current age (see :func:`current_age`).  The decision is:

    1. ``no-store`` on the request or the response always yields ``bypass``.
    2. ``no-cache`` on the request or response forces ``revalidate``.
    3. A response that is fresh (age below the lifetime) yields ``store_fresh``.
    4. A stale response within its ``stale-while-revalidate`` window yields
       ``serve_stale``.
    5. Otherwise the response must be ``revalidate``d.
    """
    if not isinstance(age, int) or isinstance(age, bool):
        raise TypeError(f"age must be an int, got {type(age).__name__}")
    if age < 0:
        raise ValueError("age must not be negative")
    lifetime = freshness_lifetime(response, shared)
    if request.has("no-store") or response.has("no-store"):
        return CacheDecision(BYPASS, False, lifetime, age, "no-store")
    if shared and response.has("private"):
        return CacheDecision(BYPASS, False, lifetime, age, "private response in shared cache")
    if request.has("no-cache") or response.has("no-cache"):
        return CacheDecision(REVALIDATE, False, lifetime, age, "no-cache")
    fresh = age < lifetime
    if fresh:
        return CacheDecision(STORE_FRESH, True, lifetime, age, "fresh")
    swr = response.delta("stale-while-revalidate") or 0
    if swr and age - lifetime < swr:
        return CacheDecision(SERVE_STALE, False, lifetime, age, "stale-while-revalidate window")
    return CacheDecision(REVALIDATE, False, lifetime, age, "stale")
