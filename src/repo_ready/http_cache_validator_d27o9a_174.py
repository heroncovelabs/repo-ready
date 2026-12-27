"""RFC 9111 Cache-Control directive parsing and cache decision engine.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record (directive names are matched
case-insensitively).  :func:`decide` takes a request directive set, a response
directive set and the timing facts of a stored response and returns a
:class:`CacheDecision` whose ``action`` is one of :data:`ACTIONS`:

- ``bypass``: the response must not be stored or reused (``no-store`` on
  either side, or ``private`` in a shared cache);
- ``revalidate``: also chosen for ``no-cache`` on either side;
- ``store_fresh``: the response is fresh and may be served from cache;
- ``revalidate``: the stored response is stale and must be validated with the
  origin before use;
- ``serve_stale``: the response is stale but within ``stale-while-revalidate``
  so it may be served while a background revalidation runs.

Freshness follows RFC 9111 section 4.2.1: ``s-maxage`` overrides ``max-age``
for shared caches only, and ``private`` responses are not stored by shared
caches.  Malformed delta-seconds values (negative, non-integer, empty, or
repeated with different values) are ignored rather than raising.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "parse_delta_seconds",
    "freshness_lifetime",
    "current_age",
    "decide",
]

#: Possible cache actions, in documentation order.
BYPASS = "bypass"
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
ACTIONS: tuple[str, ...] = (BYPASS, STORE_FRESH, REVALIDATE, SERVE_STALE)

_DELTA_RE = re.compile(r"[0-9]+")
_TOKEN_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")

#: Delta-seconds directives that carry a number.
_NUMERIC = ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error")
#: Boolean directives.
_FLAGS = ("no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate",
          "proxy-revalidate", "must-understand", "private", "public", "immutable")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Numeric fields are ``None`` when absent or malformed.  ``flags`` holds the
    lower-cased names of boolean directives present.  ``private`` may carry a
    field-name argument; it is recorded only as presence (``private``).
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    flags: frozenset[str] = field(default_factory=frozenset)
    malformed: tuple[str, ...] = ()

    def has(self, flag: str) -> bool:
        """Return ``True`` when the boolean directive ``flag`` is present."""
        return flag.lower() in self.flags


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`.

    ``freshness_lifetime`` and ``current_age`` are in seconds; ``reason`` is a
    short stable identifier describing why ``action`` was chosen.
    """

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str) -> int | None:
    """Return ``value`` as a non-negative integer, or ``None`` if malformed.

    Only ASCII digits are accepted (RFC 9111 section 1.2.1): signs, decimals,
    whitespace inside the value, and empty strings are rejected.
    """
    if not isinstance(value, str):
        raise TypeError(f"delta-seconds must be a string, got {type(value).__name__}")
    if not _DELTA_RE.fullmatch(value):
        return None
    return int(value)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value.

    ``None`` or an empty/whitespace string yields an empty :class:`CacheControl`.
    Unknown directives are ignored.  Malformed numeric directives are recorded in
    ``malformed`` and leave their field ``None``.  A repeated numeric directive
    is malformed unless every occurrence has the same value.  Quoted arguments
    (for example ``private="Set-Cookie"``) are accepted.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"Cache-Control must be a string or None, got {type(header).__name__}")

    numbers: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []

    for raw in header.split(","):
        item = raw.strip()
        if not item:
            continue
        name, has_arg, arg = item.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if has_arg and len(arg) >= 2 and arg[0] == arg[-1] == '"':
            arg = arg[1:-1]
        if not _TOKEN_RE.fullmatch(name):
            malformed.append(item)
            continue
        if name in _NUMERIC:
            number = parse_delta_seconds(arg) if has_arg else None
            if number is None:
                malformed.append(item)
                numbers.setdefault(name, None)
                continue
            if name in numbers and numbers[name] != number:
                malformed.append(item)
                numbers[name] = None
                continue
            numbers[name] = number
        elif name in _FLAGS:
            flags.add(name)
        # Unknown directives are ignored (RFC 9111 section 5.2.3).

    def pick(key: str) -> int | None:
        return numbers.get(key)

    return CacheControl(
        max_age=pick("max-age"),
        s_maxage=pick("s-maxage"),
        stale_while_revalidate=pick("stale-while-revalidate"),
        stale_if_error=pick("stale-if-error"),
        flags=frozenset(flags),
        malformed=tuple(malformed),
    )


def _check_seconds(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` takes precedence over ``max-age`` for shared caches only.
    With neither directive the lifetime is ``0`` (no heuristic freshness is
    modelled here).
    """
    if not isinstance(response, CacheControl):
        raise TypeError("response must be a CacheControl")
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    age_header: str | None,
    date: int,
    request_time: int,
    response_time: int,
    now: int,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``date`` is the response ``Date`` header as epoch seconds; ``request_time``
    and ``response_time`` are when the request was sent and the response
    received; ``now`` is the current time.  ``age_header`` is the raw ``Age``
    value: a malformed (negative, non-integer or empty) value is ignored and
    counts as ``0``.  Requires ``request_time <= response_time <= now``.
    """
    date = _check_seconds("date", date)
    request_time = _check_seconds("request_time", request_time)
    response_time = _check_seconds("response_time", response_time)
    now = _check_seconds("now", now)
    if not request_time <= response_time <= now:
        raise ValueError("require request_time <= response_time <= now")
    age_value = 0
    if age_header is not None:
        if not isinstance(age_header, str):
            raise TypeError(f"Age must be a string or None, got {type(age_header).__name__}")
        parsed = parse_delta_seconds(age_header.strip())
        age_value = parsed if parsed is not None else 0
    apparent_age = max(0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Choose a cache action for a stored response.

    Precedence, first match wins:

    1. ``no-store`` on the request or the response: ``bypass``.
    2. ``private`` response in a shared cache: ``bypass``.
    3. ``no-cache`` on the request or response: ``revalidate``.
    4. Fresh (``age`` below lifetime, and within the request ``max-age``):
       ``store_fresh``.
    5. Stale but within ``stale-while-revalidate`` and not ``must-revalidate``:
       ``serve_stale``.
    6. Otherwise: ``revalidate``.

    ``age`` is the current age in seconds (see :func:`current_age`).
    """
    if not isinstance(request, CacheControl) or not isinstance(response, CacheControl):
        raise TypeError("request and response must be CacheControl instances")
    age = _check_seconds("age", age)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.has("no-store") or response.has("no-store"):
        return result(BYPASS, "no-store")
    if shared and response.has("private"):
        return result(BYPASS, "private")
    if request.has("no-cache") or response.has("no-cache"):
        return result(REVALIDATE, "no-cache")

    request_limit = request.max_age
    within_request_limit = request_limit is None or age <= request_limit
    if age < lifetime and within_request_limit:
        return result(STORE_FRESH, "fresh")

    stale_for = age - lifetime
    swr = response.stale_while_revalidate
    if swr is not None and stale_for <= swr and not response.has("must-revalidate"):
        return result(SERVE_STALE, "stale-while-revalidate")
    if not within_request_limit and age < lifetime:
        return result(REVALIDATE, "request-max-age")
    return result(REVALIDATE, "stale")
