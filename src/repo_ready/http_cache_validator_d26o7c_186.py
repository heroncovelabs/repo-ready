"""RFC 9111 Cache-Control directive parser and freshness/revalidation engine.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record (directive names are matched
case-insensitively).  :func:`decide` combines request and response directives
with the response ``Age``/``Date``/``Expires`` information and the cache
type (shared or private) and returns a :class:`CacheDecision` whose ``action``
is one of :data:`ACTIONS`:

- ``"store_fresh"``: the response may be stored and served while fresh;
- ``"revalidate"``: a stored response must be validated before reuse;
- ``"serve_stale"``: a stale response may be served while it is being
  revalidated in the background (``stale-while-revalidate``);
- ``"bypass"``: the response must not be stored or reused at all.

Malformed or negative delta-seconds values are ignored (treated as absent)
rather than raising, so a broken header never crashes the engine.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "decide",
    "freshness_lifetime",
    "current_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_RE = re.compile(r"[0-9]+")
_ITEM_RE = re.compile(r'(?:[^,"]|"[^"]*")+')
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate",
     "proxy-revalidate", "must-understand", "private", "public", "immutable"}
)
_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "max-stale", "min-fresh", "stale-while-revalidate", "stale-if-error"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds fields are ``int`` when present and valid, otherwise ``None``.
    ``private_fields`` holds the field names of ``private="..."`` (empty tuple
    when the qualified form is absent, which means the whole response is private).
    """

    max_age: int | None = None
    s_maxage: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    private_fields: tuple[str, ...] = ()
    unknown: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`.

    ``freshness_lifetime`` and ``current_age`` are in seconds.  ``reason`` is a
    short machine-readable tag explaining the action.
    """

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[tuple[str, str | None]]:
    items: list[tuple[str, str | None]] = []
    # Split on commas outside double quotes so that private="a, b" stays whole.
    for raw in _ITEM_RE.findall(header):
        part = raw.strip()
        if not part:
            continue
        if "=" in part:
            name, _, value = part.partition("=")
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            items.append((name.strip().lower(), value))
        else:
            items.append((part.lower(), None))
    return items


def _delta(value: str | None) -> int | None:
    # RFC 9111 delta-seconds is 1*DIGIT; signs, decimals and blanks are invalid.
    if value is None or not _DELTA_RE.fullmatch(value):
        return None
    return int(value)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value.

    ``None`` or an empty string yields a record with every directive absent.
    Non-string input raises :class:`TypeError`.  Malformed delta-seconds
    (negative, non-integer, empty) are ignored; duplicate directives keep the
    first valid occurrence.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    values: dict[str, int | None] = {}
    flags: set[str] = set()
    private_fields: tuple[str, ...] = ()
    unknown: list[str] = []
    for name, value in _split_directives(header):
        if name in _DELTA_DIRECTIVES:
            if name not in values:
                number = _delta(value)
                if number is not None:
                    values[name] = number
        elif name == "private" and value is not None:
            flags.add("private")
            if not private_fields:
                private_fields = tuple(f.strip().lower() for f in value.split(",") if f.strip())
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name not in unknown:
            unknown.append(name)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        max_stale=values.get("max-stale"),
        min_fresh=values.get("min-fresh"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        stale_if_error=values.get("stale-if-error"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        no_transform="no-transform" in flags,
        only_if_cached="only-if-cached" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        private_fields=private_fields,
        unknown=tuple(unknown),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires_delta: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache uses
    ``max-age`` only.  ``expires_delta`` is ``Expires - Date`` in seconds and
    is used when no max-age applies.  A negative ``expires_delta`` means the
    response is already expired and yields 0.  Nothing known gives 0.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if expires_delta is not None and (isinstance(expires_delta, bool) or not isinstance(expires_delta, int)):
        raise TypeError("expires_delta must be an int or None")
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_delta is not None:
        return max(0, expires_delta)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    All times are integer seconds on one clock.  ``date`` is the response
    ``Date`` value (``None`` if absent, then treated as ``response_time``).
    ``age_header`` is the raw ``Age`` field; a malformed value (negative,
    non-integer, empty) is ignored.  Negative inputs for times raise
    :class:`ValueError`, since they indicate a broken clock or call site.
    """
    for label, value in (("request_time", request_time), ("response_time", response_time), ("now", now)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label} must be an int")
        if value < 0:
            raise ValueError(f"{label} must not be negative")
    if date is not None and (isinstance(date, bool) or not isinstance(date, int)):
        raise TypeError("date must be an int or None")
    if date is None:
        date = response_time
    apparent_age = max(0, response_time - date)
    response_delay = max(0, response_time - request_time)
    age_value = _delta(age_header.strip() if isinstance(age_header, str) else None) or 0
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    expires_delta: int | None = None,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Decide what a cache should do with a response (RFC 9111 sections 3-4).

    ``response`` and ``request`` are parsed :class:`CacheControl` records;
    ``age`` is the current age in seconds (see :func:`current_age`).
    ``shared`` selects shared-cache rules.  Precedence:

    1. ``no-store`` on either side -> ``bypass``;
    2. ``private`` response in a shared cache -> ``bypass``;
    3. ``no-cache`` on either side -> ``revalidate``;
    4. request ``max-age`` exceeded -> ``revalidate``;
    5. fresh (``age`` below the lifetime) -> ``store_fresh``;
    6. stale within ``stale-while-revalidate`` -> ``serve_stale``, unless the
       response has ``must-revalidate`` (or ``proxy-revalidate`` when shared);
    7. otherwise -> ``revalidate``.

    Negative ``age`` raises :class:`ValueError`.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if request is not None and not isinstance(request, CacheControl):
        raise TypeError(f"request must be a CacheControl or None, got {type(request).__name__}")
    if isinstance(age, bool) or not isinstance(age, int):
        raise TypeError("age must be an int")
    if age < 0:
        raise ValueError("age must not be negative")
    lifetime = freshness_lifetime(response, shared=shared, expires_delta=expires_delta)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or (request is not None and request.no_store):
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private-in-shared-cache")
    if response.no_cache:
        return result(REVALIDATE, "response-no-cache")
    if request is not None and request.no_cache:
        return result(REVALIDATE, "request-no-cache")
    if request is not None and request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "request-max-age-exceeded")
    if age < lifetime:
        return result(STORE_FRESH, "fresh")
    must_stop = response.must_revalidate or (shared and response.proxy_revalidate)
    swr = response.stale_while_revalidate
    if swr is not None and not must_stop and age - lifetime <= swr:
        return result(SERVE_STALE, "stale-while-revalidate")
    return result(REVALIDATE, "stale")
