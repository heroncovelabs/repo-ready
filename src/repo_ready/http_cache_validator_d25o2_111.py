"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a Cache-Control
header value into a :class:`CacheControl` record.  :func:`decide` combines a
request directive set, a response directive set and the timing facts of a
stored response into a :class:`CacheDecision` whose ``action`` is one of
:data:`ACTIONS`:

- ``store_fresh``: the response may be stored and served as fresh;
- ``revalidate``: the stored response must be revalidated before use;
- ``serve_stale``: the stale response may be served while it is revalidated
  in the background (``stale-while-revalidate``);
- ``bypass``: the response must not be stored or served from cache.

Malformed directives (negative, non-integer or duplicated delta-seconds) are
ignored and recorded in ``CacheControl.warnings``; they never raise.
Only programmer errors (wrong argument types, negative clock values) raise.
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
    "freshness_lifetime",
    "current_age",
    "decide",
]

#: Possible cache actions, in no particular order.
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_RE = re.compile(r"[0-9]+")
_TOKEN_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate",
                              "proxy-revalidate", "must-understand", "private", "public", "immutable"})


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Directive names are lower-cased.  Delta-seconds values are ``int`` or
    ``None`` when absent or malformed.  ``private`` and ``no-cache`` may carry
    field-name arguments; those are kept in ``private_fields``/``no_cache_fields``
    and the flags are still set.  ``warnings`` lists malformed directives.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    no_cache_fields: tuple[str, ...] = ()
    private_fields: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`.

    ``freshness_lifetime`` and ``current_age`` are whole seconds.  ``reason``
    is a short fixed phrase describing why ``action`` was chosen.
    """

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _delta(value: str) -> int | None:
    """Return a delta-seconds value, or ``None`` if it is not a plain non-negative integer."""
    value = value.strip().strip('"')
    if not _DELTA_RE.fullmatch(value):
        return None
    return int(value)


def _split_fields(value: str) -> tuple[str, ...]:
    names = []
    for part in value.split(","):
        name = part.strip().strip('"').strip().lower()
        if name:
            names.append(name)
    return tuple(names)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value.

    ``None`` and empty strings yield an all-default :class:`CacheControl`.
    Directive names are matched case-insensitively.  A delta-seconds directive
    that is negative, non-integer, or repeated with a different value is
    ignored and reported in ``warnings``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a string or None, got {type(header).__name__}")
    values: dict[str, int | None] = {}
    flags: set[str] = set()
    fields: dict[str, tuple[str, ...]] = {}
    warnings: list[str] = []
    # Split on commas outside double quotes so quoted field lists stay intact.
    for raw in re.split(r',(?=(?:[^"]*"[^"]*")*[^"]*$)', header):
        item = raw.strip()
        if not item:
            continue
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if not _TOKEN_RE.fullmatch(name):
            warnings.append(f"malformed directive: {item!r}")
            continue
        if name in _DELTA_DIRECTIVES:
            if not sep:
                warnings.append(f"{name} has no value")
                continue
            number = _delta(arg)
            if number is None:
                warnings.append(f"{name} is not a non-negative integer: {arg!r}")
                continue
            if name in values and values[name] != number:
                warnings.append(f"{name} repeated with conflicting values")
                values[name] = None
                continue
            values.setdefault(name, number)
        elif name in ("no-cache", "private") and sep:
            fields[name] = fields.get(name, ()) + _split_fields(arg)
            flags.add(name)
        elif name in _FLAG_DIRECTIVES:
            if sep:
                # A flag directive carrying a value is malformed: ignore it.
                warnings.append(f"{name} takes no value")
                continue
            flags.add(name)
        else:
            warnings.append(f"unknown directive: {name}")
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        stale_if_error=values.get("stale-if-error"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        no_transform="no-transform" in flags,
        only_if_cached="only-if-cached" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        no_cache_fields=fields.get("no-cache", ()),
        private_fields=fields.get("private", ()),
        warnings=tuple(warnings),
    )


def _non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache uses ``s-maxage`` in preference to ``max-age``; a private
    cache ignores ``s-maxage``.  With neither directive the lifetime is ``0``
    (heuristic freshness is not applied).
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_value: int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``date`` is the origin ``Date`` as epoch seconds, ``age_value`` the parsed
    ``Age`` header (``None`` when absent or malformed; malformed values must be
    dropped by the caller).  Times are epoch seconds; ``now >= response_time``
    and ``response_time >= request_time`` are required.
    """
    _non_negative_int("request_time", request_time)
    _non_negative_int("response_time", response_time)
    _non_negative_int("now", now)
    if response_time < request_time:
        raise ValueError("response_time must not be before request_time")
    if now < response_time:
        raise ValueError("now must not be before response_time")
    apparent_age = 0
    if date is not None:
        _non_negative_int("date", date)
        apparent_age = max(0, response_time - date)
    corrected_age_value = 0
    if age_value is not None:
        _non_negative_int("age_value", age_value)
        corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    current_age: int,
) -> CacheDecision:
    """Choose a cache action for a stored response (RFC 9111 sections 3 and 4).

    Precedence: ``no-store`` on either side bypasses the cache; a ``private``
    response bypasses a shared cache; ``no-cache`` on either side forces
    revalidation.  Otherwise the response is fresh when its current age is below
    the freshness lifetime and below the request ``max-age``.  A stale response
    may be served only within ``stale-while-revalidate`` and never when the
    response says ``must-revalidate``/``proxy-revalidate`` (shared cache).
    """
    if not isinstance(request, CacheControl) or not isinstance(response, CacheControl):
        raise TypeError("request and response must be CacheControl instances")
    if not isinstance(shared, bool):
        raise TypeError("shared must be a bool")
    _non_negative_int("current_age", current_age)
    lifetime = freshness_lifetime(response, shared=shared)
    if request.no_store or response.no_store:
        return CacheDecision(BYPASS, lifetime, current_age, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, lifetime, current_age, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return CacheDecision(REVALIDATE, lifetime, current_age, "no-cache")
    limit = lifetime
    if request.max_age is not None:
        limit = min(limit, request.max_age)
    if current_age < limit:
        return CacheDecision(STORE_FRESH, lifetime, current_age, "fresh")
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    swr = response.stale_while_revalidate
    overdue = current_age - limit
    if swr is not None and not must_revalidate and overdue <= swr:
        return CacheDecision(SERVE_STALE, lifetime, current_age, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, lifetime, current_age, "stale")
