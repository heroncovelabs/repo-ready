"""Parse ``Cache-Control`` headers and decide how a cache may use a response.

Pure standard library, following RFC 9111, with ``stale-while-revalidate``
from RFC 5861 and ``immutable`` from RFC 8246.  No clock is read: every time
is supplied by the caller in seconds.

:func:`parse_cache_control` reads request and response headers alike.
Directive names are case-insensitive, values may be tokens or quoted strings,
and the first occurrence of a repeated directive wins.  A delta-seconds value
that is missing, negative or not an integer is never used: its attribute stays
``None`` and the directive name is listed in :attr:`CacheControl.invalid`.
Values above :data:`MAX_DELTA_SECONDS` are capped to it.

:func:`evaluate_cache` returns one of four actions:

``bypass``
    Do not store or reuse: ``no-store`` on either side, or a ``private``
    response in a shared cache.  This takes precedence over everything else.
``store_fresh``
    Store the response and use it without contacting the origin.
``revalidate``
    The response may be stored but must be validated before it is used.
``serve_stale``
    A stale response may be used, because the request's ``max-stale`` or the
    response's ``stale-while-revalidate`` window covers it.

A response whose applicable ``max-age`` or ``s-maxage`` is malformed has a
freshness lifetime of 0, as RFC 9111 section 4.2.1 encourages.  In a shared
cache ``s-maxage`` implies ``proxy-revalidate``, so it forbids serving stale.
No heuristic freshness is applied.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "max-stale": "max_stale",
    "min-fresh": "min_fresh",
}

_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


@dataclass(frozen=True)
class CacheControl:
    """The directives of one request or response ``Cache-Control`` header.

    ``max_stale_any`` is true for a ``max-stale`` without a value, which
    accepts a response of any staleness.  ``invalid`` holds the names of
    directives whose value was rejected, in order of appearance.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    max_stale_any: bool = False
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The outcome of :func:`evaluate_cache`.

    ``action`` is one of :data:`ACTIONS`; ``reason`` says which rule chose it.
    """

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def _split_members(header: str) -> list[str]:
    """Split a header on commas that are not inside a quoted value."""
    members: list[str] = []
    start = index = 0
    while index < len(header):
        char = header[index]
        if char == '"' and header[start:index].rstrip().endswith("="):
            end = index + 1
            while end < len(header) and header[end] != '"':
                end += 2 if header[end] == "\\" else 1
            # An unterminated quote must not swallow later directives.
            if end < len(header):
                index = end
        elif char == ",":
            members.append(header[start:index])
            start = index + 1
        index += 1
    members.append(header[start:])
    return members


def _delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as capped delta-seconds, or ``None`` when malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not (text.isascii() and text.isdigit()):
        return None
    digits = text.lstrip("0") or "0"
    # Check the length first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``header`` is the field value, an iterable of values from repeated field
    lines, or ``None`` when the header is absent.  Unknown directives are
    ignored and malformed input never raises.

    Raises:
        TypeError: if ``header`` or one of its field lines is not a string.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable) and not isinstance(header, (bytes, bytearray)):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")
    if not all(isinstance(line, str) for line in lines):
        raise TypeError("every header field line must be a string")

    fields: dict[str, int | bool] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for member in _split_members(line):
            name, separator, value = member.partition("=")
            name = name.strip().lower()
            if name in seen:
                continue
            seen.add(name)
            if name in _FLAG_DIRECTIVES:
                # Qualified forms such as private="Set-Cookie" are treated as
                # the unqualified directive, which is the stricter reading.
                fields[_FLAG_DIRECTIVES[name]] = True
            elif name == "max-stale" and not separator:
                fields["max_stale_any"] = True
            elif name in _DELTA_DIRECTIVES:
                seconds = _delta_seconds(value if separator else None)
                if seconds is None:
                    invalid.append(name)
                else:
                    fields[_DELTA_DIRECTIVES[name]] = seconds
    return CacheControl(invalid=tuple(invalid), **fields)


def _check_time(name: str, value: object) -> None:
    """Require ``value`` to be a finite real number of seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number of seconds")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    date_value: float | None = None,
    expires_value: float | None = None,
) -> float:
    """Return how many seconds a response stays fresh.

    The first of these that is present applies: ``s-maxage`` (shared caches
    only), ``max-age``, then ``expires_value - date_value``.  With none of
    them, or a malformed ``s-maxage``/``max-age``, the lifetime is 0.

    Raises:
        TypeError: if a time is not a number.
        ValueError: if a time is not finite.
    """
    if date_value is not None:
        _check_time("date_value", date_value)
    if expires_value is not None:
        _check_time("expires_value", expires_value)
    candidates = [("max-age", response.max_age)]
    if shared:
        candidates.insert(0, ("s-maxage", response.s_maxage))
    for name, seconds in candidates:
        if name in response.invalid:
            return 0
        if seconds is not None:
            return seconds
    if date_value is None or expires_value is None:
        return 0
    return max(0, expires_value - date_value)


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date_value: float | None = None,
    age_header: str | int | None = None,
) -> float:
    """Return the age of a stored response (RFC 9111 section 4.2.3).

    ``request_time`` and ``date_value`` default to ``response_time``.  A
    negative or non-integer ``age_header`` is ignored; of a comma-separated
    list only the first member is read.  Clock skew never yields a negative
    interval.

    Raises:
        TypeError: if a time is not a number, or ``age_header`` is not a
            string, integer or ``None``.
        ValueError: if a time is not finite.
    """
    request_time = response_time if request_time is None else request_time
    date_value = response_time if date_value is None else date_value
    _check_time("now", now)
    _check_time("response_time", response_time)
    _check_time("request_time", request_time)
    _check_time("date_value", date_value)

    age_value = 0
    if isinstance(age_header, str):
        age_value = _delta_seconds(age_header.split(",")[0]) or 0
    elif isinstance(age_header, int) and not isinstance(age_header, bool):
        age_value = min(max(age_header, 0), MAX_DELTA_SECONDS)
    elif age_header is not None:
        raise TypeError("age_header must be a string, an integer or None")

    apparent_age = max(0, response_time - date_value)
    corrected_age = age_value + max(0, response_time - request_time)
    return max(apparent_age, corrected_age) + max(0, now - response_time)


def _choose(
    request: CacheControl,
    response: CacheControl,
    shared: bool,
    lifetime: float,
    age: float,
) -> tuple[str, str]:
    """Return the action and reason for parsed directives."""
    if request.no_store or response.no_store:
        return "bypass", "no-store"
    if shared and response.private:
        return "bypass", "private response in a shared cache"
    if response.no_cache:
        return "revalidate", "response no-cache"
    if request.no_cache:
        return "revalidate", "request no-cache"

    fresh = age < lifetime
    # immutable: a reload (max-age=0) need not revalidate a fresh response.
    reload_ignored = fresh and response.immutable and request.max_age == 0
    if request.max_age is not None and age > request.max_age and not reload_ignored:
        return "revalidate", "request max-age exceeded"
    if request.min_fresh is not None and lifetime - age < request.min_fresh:
        return "revalidate", "request min-fresh not met"
    if fresh:
        return "store_fresh", "fresh"

    if response.must_revalidate or (
        shared
        and (
            response.proxy_revalidate
            or response.s_maxage is not None
            or "s-maxage" in response.invalid
        )
    ):
        return "revalidate", "stale response must be revalidated"
    staleness = age - lifetime
    if request.max_stale_any or (
        request.max_stale is not None and staleness <= request.max_stale
    ):
        return "serve_stale", "request max-stale"
    window = response.stale_while_revalidate
    # A request max-age without max-stale asks for no stale response.
    if request.max_age is None and window and staleness <= window:
        return "serve_stale", "stale-while-revalidate"
    return "revalidate", "stale"


def evaluate_cache(
    response_header: str | Iterable[str] | None,
    request_header: str | Iterable[str] | None = None,
    *,
    shared: bool = False,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date_value: float | None = None,
    expires_value: float | None = None,
    age_header: str | int | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache may do with a response.

    The headers are ``Cache-Control`` values as accepted by
    :func:`parse_cache_control`; the times and ``age_header`` are those of
    :func:`current_age` and :func:`freshness_lifetime`.

    Raises:
        TypeError: if a header or time has the wrong type.
        ValueError: if a time is not finite.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    age = current_age(
        now=now,
        response_time=response_time,
        request_time=request_time,
        date_value=date_value,
        age_header=age_header,
    )
    lifetime = freshness_lifetime(
        response,
        shared=shared,
        date_value=response_time if date_value is None else date_value,
        expires_value=expires_value,
    )
    action, reason = _choose(request, response, shared, lifetime, age)
    return CacheDecision(action, lifetime, age, reason)
