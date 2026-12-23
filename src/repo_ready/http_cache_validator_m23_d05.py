"""Parse HTTP ``Cache-Control`` headers and decide how a cache should act.

Pure standard library, following RFC 9111 (HTTP caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).  Nothing reads the
clock: every time and age is passed in, in seconds.

Parsing never fails on header content.  Directive names are case-insensitive,
unknown directives are ignored, and the first occurrence of a repeated
directive wins.  A delta-seconds directive whose value is missing, negative or
not an integer is left as ``None`` and listed in :attr:`CacheControl.invalid`.
A response whose applicable ``max-age``/``s-maxage`` is malformed is treated
as stale, as RFC 9111 section 4.2.1 encourages.

:func:`decide_cache_action` returns the first action that applies:

``bypass``
    ``no-store`` in the request or response, or a ``private`` response in a
    shared cache.
``revalidate``
    ``no-cache`` in the request or response, or an age above the request's
    ``max-age``.  A private cache ignores a request ``max-age=0`` (a reload)
    for a fresh ``immutable`` response.
``store_fresh``
    The current age is below the freshness lifetime.
``serve_stale``
    The response is stale by less than ``stale-while-revalidate`` seconds,
    the request has no ``max-age``, and nothing forbids serving stale
    (``must-revalidate``; in shared caches also ``proxy-revalidate`` and
    ``s-maxage``).
``revalidate``
    Anything else.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

#: Every action :func:`decide_cache_action` can return.
ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

#: Larger delta-seconds values are capped here (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2147483648

_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)

# A list member: commas inside a complete quoted string do not split it.
_MEMBER = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,])+')
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """The directives of one request or response ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    #: Names of delta-seconds directives with malformed values, in header order.
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action and the figures it was based on."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def _delta_seconds(value: str) -> int | None:
    """Return ``value`` as capped delta-seconds, or ``None`` if malformed."""
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS.fullmatch(value):
        return None
    digits = value.lstrip("0") or "0"
    # Check the length first: int() refuses extremely long strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` value, or several header lines of it.

    ``None`` means the header is absent.  The qualified forms
    ``no-cache="..."`` and ``private="..."`` are treated as unqualified.

    Raises:
        TypeError: if ``header`` is not ``None``, a string or an iterable of
            strings.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable):
        lines = list(header)
    else:
        raise TypeError("header must be a string, strings or None")
    if not all(isinstance(line, str) for line in lines):
        raise TypeError("header lines must be strings")

    values: dict[str, int | bool] = {}
    seen: set[str] = set()
    invalid: list[str] = []
    for line in lines:
        for member in _MEMBER.findall(line):
            name, _, value = member.partition("=")
            name = name.strip().lower()
            if name in seen:
                continue
            field = name.replace("-", "_")
            if name in _FLAG_DIRECTIVES:
                values[field] = True
            elif name in _SECONDS_DIRECTIVES:
                seconds = _delta_seconds(value.strip())
                if seconds is None:
                    invalid.append(name)
                else:
                    values[field] = seconds
            else:
                continue
            seen.add(name)
    return CacheControl(invalid=tuple(invalid), **values)


def _number(name: str, value: float) -> float:
    """Validate a finite, non-negative number of seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if value < 0 or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _directives(value: CacheControl | str | Iterable[str] | None) -> CacheControl:
    """Accept either parsed directives or raw header text."""
    return value if isinstance(value, CacheControl) else parse_cache_control(value)


def freshness_lifetime(
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return how many seconds a response stays fresh.

    ``s-maxage`` (shared caches only) overrides ``max-age``, which overrides
    ``expires - date`` (both epoch seconds).  With none of these the lifetime
    is 0; no heuristic freshness is applied.

    Raises:
        TypeError: if an argument has the wrong type.
        ValueError: if a time is negative or not finite, or ``expires`` is
            given without ``date``.
    """
    directives = _directives(response)
    if expires is not None:
        if date is None:
            raise ValueError("date is required with expires")
        _number("expires", expires)
    if date is not None:
        _number("date", date)

    if shared:
        if "s-maxage" in directives.invalid:
            return 0
        if directives.s_maxage is not None:
            return directives.s_maxage
    if "max-age" in directives.invalid:
        return 0
    if directives.max_age is not None:
        return directives.max_age
    if expires is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | int | None = None,
) -> float:
    """Return a stored response's age (RFC 9111 section 4.2.3).

    ``request_time``, ``response_time``, ``now`` and ``date`` (the ``Date``
    header) are epoch seconds.  ``age`` is the ``Age`` header: its first list
    member is used, and a malformed or negative value is ignored.

    Raises:
        TypeError: if a time is not a number.
        ValueError: if a time is negative or not finite, or the times are not
            ordered ``request_time <= response_time <= now``.
    """
    _number("request_time", request_time)
    _number("response_time", response_time)
    _number("now", now)
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    apparent_age = 0
    if date is not None:
        apparent_age = max(0, response_time - _number("date", date))
    age_value = 0
    if age is not None:
        age_value = _delta_seconds(str(age).split(",")[0].strip()) or 0
    corrected_age = age_value + (response_time - request_time)
    return max(apparent_age, corrected_age) + (now - response_time)


def decide_cache_action(
    response: CacheControl | str | Iterable[str] | None,
    *,
    request: CacheControl | str | Iterable[str] | None = None,
    age: float = 0,
    shared: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache should do with a response.

    ``response`` and ``request`` are ``Cache-Control`` values, raw or parsed.
    ``age`` is the current age in seconds, as returned by :func:`current_age`.
    The order of the rules is given in the module docstring.

    Raises:
        TypeError: if an argument has the wrong type.
        ValueError: if a time or age is negative or not finite, or
            ``expires`` is given without ``date``.
    """
    reply = _directives(response)
    asked = _directives(request)
    _number("age", age)
    lifetime = freshness_lifetime(reply, shared=shared, expires=expires, date=date)
    fresh = age < lifetime

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if reply.no_store or asked.no_store:
        return decision("bypass", "no-store")
    if shared and reply.private:
        return decision("bypass", "private response in shared cache")
    if reply.no_cache or asked.no_cache:
        return decision("revalidate", "no-cache")
    reload = asked.max_age == 0 and reply.immutable and fresh and not shared
    if asked.max_age is not None and age > asked.max_age and not reload:
        return decision("revalidate", "request max-age exceeded")
    if fresh:
        return decision("store_fresh", "fresh")

    forbidden = reply.must_revalidate or (
        shared
        and (
            reply.proxy_revalidate
            or reply.s_maxage is not None
            or "s-maxage" in reply.invalid
        )
    )
    window = reply.stale_while_revalidate
    if (
        window is not None
        and age - lifetime < window
        and asked.max_age is None
        and not forbidden
    ):
        return decision("serve_stale", "stale-while-revalidate")
    return decision("revalidate", "stale")
