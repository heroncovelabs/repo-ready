"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).  Nothing reads a
clock: every time is supplied by the caller as seconds on a common scale.

Parsing is case-insensitive and never fails on header contents.  Unknown
directives are ignored.  A ``max-age``, ``s-maxage`` or
``stale-while-revalidate`` whose value is missing, negative or not a whole
number is discarded and listed in :attr:`CacheControl.invalid`; when such a
directive is repeated, the first valid value wins.  Values above
:data:`MAX_DELTA_SECONDS` are capped to it (RFC 9111 section 1.2.2).  The
field-name forms ``no-cache="..."`` and ``private="..."`` are treated as the
unqualified, more restrictive directives.

:func:`evaluate_cache` picks one of :data:`ACTIONS`, applying the first rule
that matches:

1. ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache.
2. ``revalidate``: ``no-cache`` on either side.
3. ``revalidate``: the age exceeds the request's ``max-age``.  A private cache
   ignores a request ``max-age=0`` (a reload) for a fresh ``immutable``
   response.
4. ``store_fresh``: the freshness lifetime is greater than the current age.
5. ``serve_stale``: the time spent stale is less than
   ``stale-while-revalidate``, the request has no ``max-age``, and the response
   does not forbid stale reuse (``must-revalidate``, or in a shared cache
   ``proxy-revalidate`` or ``s-maxage``).
6. ``revalidate``: any other stale response.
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
    "evaluate_cache",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Every action :func:`evaluate_cache` can return.
ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

#: Largest delta-seconds value kept; anything longer is capped to it.
MAX_DELTA_SECONDS = 2**31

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

# A list member: quoted strings keep their commas; an unmatched quote is an
# ordinary character, so it cannot swallow the directives that follow it.
_MEMBER = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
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
    #: Rejected directives as written (stripped), in header order.
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen for a stored response and the figures behind it."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return *text* as capped delta-seconds, or ``None`` if it is not one."""
    if not _DIGITS.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Check the length first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` value, or several field lines of it.

    ``None`` and empty values give an empty :class:`CacheControl`.  Raises
    :class:`TypeError` if *header* or one of its lines is not a string.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")

    seconds: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for line in lines:
        if not isinstance(line, str):
            raise TypeError("header lines must be strings")
        for member in _MEMBER.findall(line):
            name, _, value = member.partition("=")
            name = name.strip().lower()
            if name in _FLAG_DIRECTIVES:
                flags.add(name.replace("-", "_"))
            elif name in _SECONDS_DIRECTIVES:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] == '"':
                    value = value[1:-1]
                number = _delta_seconds(value)
                if number is None:
                    invalid.append(member.strip())
                else:
                    seconds.setdefault(name.replace("-", "_"), number)
    return CacheControl(
        **seconds, **dict.fromkeys(flags, True), invalid=tuple(invalid)
    )


def parse_age(value: str | int | float | None) -> int | None:
    """Parse an ``Age`` header value, returning ``None`` if absent or malformed.

    Only the first member of a comma-separated value is used (RFC 9111
    section 5.1).  Negative numbers, floats and booleans are malformed.  Raises
    :class:`TypeError` for any other type.
    """
    if value is None or isinstance(value, (bool, float)):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if isinstance(value, str):
        return _delta_seconds(value.split(",", 1)[0].strip())
    raise TypeError("age must be a string, a number or None")


def _check_time(name: str, value: float) -> None:
    """Raise unless *value* is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def current_age(
    now: float,
    response_time: float,
    *,
    request_time: float | None = None,
    date_value: float | None = None,
    age: str | int | None = None,
) -> float:
    """Return a stored response's current age (RFC 9111 section 4.2.3).

    *request_time* and *date_value* default to *response_time*; *age* is the
    ``Age`` header, counted as 0 when absent or malformed.  Intervals made
    negative by clock skew count as 0.
    """
    request_time = response_time if request_time is None else request_time
    date_value = response_time if date_value is None else date_value
    for name, value in (
        ("now", now),
        ("response_time", response_time),
        ("request_time", request_time),
        ("date_value", date_value),
    ):
        _check_time(name, value)
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = (parse_age(age) or 0) + response_delay
    resident_time = max(0, now - response_time)
    return max(apparent_age, corrected_age_value) + resident_time


def _as_cache_control(value: CacheControl | str | Iterable[str] | None) -> CacheControl:
    """Return *value* parsed, unless it already is a :class:`CacheControl`."""
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool = False,
    expires: float | None = None,
    date_value: float | None = None,
) -> float:
    """Return how many seconds a response stays fresh (RFC 9111 section 4.2.1).

    The first available of ``s-maxage`` (shared caches only), ``max-age`` and
    ``expires - date_value`` is used; otherwise 0, as no heuristic freshness is
    applied.  Raises :class:`ValueError` if *expires* is needed but
    *date_value* is missing.
    """
    control = _as_cache_control(response)
    if shared and control.s_maxage is not None:
        return control.s_maxage
    if control.max_age is not None:
        return control.max_age
    if expires is None:
        return 0
    if date_value is None:
        raise ValueError("date_value is required when expires is used")
    _check_time("expires", expires)
    _check_time("date_value", date_value)
    return max(0, expires - date_value)


def evaluate_cache(
    response: CacheControl | str | Iterable[str] | None,
    request: CacheControl | str | Iterable[str] | None = None,
    *,
    current_age: float = 0,
    shared: bool = False,
    expires: float | None = None,
    date_value: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache may use a response.

    *current_age* is usually the result of :func:`current_age`.  The rules are
    listed in the module docstring.  Raises :class:`ValueError` if
    *current_age* is negative or not finite.
    """
    _check_time("current_age", current_age)
    if current_age < 0:
        raise ValueError("current_age must not be negative")
    stored = _as_cache_control(response)
    asked = _as_cache_control(request)
    lifetime = freshness_lifetime(
        stored, shared=shared, expires=expires, date_value=date_value
    )
    fresh = lifetime > current_age

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if stored.no_store or asked.no_store:
        return decide("bypass", "no-store")
    if shared and stored.private:
        return decide("bypass", "private response in a shared cache")
    if stored.no_cache or asked.no_cache:
        return decide("revalidate", "no-cache")
    reload_of_immutable = (
        not shared and stored.immutable and fresh and asked.max_age == 0
    )
    if (
        asked.max_age is not None
        and current_age > asked.max_age
        and not reload_of_immutable
    ):
        return decide("revalidate", "older than the request max-age")
    if fresh:
        return decide("store_fresh", "fresh")
    stale_forbidden = stored.must_revalidate or (
        shared and (stored.proxy_revalidate or stored.s_maxage is not None)
    )
    window = stored.stale_while_revalidate
    if (
        window is not None
        and current_age - lifetime < window
        and asked.max_age is None
        and not stale_forbidden
    ):
        return decide("serve_stale", "within stale-while-revalidate")
    return decide("revalidate", "stale")
