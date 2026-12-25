"""Parse HTTP ``Cache-Control`` and decide on freshness (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or response
header into a :class:`CacheControl`, and :func:`decide_cache_action` returns a
:class:`CacheDecision` for a shared or a private cache.  All times are seconds
supplied by the caller, so no clock is read.

Parsing
-------
Directive names are case-insensitive, unknown directives are ignored and the
first occurrence of a repeated directive wins.  Arguments may be quoted.  An
age argument that is missing, negative or not an integer is rejected: its field
stays ``None`` and its name is listed in :attr:`CacheControl.invalid`.  Values
above :data:`MAX_DELTA_SECONDS` are capped to it.  The field-name forms of
``private`` and ``no-cache`` are treated as the unqualified directives.

Decisions
---------
The first matching rule wins:

1. ``bypass``: ``no-store`` in the request or response; in a shared cache, a
   ``private`` response, or a request with ``Authorization`` whose response
   lacks ``public``, ``s-maxage`` and ``must-revalidate``.
2. ``revalidate``: ``no-cache`` in the response or request.
3. ``revalidate``: the age exceeds the request ``max-age``.  A fresh
   ``immutable`` response is exempt (RFC 8246).
4. ``store_fresh``: the freshness lifetime exceeds the current age.
5. ``revalidate``: the response is stale and ``must-revalidate`` applies, or,
   in a shared cache, ``proxy-revalidate`` or ``s-maxage``; or the request has
   a ``max-age``.
6. ``serve_stale``: staleness is within a positive ``stale-while-revalidate``.
7. ``revalidate``: otherwise.

Invalid ``max-age`` (or, in a shared cache, ``s-maxage``) freshness information
makes the freshness lifetime ``0``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide_cache_action",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Largest delta-seconds value (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)
# A comma inside a terminated quoted argument does not separate directives.
_ITEM_RE = re.compile(r'(?:=[ \t]*"(?:[^"\\]|\\.)*"|[^,])+')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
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
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action to take, with the figures it was based on."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` if malformed."""
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Check the length first: int() refuses extremely long strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header.

    ``header`` is a field value, an iterable of field lines, or ``None``.
    Malformed directives never raise; a value of any other type raises
    :class:`TypeError`.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")

    values: dict[str, int | bool] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for line in lines:
        if not isinstance(line, str):
            raise TypeError("header lines must be strings")
        for item in _ITEM_RE.findall(line):
            name, _, argument = item.partition("=")
            name = name.strip().lower()
            if name in seen:
                continue
            seen.add(name)
            field = name.replace("-", "_")
            if name in _FLAG_DIRECTIVES:
                values[field] = True
            elif name in _AGE_DIRECTIVES:
                argument = argument.strip()
                if len(argument) >= 2 and argument[0] == argument[-1] == '"':
                    argument = argument[1:-1]
                seconds = _delta_seconds(argument)
                if seconds is None:
                    invalid.append(name)
                else:
                    values[field] = seconds
    return CacheControl(invalid=tuple(invalid), **values)


def _check_time(name: str, value: float) -> None:
    """Raise unless ``value`` is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _age_value(age_header: str | int | float | None) -> int:
    """Return the ``Age`` value, ignoring a malformed one (RFC 9111 5.1)."""
    if age_header is None:
        return 0
    if isinstance(age_header, bool) or not isinstance(age_header, (str, int, float)):
        raise TypeError("age_header must be a string, a number or None")
    if isinstance(age_header, str):
        return _delta_seconds(age_header.split(",")[0].strip()) or 0
    if isinstance(age_header, int) and age_header >= 0:
        return min(age_header, MAX_DELTA_SECONDS)
    return 0


def compute_current_age(
    *,
    response_time: float,
    now: float,
    request_time: float | None = None,
    date_value: float | None = None,
    age_header: str | int | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``request_time`` and ``date_value`` default to ``response_time``.  Negative
    intervals caused by clock skew count as zero.
    """
    request_time = response_time if request_time is None else request_time
    date_value = response_time if date_value is None else date_value
    _check_time("response_time", response_time)
    _check_time("now", now)
    _check_time("request_time", request_time)
    _check_time("date_value", date_value)

    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age = _age_value(age_header) + response_delay
    resident_time = max(0, now - response_time)
    return max(apparent_age, corrected_age) + resident_time


def compute_freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date_value: float | None = None,
) -> float:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` (shared caches only) overrides ``max-age``, which overrides
    ``expires - date_value``.  No heuristic freshness is applied, so the result
    is ``0`` when none of these is available.
    """
    if expires is not None:
        _check_time("expires", expires)
    if date_value is not None:
        _check_time("date_value", date_value)

    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid or expires is None or date_value is None:
        return 0
    return max(0, expires - date_value)


def decide_cache_action(
    response_cache_control: str | Iterable[str] | None,
    *,
    shared: bool,
    response_time: float,
    now: float,
    request_cache_control: str | Iterable[str] | None = None,
    request_time: float | None = None,
    date_value: float | None = None,
    expires: float | None = None,
    age_header: str | int | None = None,
    has_authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache should treat a response.

    ``shared`` selects shared-cache or private-cache rules.  The other times
    follow :func:`compute_current_age`.  See the module docstring for the order
    of the rules.
    """
    response = parse_cache_control(response_cache_control)
    request = parse_cache_control(request_cache_control)
    date_value = response_time if date_value is None else date_value
    age = compute_current_age(
        response_time=response_time,
        now=now,
        request_time=request_time,
        date_value=date_value,
        age_header=age_header,
    )
    lifetime = compute_freshness_lifetime(
        response, shared=shared, expires=expires, date_value=date_value
    )

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if (
        shared
        and has_authorization
        and not (
            response.public
            or response.must_revalidate
            or response.s_maxage is not None
        )
    ):
        return decision(BYPASS, "authorized request in shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache")

    fresh = lifetime > age
    if (
        request.max_age is not None
        and age > request.max_age
        and not (fresh and response.immutable)
    ):
        return decision(REVALIDATE, "request max-age exceeded")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    shared_must_revalidate = shared and (
        response.proxy_revalidate
        or response.s_maxage is not None
        or "s-maxage" in response.invalid
    )
    if response.must_revalidate or shared_must_revalidate:
        return decision(REVALIDATE, "stale response must be revalidated")
    if request.max_age is not None:
        return decision(REVALIDATE, "request does not accept stale")
    window = response.stale_while_revalidate
    if window and age - lifetime <= window:
        return decision(SERVE_STALE, "stale-while-revalidate")
    return decision(REVALIDATE, "stale")
