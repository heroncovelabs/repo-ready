"""Parse HTTP Cache-Control headers and decide cache actions (RFC 9111).

Pure standard library; every time value is supplied by the caller, in seconds.

Parsing: directive names are case-insensitive, the first occurrence of a
directive wins, and unknown directives are ignored. A ``max-age``,
``s-maxage`` or ``stale-while-revalidate`` value that is not a non-negative
integer is dropped and its name is listed in ``CacheControl.invalid``. A
response with an invalid applicable freshness directive is treated as stale
(RFC 9111 section 4.2.1).

Actions, in order of precedence:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache.
- ``revalidate``: ``no-cache`` on either side, or the age exceeds the request
  ``max-age`` (a fresh ``immutable`` response ignores ``max-age=0``).
- ``store_fresh``: the response is fresh.
- ``serve_stale``: stale, but inside the ``stale-while-revalidate`` window
  (RFC 5861) and serving stale is not forbidden.
- ``revalidate``: any other stale response.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_action",
    "evaluate",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are capped at 2**31.
_MAX_DELTA = 2**31

# A comma inside a quoted value does not end a directive. An unterminated quote
# does not match the first branch, so it cannot swallow later directives.
_ITEM_RE = re.compile(r'(?:=[ \t]*"(?:\\.|[^"\\])*"|[^,])+')
_DIGITS_RE = re.compile(r"[0-9]+")

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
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
    """Parsed Cache-Control directives of a request or a response."""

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
    """The chosen action with the age and lifetime it was based on."""

    action: str
    current_age: float
    freshness_lifetime: float


def _delta_seconds(value: str) -> int | None:
    """Return the value of a delta-seconds string, or ``None`` if malformed."""
    if _DIGITS_RE.fullmatch(value) is None:
        return None
    digits = value.lstrip("0") or "0"
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(digits) > len(str(_MAX_DELTA)):
        return _MAX_DELTA
    return min(int(digits), _MAX_DELTA)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a Cache-Control value, or several header lines, into directives.

    ``None`` means the header is absent. Raises ``TypeError`` if the header or
    one of its lines is not a string.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    else:
        lines = list(header)
    if not all(isinstance(line, str) for line in lines):
        raise TypeError("Cache-Control header lines must be strings")

    values: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for item in _ITEM_RE.findall(line):
            name, _, value = item.partition("=")
            name = name.strip().lower()
            if name in seen:
                continue
            seen.add(name)
            if name in _FLAG_DIRECTIVES:
                values[_FLAG_DIRECTIVES[name]] = True
            elif name in _DELTA_DIRECTIVES:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] == '"':
                    value = value[1:-1]
                seconds = _delta_seconds(value)
                if seconds is None:
                    invalid.append(name)
                else:
                    values[_DELTA_DIRECTIVES[name]] = seconds
    return CacheControl(invalid=tuple(invalid), **values)


def _check_time(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | int | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``age`` is the Age header; a negative or non-integer value is ignored.
    Negative intervals caused by clock skew count as zero.
    """
    _check_time("request_time", request_time)
    _check_time("response_time", response_time)
    _check_time("now", now)
    if date is not None:
        _check_time("date", date)

    age_value = 0
    if age is not None:
        # RFC 9111 section 5.1: use the first member of a list-valued Age.
        parsed = _delta_seconds(str(age).split(",")[0].strip())
        if parsed is not None:
            age_value = parsed

    apparent_age = 0 if date is None else max(0, response_time - date)
    corrected_age = age_value + max(0, response_time - request_time)
    resident_time = max(0, now - response_time)
    return max(apparent_age, corrected_age) + resident_time


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> float:
    """Return the freshness lifetime (RFC 9111 section 4.2.1).

    Precedence: ``s-maxage`` (shared caches only), ``max-age``, then
    ``expires - date``. Without any of these the lifetime is zero; no heuristic
    freshness is applied.
    """
    if date is not None:
        _check_time("date", date)
    if expires is not None:
        _check_time("expires", expires)

    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is None or expires is None:
        return 0
    return max(0, expires - date)


def decide_action(
    response: CacheControl,
    request: CacheControl,
    *,
    shared: bool,
    age: float,
    lifetime: float,
) -> str:
    """Return the cache action for a response of the given age and lifetime."""
    _check_time("age", age)
    _check_time("lifetime", lifetime)

    if response.no_store or request.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if response.no_cache or request.no_cache:
        return REVALIDATE

    fresh = age < lifetime
    if request.max_age is not None and age > request.max_age:
        # RFC 8246: a plain reload does not revalidate a fresh immutable response.
        if not (fresh and response.immutable and request.max_age == 0):
            return REVALIDATE
    if fresh:
        return STORE_FRESH

    # RFC 9111 section 5.2.2.10: s-maxage implies proxy-revalidate.
    stale_forbidden = response.must_revalidate or (
        shared
        and (
            response.proxy_revalidate
            or response.s_maxage is not None
            or "s-maxage" in response.invalid
        )
    )
    window = response.stale_while_revalidate
    if not stale_forbidden and window is not None and age - lifetime < window:
        return SERVE_STALE
    return REVALIDATE


def evaluate(
    response_header: str | Iterable[str] | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    request_header: str | Iterable[str] | None = None,
    date: float | None = None,
    expires: float | None = None,
    age: str | int | None = None,
) -> CacheDecision:
    """Parse both headers and decide what a shared or private cache should do.

    If ``date`` is absent, ``response_time`` stands in for it when applying
    ``expires``.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    resident_age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=age,
    )
    lifetime = freshness_lifetime(
        response,
        shared=shared,
        date=response_time if date is None else date,
        expires=expires,
    )
    action = decide_action(
        response, request, shared=shared, age=resident_age, lifetime=lifetime
    )
    return CacheDecision(action, resident_age, lifetime)
