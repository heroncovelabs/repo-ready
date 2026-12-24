"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library and deterministic: every timestamp is supplied by the
caller, in seconds. ``decide`` returns one of four actions:

- ``store_fresh``: the response may be stored and reused as fresh.
- ``revalidate``: the origin must be consulted before the response is reused.
- ``serve_stale``: the stale response may be served while it is revalidated
  in the background (``stale-while-revalidate``, RFC 5861).
- ``bypass``: the cache must not store or reuse the response.

Freshness comes from ``s-maxage`` (shared caches only) or ``max-age``; there is
no ``Expires`` or heuristic freshness, so without either the lifetime is 0.

A malformed delta-seconds value (negative, non-integer, missing) is never
used. Its name is listed in ``CacheControl.invalid``, and if it is the
directive that would set the freshness lifetime the response is treated as
stale and must be revalidated (RFC 9111 section 4.2.1).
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
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds are read as 2**31.
_MAX_DELTA = 2**31

# A list member; commas inside a terminated quoted-string do not split it.
_MEMBER_RE = re.compile(r'(?:"(?:[^"\\]|\\.)*"|[^,"]|")+')
_DIGITS_RE = re.compile(r"[0-9]+")

_DELTA_FIELDS = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_FIELDS = {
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
    """Recognised directives of a request or response Cache-Control header."""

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
    """The chosen action and the figures it was based on."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def _parse_delta(text: str) -> int | None:
    if _DIGITS_RE.fullmatch(text) is None:
        return None
    digits = text.lstrip("0") or "0"
    # Length check first: int() refuses extremely long digit strings.
    if len(digits) > len(str(_MAX_DELTA)):
        return _MAX_DELTA
    return min(int(digits), _MAX_DELTA)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a Cache-Control value, or several field lines of it.

    Directive names are case-insensitive, unknown directives are ignored and
    the first occurrence of a delta-seconds directive wins. Arguments may be
    tokens or quoted strings. Field-specific ``no-cache="..."`` and
    ``private="..."`` are conservatively applied to the whole response.

    Raises ``TypeError`` if ``header`` is not ``None``, a string or an
    iterable of strings.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable) and not isinstance(header, (bytes, bytearray)):
        lines = list(header)
    else:
        raise TypeError("header must be a str, an iterable of str or None")
    if not all(isinstance(line, str) for line in lines):
        raise TypeError("header lines must be str")

    values: dict = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for member in _MEMBER_RE.findall(line):
            name, _, argument = member.partition("=")
            name = name.strip().lower()
            if name in _FLAG_FIELDS:
                values[_FLAG_FIELDS[name]] = True
            elif name in _DELTA_FIELDS and name not in seen:
                seen.add(name)
                argument = argument.strip()
                if len(argument) >= 2 and argument[0] == argument[-1] == '"':
                    argument = argument[1:-1]
                delta = _parse_delta(argument)
                if delta is None:
                    invalid.append(name)
                else:
                    values[_DELTA_FIELDS[name]] = delta
    return CacheControl(invalid=tuple(invalid), **values)


def parse_age(value: str | int | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` if absent or malformed."""
    if isinstance(value, str):
        return _parse_delta(value.strip())
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return min(value, _MAX_DELTA)
    return None


def _check_seconds(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date_value: float | None = None,
    age_value: str | int | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``request_time`` and ``date_value`` default to ``response_time``. A
    malformed ``age_value`` is ignored (RFC 9111 section 5.1).

    Raises ``TypeError`` for a non-numeric time and ``ValueError`` for a
    non-finite one or unless ``request_time <= response_time <= now``.
    """
    request_time = response_time if request_time is None else request_time
    date_value = response_time if date_value is None else date_value
    for name, value in (
        ("now", now),
        ("response_time", response_time),
        ("request_time", request_time),
        ("date_value", date_value),
    ):
        _check_seconds(name, value)
    if not request_time <= response_time <= now:
        raise ValueError("require request_time <= response_time <= now")

    apparent_age = max(0, response_time - date_value)
    corrected_age = (parse_age(age_value) or 0) + (response_time - request_time)
    return max(apparent_age, corrected_age) + (now - response_time)


def freshness_lifetime(directives: CacheControl, *, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds of response ``directives``.

    ``s-maxage`` overrides ``max-age`` in shared caches and is ignored by
    private ones. A missing or malformed applicable directive gives 0.
    """
    if shared and (directives.s_maxage is not None or "s-maxage" in directives.invalid):
        return directives.s_maxage or 0
    return directives.max_age or 0


def decide(
    response_header: str | Iterable[str] | None,
    *,
    request_header: str | Iterable[str] | None = None,
    age: float = 0,
    shared: bool = False,
) -> CacheDecision:
    """Choose the cache action for a response whose current age is ``age``.

    Precedence: ``no-store`` (either side), then ``private`` in a shared
    cache, then ``no-cache`` (either side), then freshness. A request
    ``max-age`` below ``age`` forces revalidation, and its presence forbids
    stale responses; a private cache ignores a ``max-age=0`` reload for a
    fresh ``immutable`` response (RFC 8246). ``must-revalidate`` and, in
    shared caches, ``proxy-revalidate`` and ``s-maxage`` also forbid stale.

    Raises ``TypeError`` for a non-numeric ``age`` or a bad header type and
    ``ValueError`` for a negative or non-finite ``age``.
    """
    _check_seconds("age", age)
    if age < 0:
        raise ValueError("age must not be negative")

    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache or request.no_cache:
        return result(REVALIDATE, "no-cache")

    fresh = age < lifetime
    if request.max_age is not None and age > request.max_age:
        reload = request.max_age == 0 and response.immutable and not shared
        if not (reload and fresh):
            return result(REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(STORE_FRESH, "fresh")

    has_s_maxage = response.s_maxage is not None or "s-maxage" in response.invalid
    decisive = "s-maxage" if shared and has_s_maxage else "max-age"
    stale_forbidden = (
        response.must_revalidate
        or (shared and (response.proxy_revalidate or has_s_maxage))
        or request.max_age is not None
        or decisive in response.invalid
    )
    window = response.stale_while_revalidate or 0
    if not stale_forbidden and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
