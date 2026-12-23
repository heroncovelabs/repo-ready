"""Parse ``Cache-Control`` headers and decide cache actions (RFC 9111).

Pure standard library and deterministic: every timestamp is supplied by the
caller as seconds on a common scale (for example Unix time).

:func:`decide` returns a :class:`CacheDecision` whose action is one of:

- ``bypass``: the response must not be stored or reused (``no-store`` on either
  side, or a ``private`` response in a shared cache);
- ``store_fresh``: the response may be stored and served as fresh;
- ``revalidate``: it may be stored but must be validated before reuse;
- ``serve_stale``: it is stale but inside its ``stale-while-revalidate`` window
  (RFC 5861), so it may be served while being revalidated.

Precedence is ``bypass``, then ``no-cache``, the request ``max-age``, freshness
and finally staleness.  In a shared cache ``s-maxage`` overrides ``max-age``
and, like ``proxy-revalidate``, forbids serving stale; ``must-revalidate``
forbids it in every cache.  A request ``max-age`` also rules out stale
responses.  In a private cache a fresh ``immutable`` response (RFC 8246) is not
revalidated for a request ``max-age=0``.

Negative or non-integer delta-seconds are ignored and reported in
:attr:`CacheControl.invalid`.  Unknown directives are ignored, the first
occurrence of a repeated directive wins, and the field-name forms of
``no-cache`` and ``private`` apply to the whole response.  No heuristic
freshness is assigned.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

#: Larger delta-seconds values are capped to this (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2147483648

# One list member; commas inside a quoted string do not split it.  A quote that
# is never closed is an ordinary character, so it cannot hide later directives.
_MEMBER_RE = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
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


class CacheAction(str, Enum):
    """What a cache should do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when absent or malformed; ``invalid``
    names the malformed ones in header order.
    """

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
    """The chosen action, the figures behind it and a short explanation."""

    action: CacheAction
    freshness_lifetime: float
    current_age: float
    shared: bool
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` if malformed."""
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Checking the length first avoids converting absurdly long numbers.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` field value.

    Names are case-insensitive and values may be tokens or quoted strings.
    ``None`` means the header is absent.  Raises :class:`TypeError` for any
    other non-string.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"header must be a str or None, not {type(header).__name__}")
    values: dict[str, int | bool] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for member in _MEMBER_RE.findall(header):
        name, _, value = member.partition("=")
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
    return CacheControl(**values, invalid=tuple(invalid))


def _check_time(name: str, value: float) -> None:
    """Raise unless ``value`` is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _age_value(age_header: str | int | None) -> int:
    """Return the ``Age`` header in seconds, treating malformed values as 0."""
    if isinstance(age_header, str):
        seconds = _delta_seconds(age_header.split(",")[0].strip())
        return 0 if seconds is None else seconds
    if isinstance(age_header, int) and not isinstance(age_header, bool):
        return min(max(age_header, 0), MAX_DELTA_SECONDS)
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date_value: float | None = None,
    age_header: str | int | None = None,
) -> float:
    """Compute the current age of a response (RFC 9111 section 4.2.3).

    ``request_time`` and ``date_value`` default to ``response_time``.  Negative
    intervals caused by clock skew count as zero, as does a malformed
    ``age_header``.  Raises :class:`TypeError` or :class:`ValueError` for a
    timestamp that is not a finite number.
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
    corrected_age = _age_value(age_header) + max(0, response_time - request_time)
    return max(apparent_age, corrected_age) + max(0, now - response_time)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    date_value: float | None = None,
    expires: float | None = None,
) -> float:
    """Compute the freshness lifetime of a response (RFC 9111 section 4.2.1).

    Uses ``s-maxage`` (shared caches only), then ``max-age``, then ``expires``
    minus ``date_value`` when both are given, and otherwise 0.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is None or date_value is None:
        return 0
    _check_time("expires", expires)
    _check_time("date_value", date_value)
    return max(0, expires - date_value)


def decide(
    response_cache_control: str | None,
    request_cache_control: str | None = None,
    *,
    now: float,
    response_time: float,
    shared: bool = False,
    request_time: float | None = None,
    date_value: float | None = None,
    expires: float | None = None,
    age_header: str | int | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should treat a response.

    The timing arguments are those of :func:`current_age`; ``expires`` is the
    parsed ``Expires`` header, measured from ``date_value`` (default
    ``response_time``).  Errors are those of :func:`parse_cache_control` and
    :func:`current_age`.
    """
    response = parse_cache_control(response_cache_control)
    request = parse_cache_control(request_cache_control)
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
        expires=expires,
    )

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, shared, reason)

    if request.no_store or response.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return result(CacheAction.REVALIDATE, "no-cache")

    fresh = age < lifetime
    if request.max_age is not None and age > request.max_age:
        immutable_reload = (
            fresh and response.immutable and not shared and request.max_age == 0
        )
        if not immutable_reload:
            return result(CacheAction.REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")

    stale_forbidden = (
        request.max_age is not None
        or response.must_revalidate
        or (shared and (response.proxy_revalidate or response.s_maxage is not None))
    )
    window = response.stale_while_revalidate
    if not stale_forbidden and window is not None and age < lifetime + window:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
