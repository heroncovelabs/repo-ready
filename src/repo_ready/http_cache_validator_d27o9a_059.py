"""Parse HTTP ``Cache-Control`` headers and decide how a cache may act (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or response
header, :func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3, and :func:`decide` returns one :class:`CacheAction`
for a stored response in a shared or private cache:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache.  This takes precedence over everything else;
- ``revalidate``: ``no-cache`` on either side, a request ``max-age`` that the
  response is too old for, or a stale response that may not be served;
- ``store_fresh``: the response is fresh and may be stored and reused;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window (RFC 5861), so it may be served while it is
  revalidated.  ``must-revalidate`` forbids this, as do ``proxy-revalidate``
  and ``s-maxage`` in a shared cache.

Directive names are case-insensitive, unknown directives are ignored and the
first occurrence of a repeated directive wins.  A negative or non-integer
``max-age``, ``s-maxage`` or ``stale-while-revalidate`` never raises: its value
is discarded and its name is listed in :attr:`CacheControl.malformed`.  A
response whose applicable ``max-age`` or ``s-maxage`` is malformed is treated as
stale.  The field-name forms ``no-cache="..."`` and ``private="..."`` are
conservatively applied to the whole response.  No heuristic freshness is used,
and ``immutable`` is reported but does not override any other directive.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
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
MAX_DELTA_SECONDS = 2**31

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
# One list member: commas inside a quoted argument do not split it, while an
# unterminated quote is read literally so later directives are not swallowed.
_MEMBER_RE = re.compile(r'(?:=[ \t]*"(?:[^"\\]|\\.)*"|[^,])+')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """The recognised directives of one ``Cache-Control`` header.

    Delta-seconds fields are ``None`` when absent or malformed; ``malformed``
    holds the lowercased names of the malformed ones in header order.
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
    malformed: tuple[str, ...] = ()


class CacheAction(str, Enum):
    """What a cache may do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen by :func:`decide`, with the numbers behind it."""

    action: CacheAction
    freshness_lifetime: float
    current_age: float
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` if it is not ``1*DIGIT``."""
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Check the length first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header.

    ``header`` is one field value, several field lines, or ``None`` when the
    header is absent.  Raises :class:`TypeError` for any other input.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")
    if not all(isinstance(line, str) for line in lines):
        raise TypeError("header lines must be strings")

    values: dict[str, int | bool | None] = {}
    malformed: list[str] = []
    for line in lines:
        for member in _MEMBER_RE.findall(line):
            name, _, argument = member.partition("=")
            name = name.strip().lower()
            if name in _FLAG_DIRECTIVES:
                values[_FLAG_DIRECTIVES[name]] = True
            elif name in _DELTA_DIRECTIVES and _DELTA_DIRECTIVES[name] not in values:
                argument = argument.strip()
                if len(argument) >= 2 and argument[0] == argument[-1] == '"':
                    argument = argument[1:-1]
                seconds = _delta_seconds(argument)
                values[_DELTA_DIRECTIVES[name]] = seconds
                if seconds is None:
                    malformed.append(name)
    return CacheControl(**values, malformed=tuple(malformed))


def _check_time(name: str, value: float) -> None:
    """Raise unless ``value`` is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires_value: float | None = None,
    date_value: float | None = None,
) -> float:
    """Return how many seconds ``response`` stays fresh (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``; then ``max-age`` applies; then
    ``expires_value - date_value`` (the ``Expires`` and ``Date`` headers as
    epoch seconds, never negative).  Without any of these the result is 0.
    """
    if expires_value is not None:
        _check_time("expires_value", expires_value)
    if date_value is not None:
        _check_time("date_value", date_value)
    if shared and (response.s_maxage is not None or "s-maxage" in response.malformed):
        return response.s_maxage or 0
    if response.max_age is not None or "max-age" in response.malformed:
        return response.max_age or 0
    if expires_value is not None and date_value is not None:
        return max(0, expires_value - date_value)
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int | str | None = None,
) -> float:
    """Return the age in seconds of a stored response (RFC 9111 section 4.2.3).

    Times are epoch seconds and negative intervals count as 0.  ``age_value``
    is the ``Age`` header; a negative or non-integer one is ignored.
    """
    for name, value in (
        ("date_value", date_value),
        ("request_time", request_time),
        ("response_time", response_time),
        ("now", now),
    ):
        _check_time(name, value)
    age_header = None if age_value is None else _delta_seconds(str(age_value).strip())
    apparent_age = max(0, response_time - date_value)
    corrected_age_value = (age_header or 0) + max(0, response_time - request_time)
    return max(apparent_age, corrected_age_value) + max(0, now - response_time)


def decide(
    response: str | Iterable[str] | None,
    request: str | Iterable[str] | None = None,
    *,
    age: float,
    shared: bool,
    expires_value: float | None = None,
    date_value: float | None = None,
) -> CacheDecision:
    """Decide what a cache may do with a response that is ``age`` seconds old.

    ``response`` and ``request`` are ``Cache-Control`` header values, ``shared``
    selects shared or private cache rules, and the remaining arguments are as in
    :func:`freshness_lifetime`.  A response is fresh while its lifetime exceeds
    its age, and may be served stale while its staleness is below
    ``stale-while-revalidate``.  Raises :class:`ValueError` for a negative or
    non-finite ``age``.
    """
    _check_time("age", age)
    if age < 0:
        raise ValueError("age must not be negative")
    res = parse_cache_control(response)
    req = parse_cache_control(request)
    lifetime = freshness_lifetime(
        res, shared=shared, expires_value=expires_value, date_value=date_value
    )

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if res.no_store or req.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and res.private:
        return result(CacheAction.BYPASS, "private response in a shared cache")
    if res.no_cache or req.no_cache:
        return result(CacheAction.REVALIDATE, "no-cache")
    if req.max_age is not None and age > req.max_age:
        return result(CacheAction.REVALIDATE, "older than the request max-age")
    if lifetime > age:
        return result(CacheAction.STORE_FRESH, "fresh")
    shared_forbids = res.proxy_revalidate or res.s_maxage is not None or "s-maxage" in res.malformed
    if res.must_revalidate or (shared and shared_forbids):
        return result(CacheAction.REVALIDATE, "stale and serving stale is forbidden")
    if res.stale_while_revalidate is not None and age - lifetime < res.stale_while_revalidate:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
