"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

The module is pure: callers supply every timestamp and age, so results are
deterministic and nothing reads the clock or the network.

Parsing is case-insensitive and never raises on malformed header text.  A
``max-age``, ``s-maxage`` or ``stale-while-revalidate`` value that is missing,
negative or not an integer is rejected: its field stays ``None`` and its name is
listed in :attr:`CacheControl.rejected`.  A rejected freshness directive makes
the response stale (RFC 9111 section 4.2.1).  When a directive is repeated, the
first occurrence wins.

:func:`decide` picks one :class:`CacheAction`, checking in this order:

1. ``no-store`` (request or response) -> ``bypass``;
2. ``private`` response in a shared cache -> ``bypass``;
3. ``no-cache`` (request or response) -> ``revalidate``;
4. current age above the request ``max-age`` -> ``revalidate`` (except a
   ``max-age=0`` reload of a fresh ``immutable`` response, RFC 8246);
5. fresh response -> ``store_fresh``;
6. stale but inside ``stale-while-revalidate`` (RFC 5861) -> ``serve_stale``,
   unless the request has ``max-age``, or the response has ``must-revalidate``,
   or, in a shared cache, ``proxy-revalidate`` or ``s-maxage``;
7. otherwise -> ``revalidate``.

Qualified forms such as ``private="Set-Cookie"`` are treated as unqualified,
which is the conservative reading.  No heuristic freshness is applied.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

MAX_DELTA_SECONDS = 2**31

_MEMBER_RE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*"|")+')
_DIGITS_RE = re.compile(r"[0-9]+")
_ESCAPE_RE = re.compile(r"\\(.)")

_FLAGS = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}
_SECONDS = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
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

    ``rejected`` holds the sorted names of delta-seconds directives whose value
    was malformed.  Unknown directives are ignored.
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
    rejected: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`, with the values it was based on."""

    action: CacheAction
    freshness_lifetime: float
    current_age: float
    reason: str


Header = str | Sequence[str] | None


def parse_delta_seconds(value: str) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed.

    Only ASCII digits (surrounding whitespace allowed) are accepted.  Values
    above :data:`MAX_DELTA_SECONDS` are capped to it (RFC 9111 section 1.2.2).
    """
    text = value.strip(" \t")
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: Header) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header.

    ``header`` is one field value, a sequence of field lines, or ``None``.
    Raises :class:`TypeError` for any other type.
    """
    if header is None:
        lines: Sequence[str] = ()
    elif isinstance(header, str):
        lines = (header,)
    elif isinstance(header, Sequence) and all(isinstance(line, str) for line in header):
        lines = header
    else:
        raise TypeError("header must be a str, a sequence of str, or None")

    values: dict[str, int | bool] = {}
    rejected: set[str] = set()
    for line in lines:
        for member in _MEMBER_RE.findall(line):
            name, _, argument = member.partition("=")
            name = name.strip(" \t").lower()
            if name in _FLAGS:
                values[_FLAGS[name]] = True
            elif name in _SECONDS:
                field = _SECONDS[name]
                if field in values or name in rejected:
                    continue
                seconds = parse_delta_seconds(_unquote(argument.strip(" \t")))
                if seconds is None:
                    rejected.add(name)
                else:
                    values[field] = seconds
    return CacheControl(rejected=tuple(sorted(rejected)), **values)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Precedence is ``s-maxage`` (shared caches only), then ``max-age``, then
    ``expires - date`` (never below zero), else zero.  A rejected directive at
    the applicable precedence level yields zero.  ``expires`` and ``date`` are
    epoch seconds.

    Raises :class:`ValueError` if ``expires`` is needed but ``date`` is
    ``None``, or a timestamp is negative or not finite, and :class:`TypeError`
    if a timestamp is not a number.
    """
    if expires is not None:
        _check_number("expires", expires)
    if date is not None:
        _check_number("date", date)
    if shared:
        if "s-maxage" in response.rejected:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.rejected:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is None:
        return 0
    if date is None:
        raise ValueError("date is required when expires determines freshness")
    return max(0, expires - date)


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | int | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``request_time``, ``response_time``, ``now`` and ``date`` are epoch seconds;
    negative intervals between them count as zero.  ``age`` is the ``Age``
    header: the first list member is used, and a negative or non-integer value
    is ignored.

    Raises :class:`ValueError` for a negative or non-finite timestamp and
    :class:`TypeError` for a timestamp that is not a number or an ``age`` that
    is not a str, int or ``None``.
    """
    _check_number("request_time", request_time)
    _check_number("response_time", response_time)
    _check_number("now", now)
    apparent_age: float = 0
    if date is not None:
        _check_number("date", date)
        apparent_age = max(0, response_time - date)

    age_value = 0
    if isinstance(age, str):
        age_value = parse_delta_seconds(age.split(",", 1)[0]) or 0
    elif isinstance(age, int) and not isinstance(age, bool):
        age_value = min(max(age, 0), MAX_DELTA_SECONDS)
    elif age is not None:
        raise TypeError("age must be a str, an int, or None")

    corrected_age = age_value + max(0, response_time - request_time)
    resident_time = max(0, now - response_time)
    return max(apparent_age, corrected_age) + resident_time


def decide(
    response: Header,
    request: Header = None,
    *,
    shared: bool,
    age: float,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Choose the cache action for a response; see the module docstring.

    ``response`` and ``request`` are ``Cache-Control`` headers, ``shared``
    selects shared-cache rules, and ``age`` is the current age in seconds (see
    :func:`current_age`).  A response is fresh while its lifetime exceeds its
    age.  Errors are those of :func:`parse_cache_control` and
    :func:`freshness_lifetime`; ``age`` is validated like a timestamp.
    """
    _check_number("age", age)
    res = parse_cache_control(response)
    req = parse_cache_control(request)
    lifetime = freshness_lifetime(res, shared=shared, expires=expires, date=date)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store or res.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and res.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if req.no_cache or res.no_cache:
        return result(CacheAction.REVALIDATE, "no-cache")

    fresh = lifetime > age
    immutable_reload = fresh and res.immutable and req.max_age == 0
    if req.max_age is not None and age > req.max_age and not immutable_reload:
        return result(CacheAction.REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")

    forbids_stale = (
        req.max_age is not None
        or res.must_revalidate
        or (shared and (res.proxy_revalidate or res.s_maxage is not None))
        or "max-age" in res.rejected
        or (shared and "s-maxage" in res.rejected)
    )
    window = res.stale_while_revalidate
    if not forbids_stale and window is not None and age - lifetime < window:
        return result(CacheAction.SERVE_STALE, "stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")


def _unquote(value: str) -> str:
    """Return the content of a quoted-string, or ``value`` unchanged."""
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return _ESCAPE_RE.sub(r"\1", value[1:-1])
    return value


def _check_number(name: str, value: float) -> None:
    """Raise unless ``value`` is a finite, non-negative int or float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if value < 0 or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{name} must be finite and non-negative")
