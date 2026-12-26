"""Parse ``Cache-Control`` headers and decide how a cache should reuse a response.

Pure standard library, following RFC 9111, plus ``stale-while-revalidate``
(RFC 5861) and ``immutable`` (RFC 8246).  All times are caller-supplied whole
seconds on one scale (for example Unix time); no clock is read.

Parsing
-------
:func:`parse_cache_control` accepts one header value, several header lines or
``None``.  Directive names are case-insensitive, arguments may be tokens or
quoted strings, unknown directives are ignored and the first occurrence of a
repeated directive wins.  A delta-seconds argument must be ASCII digits; a
missing, negative or non-integer one leaves the field ``None`` and lists the
directive in :attr:`CacheControl.invalid`.  Values above
:data:`MAX_DELTA_SECONDS` are capped to it.

Freshness
---------
The lifetime is ``s-maxage`` (shared caches only), else ``max-age``, else
``Expires`` minus ``Date``, else ``0`` (no heuristic freshness).  A malformed
``s-maxage`` or ``max-age`` that would have applied makes the lifetime ``0``.
A response is fresh while its current age is below the lifetime.

Decision order
--------------
1. ``no-store`` (request or response): ``bypass``.
2. ``private`` response in a shared cache: ``bypass``.
3. ``no-cache`` (request or response): ``revalidate``.
4. Current age above the request ``max-age``: ``revalidate``.  A private cache
   ignores a request ``max-age=0`` for a fresh ``immutable`` response.
5. Fresh: ``store_fresh``.
6. Stale with ``must-revalidate``, a request ``max-age`` or, in a shared cache,
   ``proxy-revalidate`` or ``s-maxage``: ``revalidate``.
7. Stale by no more than a non-zero ``stale-while-revalidate``:
   ``serve_stale``.
8. Otherwise: ``revalidate``.
"""

from __future__ import annotations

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
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
]

#: Largest delta-seconds value (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

# A list member: quoted strings may hold commas; an unmatched quote is literal,
# so it cannot swallow the directives after it.
_MEMBER_RE = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_QUOTED_RE = re.compile(r'"((?:\\.|[^"\\])*)"')
_DIGITS_RE = re.compile(r"[0-9]+")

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


class CacheAction(str, Enum):
    """What a cache should do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``invalid`` holds the sorted names of delta-seconds directives whose
    argument was rejected.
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
    """The action for a response and the figures it was based on."""

    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` if malformed."""
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse the ``Cache-Control`` value(s) of a request or response.

    Raises :class:`TypeError` if ``header`` is not ``None``, a string or an
    iterable of strings.  Malformed header text never raises.
    """
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    elif isinstance(header, Iterable) and not isinstance(header, bytes):
        lines = list(header)
    else:
        raise TypeError("header must be a string, an iterable of strings or None")
    if not all(isinstance(line, str) for line in lines):
        raise TypeError("header lines must be strings")

    seconds: dict[str, int | None] = {}
    flags: set[str] = set()
    for line in lines:
        for member in _MEMBER_RE.findall(line):
            name, _, argument = member.partition("=")
            name = name.strip().lower()
            if name in _FLAG_DIRECTIVES:
                # A qualified no-cache/private is treated as unqualified.
                flags.add(name)
            elif name in _SECONDS_DIRECTIVES and name not in seconds:
                argument = argument.strip()
                quoted = _QUOTED_RE.fullmatch(argument)
                if quoted:
                    argument = re.sub(r"\\(.)", r"\1", quoted.group(1))
                seconds[name] = _delta_seconds(argument)

    return CacheControl(
        max_age=seconds.get("max-age"),
        s_maxage=seconds.get("s-maxage"),
        stale_while_revalidate=seconds.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(sorted(n for n, v in seconds.items() if v is None)),
    )


def _check_time(name: str, value: object) -> None:
    """Require ``value`` to be a non-negative integer number of seconds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must not be negative")


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: int | None = None,
    date_value: int | None = None,
) -> int:
    """Return the freshness lifetime of a response in seconds.

    Raises :class:`TypeError` for a non-integer time and :class:`ValueError`
    for a negative one, or if ``expires`` is needed but ``date_value`` is
    missing.
    """
    for name, value in (("expires", expires), ("date_value", date_value)):
        if value is not None:
            _check_time(name, value)
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is None:
        return 0
    if date_value is None:
        raise ValueError("date_value is required with expires")
    return max(0, expires - date_value)


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_value: int | str | None = None,
) -> int:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``age_value`` is the ``Age`` header; a negative or non-integer one is
    ignored.  Negative intervals caused by clock skew count as zero.  Raises
    :class:`TypeError` or :class:`ValueError` for a bad time argument, and
    :class:`TypeError` if ``age_value`` is not an int, string or ``None``.
    """
    _check_time("request_time", request_time)
    _check_time("response_time", response_time)
    _check_time("now", now)
    if date_value is not None:
        _check_time("date_value", date_value)

    age = 0
    if isinstance(age_value, str):
        age = _delta_seconds(age_value.strip()) or 0
    elif isinstance(age_value, int) and not isinstance(age_value, bool):
        age = min(max(0, age_value), MAX_DELTA_SECONDS)
    elif age_value is not None:
        raise TypeError("age_value must be an int, a string or None")

    apparent_age = 0 if date_value is None else max(0, response_time - date_value)
    corrected_age = age + max(0, response_time - request_time)
    return max(apparent_age, corrected_age) + max(0, now - response_time)


def evaluate_cache(
    response_header: str | Iterable[str] | None,
    request_header: str | Iterable[str] | None = None,
    *,
    shared: bool,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_value: int | str | None = None,
    expires: int | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should treat a response.

    ``expires`` without ``date_value`` is measured from ``response_time``.
    See the module docstring for the decision order and the errors of
    :func:`parse_cache_control` and :func:`current_age` for those raised.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date_value=date_value,
        age_value=age_value,
    )
    lifetime = freshness_lifetime(
        response,
        shared=shared,
        expires=expires,
        date_value=response_time if date_value is None else date_value,
    )

    def decide(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    fresh = age < lifetime
    if request.no_store or response.no_store:
        return decide(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return decide(CacheAction.BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return decide(CacheAction.REVALIDATE, "no-cache")
    immutable_reload = (
        not shared and fresh and response.immutable and request.max_age == 0
    )
    if request.max_age is not None and age > request.max_age and not immutable_reload:
        return decide(CacheAction.REVALIDATE, "request max-age exceeded")
    if fresh:
        return decide(CacheAction.STORE_FRESH, "fresh")

    shared_must_revalidate = shared and (
        response.proxy_revalidate
        or response.s_maxage is not None
        or "s-maxage" in response.invalid
    )
    if response.must_revalidate or shared_must_revalidate:
        return decide(CacheAction.REVALIDATE, "stale response must be revalidated")
    if request.max_age is not None:
        return decide(CacheAction.REVALIDATE, "request does not accept stale")
    window = response.stale_while_revalidate
    if window and age - lifetime <= window:
        return decide(CacheAction.SERVE_STALE, "stale-while-revalidate")
    return decide(CacheAction.REVALIDATE, "stale")
