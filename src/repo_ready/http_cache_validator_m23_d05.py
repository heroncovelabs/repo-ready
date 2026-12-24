"""Parse HTTP Cache-Control headers and decide how a cache should act (RFC 9111).

Pure standard library and clock free: every time is passed in as integer
seconds.  :func:`parse_cache_control` reads a request or response header,
:func:`compute_freshness_lifetime` and :func:`compute_current_age` follow
RFC 9111 sections 4.2.1 and 4.2.3, and :func:`decide_cache_action` returns one
of these actions, checking the rules in this order:

- ``bypass``: the request or response says ``no-store``, or the response is
  ``private`` and the cache is shared;
- ``revalidate``: the request or response says ``no-cache``, or the response is
  older than the request's ``max-age`` (ignored for a fresh ``immutable``
  response, RFC 8246);
- ``store_fresh``: the freshness lifetime exceeds the current age;
- ``serve_stale``: the response has been stale for no longer than a positive
  ``stale-while-revalidate`` window (RFC 5861), and neither
  ``must-revalidate`` nor, for a shared cache, ``proxy-revalidate`` or
  ``s-maxage`` forbids serving it;
- ``revalidate``: otherwise.

Malformed delta-seconds never raise.  The directive is listed in
:attr:`CacheDirectives.invalid` and its value is ``None``.  A malformed
response ``max-age`` (or ``s-maxage`` in a shared cache) makes the response
stale; other malformed values are ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheDecision",
    "CacheDirectives",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide_cache_action",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

#: Larger delta-seconds values are capped to this (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
# One list member: commas inside a closed quoted string do not split it, and an
# unterminated quote is an ordinary character so later directives are not lost.
_MEMBER_RE = re.compile(r'(?:[^,"]|"(?:\\.|[^"\\])*"|")+')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheDirectives:
    """The recognised directives of one Cache-Control header.

    ``invalid`` names, in header order, the directives whose delta-seconds
    value was missing, negative or not an integer.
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
    """An action, why it was chosen, and the numbers it was based on."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` if malformed."""
    if not _DIGITS_RE.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # The length check keeps int() away from arbitrarily long input.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheDirectives:
    """Parse a request or response Cache-Control header value.

    Names are case-insensitive, values may be quoted, unknown directives are
    ignored and the first occurrence of a repeated directive wins.  Join
    repeated header lines with commas first.  ``None`` means no header.

    Raises:
        TypeError: if ``header`` is neither a string nor ``None``.
    """
    if header is None:
        return CacheDirectives()
    if not isinstance(header, str):
        raise TypeError("header must be a str or None")
    found: dict[str, str] = {}
    for member in _MEMBER_RE.findall(header):
        name, _, value = member.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        found.setdefault(name.strip().lower(), value)
    seconds = {
        name: _delta_seconds(value)
        for name, value in found.items()
        if name in _SECONDS_DIRECTIVES
    }
    return CacheDirectives(
        max_age=seconds.get("max-age"),
        s_maxage=seconds.get("s-maxage"),
        stale_while_revalidate=seconds.get("stale-while-revalidate"),
        no_cache="no-cache" in found,
        no_store="no-store" in found,
        immutable="immutable" in found,
        private="private" in found,
        public="public" in found,
        must_revalidate="must-revalidate" in found,
        proxy_revalidate="proxy-revalidate" in found,
        invalid=tuple(name for name, value in seconds.items() if value is None),
    )


def _require_seconds(name: str, value: int) -> None:
    """Raise unless ``value`` is a non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must not be negative")


def compute_freshness_lifetime(
    response: CacheDirectives,
    *,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> int:
    """Return how many seconds a response stays fresh.

    The first of these that is present applies: ``s-maxage`` (shared caches
    only), ``max-age``, then ``expires - date``.  A malformed directive that
    applies, or no information at all, gives 0.  No heuristic is used.

    Raises:
        TypeError: if ``expires`` or ``date`` is not an integer or ``None``.
        ValueError: if ``expires`` or ``date`` is negative.
    """
    for name, value in (("expires", expires), ("date", date)):
        if value is not None:
            _require_seconds(name, value)
    if shared and (response.s_maxage is not None or "s-maxage" in response.invalid):
        return response.s_maxage or 0
    if response.max_age is not None or "max-age" in response.invalid:
        return response.max_age or 0
    if expires is None or date is None:
        return 0
    return max(0, expires - date)


def compute_current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``request_time`` and ``response_time`` are when the request was sent and
    the response received, ``date`` is the Date header as epoch seconds and
    ``age_header`` is the raw Age header.  Only the first Age member counts; a
    malformed one is ignored.

    Raises:
        TypeError: if a time is not an integer.
        ValueError: if a time is negative, or ``request_time``,
            ``response_time`` and ``now`` are out of order.
    """
    _require_seconds("request_time", request_time)
    _require_seconds("response_time", response_time)
    _require_seconds("now", now)
    if date is not None:
        _require_seconds("date", date)
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    age_value = 0
    if age_header is not None:
        age_value = _delta_seconds(age_header.split(",")[0].strip()) or 0
    apparent_age = 0 if date is None else max(0, response_time - date)
    corrected_age = age_value + (response_time - request_time)
    return max(apparent_age, corrected_age) + (now - response_time)


def decide_cache_action(
    request_header: str | None,
    response_header: str | None,
    *,
    current_age: int,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache should do with a response.

    The rules and their order are listed in the module docstring.

    Raises:
        TypeError: if a header is not a string or ``None``, or a number is not
            an integer.
        ValueError: if a number is negative.
    """
    _require_seconds("current_age", current_age)
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = compute_freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, current_age)

    if request.no_store or response.no_store:
        return decide(BYPASS, "no-store")
    if shared and response.private:
        return decide(BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return decide(REVALIDATE, "no-cache")
    fresh = lifetime > current_age
    if (
        request.max_age is not None
        and current_age > request.max_age
        and not (fresh and response.immutable)
    ):
        return decide(REVALIDATE, "older than request max-age")
    if fresh:
        return decide(STORE_FRESH, "fresh")
    if response.must_revalidate or (
        shared
        and (
            response.proxy_revalidate
            or response.s_maxage is not None
            or "s-maxage" in response.invalid
        )
    ):
        return decide(REVALIDATE, "stale and must be revalidated")
    window = response.stale_while_revalidate
    if window and current_age - lifetime <= window:
        return decide(SERVE_STALE, "within stale-while-revalidate")
    return decide(REVALIDATE, "stale")
