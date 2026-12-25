"""Parse HTTP ``Cache-Control`` headers and decide how a cache should act.

Pure standard library, following RFC 9111 (with ``stale-while-revalidate``
from RFC 5861 and ``immutable`` from RFC 8246).  All times are caller-supplied
seconds on one common scale (for example Unix time), so results are
deterministic.

:func:`parse_cache_control` reads request and response headers alike.
Directive names are case-insensitive, unknown directives are ignored and the
first valid occurrence of an age directive wins.  An age directive whose value
is not a non-negative integer (bare or quoted) is ignored and listed in
:attr:`CacheControl.malformed`; values above :data:`MAX_DELTA_SECONDS` are
capped to it.  The field-name forms ``no-cache="..."`` and ``private="..."``
are treated as the unqualified directives.

:func:`evaluate_cache` picks one :class:`CacheAction`, by the first rule that
applies:

1. ``bypass``: ``no-store`` in the request or response, or a ``private``
   response in a shared cache.
2. ``revalidate``: ``no-cache`` in the request or response.
3. ``revalidate``: the request's ``max-age`` is 0 or below the current age.
   A private cache ignores this for a fresh ``immutable`` response.
4. ``store_fresh``: the current age is below the freshness lifetime.
5. ``serve_stale``: the response has been stale for fewer seconds than its
   ``stale-while-revalidate`` value, the request has no ``max-age``, and
   nothing forbids stale reuse (``must-revalidate``; in a shared cache also
   ``proxy-revalidate`` and ``s-maxage``).
6. ``revalidate``: otherwise.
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
    "compute_current_age",
    "compute_freshness_lifetime",
    "evaluate_cache",
    "parse_cache_control",
]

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
# A comma-separated item; commas inside a terminated quoted string do not split,
# and an unterminated quote is an ordinary character so later directives survive.
_ITEM = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_DIGITS = re.compile(r"[0-9]+")


class CacheAction(str, Enum):
    """What a cache should do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action and the figures it was based on."""

    action: CacheAction
    freshness_lifetime: float
    current_age: float
    reason: str


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as capped delta-seconds, or ``None`` if malformed."""
    if not _DIGITS.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    ``None`` means the header is absent.  Raises :class:`TypeError` for any
    other non-string.  Malformed content never raises.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")

    values: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for item in _ITEM.findall(header):
        name, _, value = item.partition("=")
        name = name.strip().lower()
        if name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name in _AGE_DIRECTIVES:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            seconds = _delta_seconds(value)
            if seconds is None:
                malformed.append(item.strip())
            else:
                values.setdefault(name, seconds)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        malformed=tuple(malformed),
    )


def _as_control(value: CacheControl | str | None) -> CacheControl:
    """Accept an already parsed header or parse a raw one."""
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def _check_time(name: str, value: float) -> None:
    """Raise unless ``value`` is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def compute_freshness_lifetime(
    response: CacheControl | str | None,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return how many seconds a response stays fresh.

    The first available of ``s-maxage`` (shared caches only), ``max-age`` and
    ``expires - date`` is used, else 0.  No heuristic freshness is applied.
    Raises :class:`TypeError` or :class:`ValueError` for a non-numeric or
    non-finite ``expires`` or ``date``.
    """
    control = _as_control(response)
    for name, value in (("expires", expires), ("date", date)):
        if value is not None:
            _check_time(name, value)
    if shared and control.s_maxage is not None:
        return control.s_maxage
    if control.max_age is not None:
        return control.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def compute_current_age(
    *,
    response_time: float,
    now: float,
    request_time: float | None = None,
    date: float | None = None,
    age: int | str | None = None,
) -> float:
    """Return the current age of a response (RFC 9111 section 4.2.3).

    ``request_time`` and ``date`` default to ``response_time``.  ``age`` is the
    ``Age`` header; only its first list member is read, and a negative or
    non-integer value counts as 0.  Raises :class:`TypeError` for non-numeric
    times and :class:`ValueError` for non-finite times or unless
    ``request_time <= response_time <= now``.
    """
    request_time = response_time if request_time is None else request_time
    date = response_time if date is None else date
    for name, value in (
        ("response_time", response_time),
        ("now", now),
        ("request_time", request_time),
        ("date", date),
    ):
        _check_time(name, value)
    if not request_time <= response_time <= now:
        raise ValueError("times must satisfy request_time <= response_time <= now")

    age_value = None
    if isinstance(age, str):
        age_value = _delta_seconds(age.split(",")[0].strip())
    elif isinstance(age, int) and not isinstance(age, bool) and age >= 0:
        age_value = min(age, MAX_DELTA_SECONDS)

    apparent_age = max(0, response_time - date)
    corrected_age = (age_value or 0) + (response_time - request_time)
    return max(apparent_age, corrected_age) + (now - response_time)


def evaluate_cache(
    response: CacheControl | str | None,
    request: CacheControl | str | None = None,
    *,
    shared: bool,
    response_time: float,
    now: float,
    request_time: float | None = None,
    date: float | None = None,
    age: int | str | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide the cache action for a response, using the module's rules.

    ``response`` and ``request`` are ``Cache-Control`` values, raw or parsed.
    The other arguments are those of :func:`compute_current_age` and
    :func:`compute_freshness_lifetime`, with the same errors.
    """
    reply = _as_control(response)
    asked = _as_control(request)
    current_age = compute_current_age(
        response_time=response_time,
        now=now,
        request_time=request_time,
        date=date,
        age=age,
    )
    lifetime = compute_freshness_lifetime(
        reply,
        shared=shared,
        expires=expires,
        date=response_time if date is None else date,
    )

    def decide(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if reply.no_store or asked.no_store:
        return decide(CacheAction.BYPASS, "no-store")
    if shared and reply.private:
        return decide(CacheAction.BYPASS, "private response in shared cache")
    if reply.no_cache or asked.no_cache:
        return decide(CacheAction.REVALIDATE, "no-cache")

    fresh = current_age < lifetime
    keep_immutable = fresh and reply.immutable and not shared
    if asked.max_age is not None and not keep_immutable:
        if asked.max_age == 0 or current_age > asked.max_age:
            return decide(CacheAction.REVALIDATE, "request max-age exceeded")
    if fresh:
        return decide(CacheAction.STORE_FRESH, "fresh")

    stale_forbidden = reply.must_revalidate or (
        shared and (reply.proxy_revalidate or reply.s_maxage is not None)
    )
    window = reply.stale_while_revalidate
    if (
        window is not None
        and asked.max_age is None
        and not stale_forbidden
        and current_age - lifetime < window
    ):
        return decide(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decide(CacheAction.REVALIDATE, "stale")
