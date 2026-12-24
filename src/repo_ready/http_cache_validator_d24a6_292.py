"""Parse ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111, with ``stale-while-revalidate``
(RFC 5861) and ``immutable`` (RFC 8246).  All times are plain numbers of
seconds supplied by the caller; the module never reads a clock.

Parsing
-------
:func:`parse_cache_control` serves request and response headers alike.
Directive names are case-insensitive, unknown directives are ignored and the
first occurrence of a repeated directive wins.  Age directives must be ASCII
digits (optionally quoted).  A negative, non-integer or missing value is never
raised as an error: the field stays ``None`` and the directive name is listed
in :attr:`CacheControl.invalid`.  Values above :data:`MAX_DELTA_SECONDS` are
capped to it.

Decisions
---------
:func:`decide_cache_action` returns one of :data:`ACTIONS`, applying the first
rule that matches:

1. ``no-store`` on either side: ``bypass``;
2. ``private`` response in a shared cache: ``bypass``;
3. ``no-cache`` on either side: ``revalidate``;
4. request ``max-age`` exceeded (``max-age=0`` always counts as exceeded,
   except for a fresh ``immutable`` response): ``revalidate``;
5. response still fresh: ``store_fresh``;
6. stale, inside the ``stale-while-revalidate`` window and serving stale is not
   prohibited: ``serve_stale``;
7. otherwise: ``revalidate``.

Serving stale is prohibited by ``must-revalidate``, by a request ``max-age``,
by an invalid applicable age directive and, in shared caches, by
``proxy-revalidate`` or ``s-maxage``.
"""

from __future__ import annotations

import math
import re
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
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Largest delta-seconds value kept (RFC 9111, section 1.2.2).
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
# A quoted string may hold commas; an unmatched quote is an ordinary character,
# so it cannot swallow the directives that follow it.
_MEMBER_RE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*"|")+')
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
    """The chosen action and the figures it was based on."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def _delta_seconds(value: str) -> int | None:
    """Return ``value`` as capped delta-seconds, or ``None`` if malformed."""
    if not _DIGITS_RE.fullmatch(value):
        return None
    digits = value.lstrip("0") or "0"
    # Checking the length first avoids converting arbitrarily long integers.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    ``None`` and ``""`` yield an empty :class:`CacheControl`.  Qualified forms
    such as ``private="Set-Cookie"`` are treated as the unqualified directive.

    Raises:
        TypeError: if ``header`` is neither a string nor ``None``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")

    directives: dict[str, str] = {}
    for member in _MEMBER_RE.findall(header):
        name, _, value = member.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
            value = re.sub(r"\\(.)", r"\1", value[1:-1])
        if name:
            directives.setdefault(name, value)

    ages = {
        name: _delta_seconds(directives[name])
        for name in _AGE_DIRECTIVES
        if name in directives
    }
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in directives,
        no_store="no-store" in directives,
        immutable="immutable" in directives,
        private="private" in directives,
        public="public" in directives,
        must_revalidate="must-revalidate" in directives,
        proxy_revalidate="proxy-revalidate" in directives,
        invalid=tuple(
            name for name in directives if name in ages and ages[name] is None
        ),
    )


def _seconds(value: object, name: str) -> float:
    """Return ``value`` if it is a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _coerce(header: str | CacheControl | None) -> CacheControl:
    if isinstance(header, CacheControl):
        return header
    return parse_cache_control(header)


def freshness_lifetime(
    response: str | CacheControl | None,
    *,
    shared: bool,
    date_value: float | None = None,
    expires_value: float | None = None,
) -> float:
    """Return how many seconds a response stays fresh (RFC 9111, 4.2.1).

    ``s-maxage`` (shared caches only) overrides ``max-age``, which overrides
    ``expires_value - date_value``.  A malformed applicable directive makes the
    response stale (``0``), as does the absence of any freshness information;
    no heuristic freshness is applied.

    Raises:
        TypeError: if an argument has the wrong type.
        ValueError: if a time is not finite.
    """
    control = _coerce(response)
    if date_value is not None:
        _seconds(date_value, "date_value")
    if expires_value is not None:
        _seconds(expires_value, "expires_value")

    if shared:
        if "s-maxage" in control.invalid:
            return 0
        if control.s_maxage is not None:
            return control.s_maxage
    if "max-age" in control.invalid:
        return 0
    if control.max_age is not None:
        return control.max_age
    if date_value is not None and expires_value is not None:
        return max(0, expires_value - date_value)
    return 0


def current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date_value: float | None = None,
    age_value: int | str | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111, 4.2.3).

    ``age_value`` is the ``Age`` header.  Only its first list member is used and
    a malformed or negative one is ignored.  Without ``date_value`` the
    apparent age is ``0``.  Negative intervals caused by clock skew count as
    ``0``.

    Raises:
        TypeError: if a time is not a number, or ``age_value`` is not an
            integer, string or ``None``.
        ValueError: if a time is not finite.
    """
    _seconds(now, "now")
    _seconds(request_time, "request_time")
    _seconds(response_time, "response_time")
    apparent_age: float = 0
    if date_value is not None:
        apparent_age = max(0, response_time - _seconds(date_value, "date_value"))

    age = 0
    if isinstance(age_value, str):
        parsed = _delta_seconds(age_value.split(",")[0].strip())
        age = 0 if parsed is None else parsed
    elif isinstance(age_value, int) and not isinstance(age_value, bool):
        age = min(max(age_value, 0), MAX_DELTA_SECONDS)
    elif age_value is not None:
        raise TypeError("age_value must be an integer, string or None")

    corrected_age = age + max(0, response_time - request_time)
    resident_time = max(0, now - response_time)
    return max(apparent_age, corrected_age) + resident_time


def decide_cache_action(
    response: str | CacheControl | None,
    request: str | CacheControl | None = None,
    *,
    shared: bool,
    age: float = 0,
    date_value: float | None = None,
    expires_value: float | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache may do with a response.

    ``age`` is the response's current age, see :func:`current_age`.  The rules
    are listed in the module docstring.

    Raises:
        TypeError: if an argument has the wrong type.
        ValueError: if ``age`` is negative or a time is not finite.
    """
    if _seconds(age, "age") < 0:
        raise ValueError("age must not be negative")
    stored = _coerce(response)
    asked = _coerce(request)
    lifetime = freshness_lifetime(
        stored,
        shared=shared,
        date_value=date_value,
        expires_value=expires_value,
    )

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if stored.no_store or asked.no_store:
        return decision(BYPASS, "no-store forbids caching")
    if shared and stored.private:
        return decision(BYPASS, "private response in a shared cache")
    if stored.no_cache or asked.no_cache:
        return decision(REVALIDATE, "no-cache requires validation")

    fresh = age < lifetime
    limit = asked.max_age
    if limit is not None:
        reload_of_immutable = limit == 0 and stored.immutable and fresh
        if not reload_of_immutable and (limit == 0 or age > limit):
            return decision(REVALIDATE, "request max-age exceeded")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")

    prohibited = (
        stored.must_revalidate
        or limit is not None
        or "max-age" in stored.invalid
        or (
            shared
            and (
                stored.proxy_revalidate
                or stored.s_maxage is not None
                or "s-maxage" in stored.invalid
            )
        )
    )
    window = stored.stale_while_revalidate
    if not prohibited and window is not None and age < lifetime + window:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
