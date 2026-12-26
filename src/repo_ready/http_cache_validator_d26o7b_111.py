"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861 /
RFC 8246 for ``stale-while-revalidate`` and ``immutable``.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header into a :class:`CacheControl`.  Directive names are matched
case-insensitively; unknown directives are ignored.  The age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) take delta-seconds,
a non-negative integer that may be written as a quoted string.  A missing,
negative or non-integer argument never raises: the directive is left unset
and its name is recorded in :attr:`CacheControl.malformed`.  Following
RFC 9111 section 4.2.1, a response whose governing freshness directive is
malformed is treated as stale.  Values larger than 2**31 are clamped to
2**31 (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3; times are seconds since the epoch.
:func:`decide` combines them into one of four :class:`CacheAction` values
for a shared or private cache:

``bypass``
    The response must not be stored or served from cache: ``no-store`` on
    the request or response, or ``private`` on a response held by a shared
    cache.  ``no-store`` takes precedence over every other directive.
``revalidate``
    The stored response must be validated with the origin first.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while revalidating in the background.
``store_fresh``
    The response is fresh and may be stored and served as is.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Optional, Union

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "immutable",
    "private",
    "public",
)
_DIRECTIVE_RE = re.compile(
    r"""\s*([^=,\s]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,]*?))?\s*(?:,|$)"""
)
_DIGITS_RE = re.compile(r"[0-9]+")


class CacheAction(str, enum.Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Directives of one ``Cache-Control`` header."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: float
    current_age: float
    reason: str


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return *value* as delta-seconds, or ``None`` when it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DIGITS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or ``""`` is empty."""
    ages: dict = {}
    flags: dict = {}
    malformed = set()
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name = match.group(1).lower()
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(match.group(2))
            if seconds is None:
                malformed.add(name)
            else:
                # Keep the first valid occurrence of a repeated directive.
                ages.setdefault(name, seconds)
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (no-cache="Set-Cookie") are treated as
            # applying to the whole response, which is the safe reading.
            flags[name] = True
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        must_revalidate=flags.get("must-revalidate", False),
        immutable=flags.get("immutable", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        malformed=frozenset(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    expires: Optional[float] = None,
    date: Optional[float] = None,
) -> float:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage``, then ``max-age``, then
    ``expires - date``.  A malformed directive at the deciding step yields
    ``0`` (stale).  Without any freshness information the lifetime is ``0``;
    no heuristic freshness is applied.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.malformed:
        return 0
    if expires is not None and date is not None:
        return max(0.0, expires - date)
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age: Optional[str] = None,
) -> float:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    *age* is the raw ``Age`` header; a malformed value counts as ``0``.
    """
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: Union[str, CacheControl, None],
    age: float,
    *,
    request: Union[str, CacheControl, None] = None,
    shared: bool = False,
    expires: Optional[float] = None,
    date: Optional[float] = None,
) -> CacheDecision:
    """Decide how a cache may use a response whose current age is *age*.

    *response* and *request* are ``Cache-Control`` header values or parsed
    :class:`CacheControl` objects.  *expires* and *date* are the response's
    ``Expires`` and ``Date`` as epoch seconds, used when no age directive
    applies.  Raises :class:`ValueError` for a negative *age*.
    """
    if age < 0:
        raise ValueError(f"age must be non-negative, got {age!r}")
    res = _as_cache_control(response)
    req = _as_cache_control(request)
    lifetime = freshness_lifetime(res, shared=shared, expires=expires, date=date)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store or res.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and res.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if res.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")
    if "max-age" in req.malformed:
        return result(CacheAction.REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return result(CacheAction.REVALIDATE, "older than request max-age")

    fresh = age < lifetime
    if req.no_cache and not (fresh and res.immutable):
        return result(CacheAction.REVALIDATE, "request no-cache")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")
    if res.must_revalidate:
        return result(CacheAction.REVALIDATE, "stale with must-revalidate")
    swr = res.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")


def _as_cache_control(value: Union[str, CacheControl, None]) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)
