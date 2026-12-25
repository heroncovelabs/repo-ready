"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Implements the parts of RFC 9111 (HTTP Caching) needed to answer "may this
stored response be served?":

* :func:`parse_cache_control` parses a request or response ``Cache-Control``
  field value.  Directive names are case-insensitive, quoted arguments are
  accepted, unknown directives are ignored and the first occurrence of a
  repeated directive wins (§4.2.1).  Delta-seconds arguments that are missing,
  negative or not integers are recorded in :attr:`CacheControl.invalid`
  instead of raising.
* :func:`freshness_lifetime` and :func:`current_age` follow §4.2.1 and §4.2.3.
  Invalid freshness directives make a response stale, as §4.2.1 recommends.
* :func:`decide` combines them into a :class:`CacheAction` for a shared or
  private cache, honouring ``stale-while-revalidate`` (RFC 5861) and
  ``immutable`` (RFC 8246).  Heuristic freshness (§4.2.2) is not applied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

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

# RFC 9111 §1.2.2: delta-seconds larger than 2**31 are treated as 2**31.
MAX_DELTA_SECONDS = 2**31

# One comma-separated directive; commas inside quoted strings do not split.
_DIRECTIVE_RE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*"?)+')
_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


class CacheAction(StrEnum):
    """What a cache should do with a stored response for the current request."""

    STORE_FRESH = "store_fresh"  # serve the stored response, it is fresh
    REVALIDATE = "revalidate"  # validate with the origin before serving
    SERVE_STALE = "serve_stale"  # serve stale now, revalidate in the background
    BYPASS = "bypass"  # do not store or serve from the cache


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one ``Cache-Control`` field value."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    # Names of delta-seconds directives whose argument was missing or malformed.
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action together with the values it was based on."""

    action: CacheAction
    freshness_lifetime: float
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse a delta-seconds value (``Age`` or a directive argument).

    Returns ``None`` for missing, negative or non-integer values; large values
    are capped at :data:`MAX_DELTA_SECONDS`.
    """
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; multiple field lines may be joined with ``,``."""
    fields: dict[str, Any] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _DIRECTIVE_RE.findall(header or ""):
        name, has_argument, argument = directive.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(argument) if has_argument else None
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return the response's freshness lifetime in seconds (RFC 9111 §4.2.1).

    ``s-maxage`` overrides ``max-age`` in shared caches, and ``max-age``
    overrides ``Expires - Date`` (both given as POSIX timestamps).  A malformed
    directive that would have applied yields ``0`` so the response is stale.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0.0, expires - date)
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
) -> float:
    """Return the stored response's current age in seconds (RFC 9111 §4.2.3).

    ``date_value`` is the ``Date`` header, ``request_time`` and
    ``response_time`` bracket the exchange that produced the stored response
    and ``age_value`` is its parsed ``Age`` header; times are POSIX timestamps.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: float,
    expires: float | None = None,
    date: float | None = None,
    authorization: bool = False,
) -> CacheDecision:
    """Choose how a shared or private cache handles a stored response.

    ``age`` is the response's :func:`current_age`; ``expires`` and ``date`` are
    passed to :func:`freshness_lifetime`.  ``authorization`` tells whether the
    request carried an ``Authorization`` header (RFC 9111 §3.5).  Rules apply
    in order: ``no-store`` and storage restrictions bypass the cache,
    ``no-cache`` forces revalidation, a fresh ``immutable`` response is served
    regardless of the request's ``max-age``, a request ``max-age`` (treated as
    ``0`` when malformed) caps the acceptable age, and a stale response is
    served within its ``stale-while-revalidate`` window unless
    ``must-revalidate`` is set.
    """
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in a shared cache")
    if (
        shared
        and authorization
        and not (response.public or response.must_revalidate or response.s_maxage is not None)
    ):
        return result(CacheAction.BYPASS, "authorized request in a shared cache")
    if request.no_cache or response.no_cache:
        return result(CacheAction.REVALIDATE, "no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(CacheAction.STORE_FRESH, "fresh immutable response")
    max_age = 0 if "max-age" in request.invalid else request.max_age
    if max_age is not None and age > max_age:
        return result(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")

    window = response.stale_while_revalidate
    if window is not None and age - lifetime < window and not response.must_revalidate:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
