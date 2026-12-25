"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively; delta-seconds values that are negative, non-integer or
empty are dropped and listed in ``CacheControl.malformed`` instead of raising.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache;
- ``revalidate``: ``no-cache``, or the response is stale beyond any
  ``stale-while-revalidate`` window;
- ``serve_stale``: stale, but still inside the ``stale-while-revalidate``
  window, so it may be served while revalidating in the background;
- ``store_fresh``: the stored response is fresh and may be served as is.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
_MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_DIRECTIVE = re.compile(
    r"""\s*([^\s=,]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,]*))?\s*(?:,|$)"""
)

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to freshness decisions.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are kept in ``malformed`` in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` with the numbers and reason behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header.

    The first occurrence of a repeated directive wins; unknown directives are
    ignored.
    """
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for match in _DIRECTIVE.finditer(header or ""):
        name = match.group(1).lower()
        if name in seen:
            continue
        seen.add(name)
        raw = match.group(2)
        if raw is not None and raw.startswith('"'):
            raw = raw[1:-1]
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(raw)
            if seconds is None:
                malformed.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``.  A malformed directive
    that would otherwise apply makes the response stale (lifetime ``0``), as
    does the absence of any explicit lifetime.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
    age_value: int = 0,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    All times are seconds since the epoch; ``age_value`` is the parsed ``Age``
    header (``0`` when absent).
    """
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given ``age``.

    Checks run in a fixed order so the result is deterministic: ``no-store``
    and shared-cache ``private`` bypass first, then ``no-cache`` forces
    revalidation, then freshness decides.  ``immutable`` responses ignore the
    request's ``no-cache`` and ``max-age`` while they are still fresh.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)
    fresh = age < lifetime

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store:
        return result(BYPASS, "response no-store")
    if request.no_store:
        return result(BYPASS, "request no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if "max-age" in request.malformed:
        return result(REVALIDATE, "malformed request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
