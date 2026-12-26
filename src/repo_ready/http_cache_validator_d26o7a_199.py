"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively; unknown directives are ignored. Age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers (RFC 9111 section 1.2.2); malformed values are never
raised as errors but recorded in :attr:`CacheControl.malformed`.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache;
- ``revalidate``: ``no-cache``, a stale response, or a request ``max-age``
  the cached response is too old for;
- ``serve_stale``: a stale response still within its
  ``stale-while-revalidate`` window;
- ``store_fresh``: a fresh response that may be served from the cache.

Only the Python standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: tuple[str, ...] = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES: tuple[str, ...] = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; ``None`` means absent or malformed."""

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
    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a delta-seconds value, or ``None`` if it is not a non-negative integer."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` yields no directives.

    When a directive repeats, its first occurrence wins (RFC 9111 4.2.1).
    """
    if header is None:
        return CacheControl()
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for part in _split_directives(header):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas:
                continue
            seconds = parse_delta_seconds(raw_value) if sep else None
            if seconds is None:
                malformed.append(name)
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
    """Freshness lifetime in seconds; ``s-maxage`` overrides ``max-age`` in shared caches.

    A malformed governing directive makes the response stale (lifetime 0), as
    does the absence of any explicit freshness information.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def _check_time(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return value


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
) -> float:
    """Current age in seconds per RFC 9111 section 4.2.3 (all times in epoch seconds)."""
    date = _check_time(date, "date")
    request_time = _check_time(request_time, "request_time")
    response_time = _check_time(response_time, "response_time")
    now = _check_time(now, "now")
    age_value = _check_time(age_value, "age_value")
    if response_time < request_time:
        raise ValueError("response_time must not precede request_time")
    if now < response_time:
        raise ValueError("now must not precede response_time")
    apparent_age = max(0.0, response_time - date)
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    return corrected_initial_age + (now - response_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: float,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored ``response`` of the given current ``age``.

    A request ``no-cache`` is honoured unless the response is fresh and
    ``immutable`` (RFC 8246); a response ``no-cache`` always forces revalidation.
    """
    age = _check_time(age, "age")
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store directive present")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    fresh = lifetime > age
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache requires revalidation")
    if fresh:
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "response older than request max-age")
        return result(STORE_FRESH, "response is fresh")
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
