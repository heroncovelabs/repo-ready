"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
the first occurrence of a repeated directive wins, and unknown directives are
ignored. Age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; anything else is
recorded in ``CacheControl.malformed`` instead of raising, and large values are
capped at 2**31 seconds (RFC 9111 section 1.2.2).

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3. A malformed age directive that would determine the lifetime makes the
response stale (lifetime 0), as section 4.2.1 encourages.

``decide`` folds both headers into one deterministic action, checking rules in
this order:

1. ``bypass``: ``no-store`` on either side; a shared cache and a ``private``
   response; a shared cache and an authorized request whose response is
   neither ``public`` nor carries ``s-maxage`` (section 3.5).
2. ``revalidate``: the response has ``no-cache``.
3. ``store_fresh``: a fresh ``immutable`` response, even if the request asks
   for revalidation (RFC 8246).
4. ``revalidate``: the request has ``no-cache`` or a ``max-age`` the current
   age exceeds.
5. ``store_fresh``: the response is fresh.
6. ``serve_stale``: the response is stale but inside its
   ``stale-while-revalidate`` window (RFC 5861).
7. ``revalidate``: otherwise.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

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
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take and why."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def _parse_delta_seconds(value: str) -> int | None:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")
    fields: dict[str, Any] = {}
    malformed: set[str] = set()
    seen: set[str] = set()
    for part in _split_directives(header):
        name, _, value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(value.strip())
            if seconds is None:
                malformed.add(name)
            else:
                fields[_AGE_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, malformed=frozenset(malformed))


def parse_age(header: str | None) -> int | None:
    """Parse an ``Age`` header value; invalid values yield ``None``."""
    if header is None:
        return None
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")
    return _parse_delta_seconds(header.strip())


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Seconds a response stays fresh; ``s-maxage`` wins in shared caches."""
    if shared:
        if "s-maxage" in response.malformed:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def _check_time(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
) -> float:
    """Current age per RFC 9111 section 4.2.3, all times in epoch seconds.

    Negative response delays and resident times caused by clock skew are
    clamped to zero so the result is never negative.
    """
    date_value = _check_time(date_value, "date_value")
    request_time = _check_time(request_time, "request_time")
    response_time = _check_time(response_time, "response_time")
    now = _check_time(now, "now")
    age_value = _check_time(age_value, "age_value")
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: float,
    shared: bool,
    has_authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache should treat a stored response of the given age."""
    age = _check_time(age, "age")
    if age < 0:
        raise ValueError("age must be non-negative")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store:
        return result(BYPASS, "response has no-store")
    if request.no_store:
        return result(BYPASS, "request has no-store")
    if shared and response.private:
        return result(BYPASS, "shared cache cannot store a private response")
    if (
        shared
        and has_authorization
        and not (response.public or response.s_maxage is not None)
    ):
        return result(BYPASS, "authorized request without public or s-maxage")
    if response.no_cache:
        return result(REVALIDATE, "response has no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "response is fresh and immutable")
    if request.no_cache:
        return result(REVALIDATE, "request has no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
