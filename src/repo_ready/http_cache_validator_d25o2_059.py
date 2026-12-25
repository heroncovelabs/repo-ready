"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
quoted values are accepted, and the first occurrence of a repeated directive
wins (RFC 9111 section 4.2.1). Age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; anything else is
ignored and its name recorded in ``CacheControl.malformed`` instead of raising.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3. ``decide`` combines them into one deterministic action:

- ``bypass``: ``no-store`` on either side, a ``private`` response in a shared
  cache, or an authorized request a shared cache may not answer;
- ``revalidate``: ``no-cache`` on either side, a request ``max-age`` the
  stored response is too old for, or a stale response past any
  ``stale-while-revalidate`` window;
- ``store_fresh``: the stored response is still fresh;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window.
"""

from __future__ import annotations

import math
import re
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

_DIGITS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one Cache-Control header."""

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
    """The action a cache should take and why."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def parse_delta_seconds(value: str) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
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
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; unknown directives are ignored."""
    ages: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for directive in _split_directives(header or ""):
        name, has_value, value = directive.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            if name in ages or name in malformed:
                continue
            seconds = parse_delta_seconds(value) if has_value else None
            if seconds is None:
                malformed.append(name)
            else:
                ages[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms (e.g. no-cache="Set-Cookie") are
            # treated as the unqualified directive, the more restrictive reading.
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds.

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. A malformed applicable directive, or none at all, yields 0
    so the response is treated as stale (no heuristic freshness is applied).
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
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
    age_value: float,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age in seconds per RFC 9111 section 4.2.3.

    All times are seconds since the epoch; ``age_value`` is the Age header.
    """
    for field, value in (
        ("age_value", age_value),
        ("date_value", date_value),
        ("request_time", request_time),
        ("response_time", response_time),
        ("now", now),
    ):
        _check_time(value, field)
    if response_time < request_time:
        raise ValueError("response_time must not precede request_time")
    if now < response_time:
        raise ValueError("now must not precede response_time")
    apparent_age = max(0, response_time - date_value)
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    return corrected_initial_age + (now - response_time)


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: float,
    shared: bool,
    has_authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle a request for a stored response."""
    _check_time(age, "age")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store directive present")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if shared and has_authorization and not (response.public or response.s_maxage is not None):
        return result(BYPASS, "authorized request without public or s-maxage")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")

    fresh = age < lifetime
    # RFC 8246: an immutable response is not revalidated while fresh.
    if request.max_age is not None and age > request.max_age and not (fresh and response.immutable):
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
