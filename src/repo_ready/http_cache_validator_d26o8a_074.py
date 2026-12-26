"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, arguments may be tokens or quoted strings, and the first
occurrence of a duplicated directive wins (RFC 9111 section 4.2.1).
Malformed delta-seconds (negative, fractional, missing or non-numeric) never
raise: the directive is recorded in ``CacheControl.errors`` and its value is
left as ``None``.

``decide`` combines both headers with the computed ages and returns one of
four deterministic actions:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by
  a shared cache; ``no-store`` takes precedence over every other directive;
- ``revalidate``: ``no-cache`` on either side, malformed freshness
  information (treated as stale, as RFC 9111 section 4.2.1 encourages), a
  request ``max-age`` the stored response exceeds, or a stale response
  outside its ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window;
- ``store_fresh``: a fresh response that can be stored and served as is.

A fresh ``immutable`` response ignores request ``no-cache`` and ``max-age``
(RFC 8246). Heuristic freshness and ``Expires`` are not considered, so a
response without explicit freshness has a lifetime of zero. Only the Python
standard library is used.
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
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to freshness decisions."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: tuple[str, ...] = ()

    def has_error(self, directive: str) -> bool:
        """Return whether ``directive`` was present with a malformed value."""
        prefix = f"{directive}:"
        return any(error.startswith(prefix) for error in self.errors)


@dataclass(frozen=True)
class CacheDecision:
    """The chosen cache action together with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: float
    reasons: tuple[str, ...]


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
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(raw: str | None) -> int | None:
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")

    deltas: dict[str, int] = {}
    seen: set[str] = set()
    flags: set[str] = set()
    errors: list[str] = []
    for directive in _split_directives(header):
        name, sep, raw = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in seen:
                continue
            seen.add(name)
            value = _parse_delta_seconds(raw if sep else None)
            if value is None:
                shown = raw.strip() if sep else ""
                errors.append(f"{name}: invalid delta-seconds {shown!r}")
            else:
                deltas[name] = value
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. no-cache="Set-Cookie") are treated as
            # the unqualified, more restrictive directive.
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
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. A malformed governing directive makes the response stale.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if _malformed_freshness(response, shared=shared):
        return 0
    return response.max_age if response.max_age is not None else 0


def _malformed_freshness(response: CacheControl, *, shared: bool) -> bool:
    """Return whether the directive governing freshness was malformed."""
    if shared and response.s_maxage is not None:
        return False
    if shared and response.has_error("s-maxage"):
        return True
    return response.has_error("max-age")


def _check_time(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: float = 0,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    All arguments are seconds; ``date``, ``request_time``, ``response_time``
    and ``now`` share one clock, and ``age_value`` is the ``Age`` header.
    """
    date = _check_time(date, "date")
    request_time = _check_time(request_time, "request_time")
    response_time = _check_time(response_time, "response_time")
    now = _check_time(now, "now")
    age_value = max(0.0, _check_time(age_value, "age_value"))

    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    age: float,
) -> CacheDecision:
    """Choose the cache action for a stored response of current ``age``."""
    age = max(0.0, _check_time(age, "age"))
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, *reasons: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reasons)

    if response.no_store or request.no_store:
        side = "response" if response.no_store else "request"
        return result(BYPASS, f"{side} no-store forbids storing")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    if _malformed_freshness(response, shared=shared):
        return result(REVALIDATE, "malformed freshness directive; treated as stale")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "response is older than request max-age")
    if fresh:
        return result(STORE_FRESH, f"age {age:g}s is within lifetime {lifetime}s")

    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "stale response is within stale-while-revalidate")
    return result(REVALIDATE, f"age {age:g}s exceeds lifetime {lifetime}s")
