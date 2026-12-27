"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, quoted values are unquoted, and when a directive repeats
only its first occurrence counts (RFC 9111 section 4.2.1). Age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
``delta-seconds``: a missing, negative, fractional or non-numeric value is
never raised as an error; the directive is left unset and its name is listed
in ``CacheControl.malformed``.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``evaluate`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window (RFC 5861);
- ``revalidate``: anything else, including ``no-cache`` and responses whose
  freshness information is malformed (treated as stale, as RFC 9111
  encourages).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2^31.
_MAX_DELTA_SECONDS = 2**31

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
    """Parsed Cache-Control directives; unset age directives are ``None``."""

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
    """The action a cache should take for a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is not one."""
    if value is None or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if char == "\\" and not escaped:
                escaped = True
                continue
            result.append(char)
            escaped = False
        return "".join(result)
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; ``None`` or ``""`` yields no directives."""
    fields: dict[str, object] = {}
    seen: set[str] = set()
    malformed: list[str] = []
    for part in _split_directives(header or ""):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value.strip()) if sep else None)
            if seconds is None:
                malformed.append(name)
            else:
                fields[_AGE_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-qualified forms such as no-cache="Set-Cookie" are honoured
            # as the unqualified directive, the conservative reading.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, malformed=tuple(malformed))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``date`` and ``expires`` are the response's Date and Expires headers as
    epoch seconds. Malformed freshness directives, or no freshness
    information at all, give a lifetime of 0, i.e. the response is stale.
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
    if date is not None and expires is not None:
        return max(0, math.floor(expires - date))
    return 0


def _check_time(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return value


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int = 0,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    All times are epoch seconds; ``age`` is the parsed Age header value.
    """
    request_time = _check_time(request_time, "request_time")
    response_time = _check_time(response_time, "response_time")
    now = _check_time(now, "now")
    age = _check_time(age, "age")
    apparent_age = max(0, response_time - _check_time(date, "date")) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def _coerce(directives: CacheControl | str | None) -> CacheControl:
    if isinstance(directives, CacheControl):
        return directives
    return parse_cache_control(directives)


def evaluate(
    response: CacheControl | str | None,
    request: CacheControl | str | None = None,
    *,
    current_age: float,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should handle a stored response."""
    current_age = _check_time(current_age, "current_age")
    response_cc = _coerce(response)
    request_cc = _coerce(request)
    lifetime = freshness_lifetime(response_cc, shared=shared, date=date, expires=expires)

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response_cc.no_store or request_cc.no_store:
        return decide(BYPASS, "no-store forbids storing the response")
    if shared and response_cc.private:
        return decide(BYPASS, "private responses must not be stored by a shared cache")
    if response_cc.no_cache:
        return decide(REVALIDATE, "response no-cache requires revalidation")

    fresh = current_age < lifetime
    if fresh and response_cc.immutable:
        return decide(STORE_FRESH, "fresh immutable response is served without revalidation")
    if request_cc.no_cache:
        return decide(REVALIDATE, "request no-cache requires revalidation")
    if request_cc.max_age is not None and current_age > request_cc.max_age:
        return decide(REVALIDATE, "response is older than the request max-age")
    if fresh:
        return decide(STORE_FRESH, "response is fresh")
    swr = response_cc.stale_while_revalidate
    if swr is not None and current_age - lifetime <= swr:
        return decide(SERVE_STALE, "stale response is within stale-while-revalidate")
    return decide(REVALIDATE, "response is stale")
