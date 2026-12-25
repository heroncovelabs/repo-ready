"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl`. Directive names are matched
case-insensitively, quoted values are unquoted, and when a directive repeats
only its first occurrence counts. Delta-second directives (``max-age``,
``s-maxage``, ``stale-while-revalidate``) must be non-negative integers;
anything else is recorded in :attr:`CacheControl.invalid` instead of raising.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3. ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache; the stored response must not be used;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating;
- ``revalidate``: the stored response must be validated with the origin.

Responses with invalid freshness information are treated as stale, as
RFC 9111 section 4.2.1 encourages. Only the Python standard library is used.
"""

from __future__ import annotations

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

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_DIGITS = re.compile(r"[0-9]+")


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; delta values are ``None`` when absent."""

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
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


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
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control field value; malformed input never raises."""
    seen: dict[str, str | None] = {}
    for part in _split_directives(header or ""):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if name and name not in seen:
            seen[name] = _unquote(raw_value.strip()) if sep else None

    deltas: dict[str, int | None] = {}
    invalid: set[str] = set()
    for name in _DELTA_DIRECTIVES:
        if name in seen:
            deltas[name] = parse_delta_seconds(seen[name])
            if deltas[name] is None:
                invalid.add(name)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in seen,
        no_store="no-store" in seen,
        immutable="immutable" in seen,
        private="private" in seen,
        public="public" in seen,
        must_revalidate="must-revalidate" in seen,
        proxy_revalidate="proxy-revalidate" in seen,
        invalid=frozenset(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    A shared cache prefers ``s-maxage`` over ``max-age``; both win over
    ``expires - date`` (epoch seconds). Invalid freshness information and
    missing explicit expiration yield ``0`` (no heuristic freshness).
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    age_header: str | None,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3.

    Times are epoch seconds. A malformed ``Age`` header is ignored.
    """
    age_value = parse_delta_seconds(age_header.strip() if age_header else None) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: int,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Choose the action for a stored response of the given current ``age``."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    age = max(0, age)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    window = response.stale_while_revalidate
    if not must_revalidate and window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
