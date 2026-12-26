"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively; the directives understood are ``max-age``, ``s-maxage``,
``no-cache``, ``no-store``, ``stale-while-revalidate``, ``immutable``,
``private`` and ``public``.  Unknown directives are ignored.

Delta-seconds values (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers.  A negative, fractional, missing or otherwise
malformed value never raises: the directive is recorded in
:attr:`CacheControl.invalid` and its value is left as ``None``.  Following
RFC 9111 section 4.2.1, a response with invalid freshness information is
treated as stale, and when a directive repeats, the first occurrence wins.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3, and ``decide`` combines them into one of four actions:

- ``bypass``: the response must not be stored or served from this cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the stored response must be validated with the origin;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``store_fresh``: the response is fresh and may be stored and served.

Only the Python standard library is used and every function is pure, so
identical inputs always yield identical decisions.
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
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
_MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``invalid``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` with the reasons that led to ``action``."""

    action: str
    freshness_lifetime: int
    current_age: int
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


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in invalid:
                continue
            seconds = _parse_delta_seconds(raw_value if sep else None)
            if seconds is None:
                invalid.append(name)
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
        invalid=tuple(invalid),
    )


def parse_age(header: str | None) -> int | None:
    """Parse an ``Age`` header (RFC 9111 section 5.1).

    A list-valued field uses its first member; an invalid value yields
    ``None`` so the caller ignores the field.
    """
    if header is None:
        return None
    return _parse_delta_seconds(header.split(",", 1)[0])


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``.  Invalid freshness
    directives make the response stale, and no explicit lifetime means 0.
    """
    relevant = ("s-maxage", "max-age") if shared else ("max-age",)
    if any(name in response.invalid for name in relevant):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age: int | None = None,
) -> int:
    """Current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch: ``date`` is the response ``Date``,
    ``request_time``/``response_time`` bracket the request, and ``age`` is the
    parsed ``Age`` header (``None`` when absent or invalid).
    """
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Choose a cache action for ``response`` at the given current ``age``.

    Precedence, most restrictive first: ``no-store`` and shared-cache
    ``private`` bypass the cache; response ``no-cache`` forces revalidation;
    a fresh response is served (``immutable`` lets it ignore request
    ``no-cache``/``max-age``); a stale one is served within its
    ``stale-while-revalidate`` window and revalidated otherwise.
    """
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, *reasons: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reasons)

    if response.no_store or request.no_store:
        side = "response" if response.no_store else "request"
        return result(BYPASS, f"{side} no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if "max-age" in request.invalid:
        return result(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    reasons = [f"response is stale (age {age}s >= lifetime {lifetime}s)"]
    reasons.extend(f"malformed {name}" for name in response.invalid)
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, *reasons, "within stale-while-revalidate window")
    return result(REVALIDATE, *reasons)
