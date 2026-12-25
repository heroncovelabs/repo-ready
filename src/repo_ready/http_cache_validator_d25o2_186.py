"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record.  Directive names are matched case-insensitively
and unknown directives are ignored.  Delta-seconds directives (``max-age``,
``s-maxage``, ``stale-while-revalidate``) whose value is missing, negative or
not an integer are never raised as errors: the directive is dropped and its
name is listed in :attr:`CacheControl.malformed`.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by a
  shared cache;
- ``revalidate``: ``no-cache``, a stale response, or a request ``max-age``
  the stored response is older than;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window;
- ``store_fresh``: a fresh response that can be served from the cache.

Qualified forms such as ``private="Set-Cookie"`` or ``no-cache="Set-Cookie"``
are treated conservatively as their unqualified directive.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are capped at 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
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
    """Directives parsed from one ``Cache-Control`` header value."""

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
    """What a cache should do with a stored response, and why."""

    action: str
    reason: str
    freshness_lifetime: int
    age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the non-negative integer in ``value``, or ``None`` if malformed.

    Surrounding double quotes are tolerated; values above
    :data:`MAX_DELTA_SECONDS` are capped to it.
    """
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
    return parts


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header.

    When a delta-seconds directive appears more than once with conflicting
    values it is treated as malformed, as RFC 9111 section 4.2.1 advises.
    """
    if not header:
        return CacheControl()
    deltas: dict[str, int | None] = {}
    flags: dict[str, bool] = {}
    malformed: list[str] = []
    for part in _split_directives(header):
        name, has_value, value = part.partition("=")
        name = name.strip().lower()
        if name in _FLAG_DIRECTIVES:
            flags[_FLAG_DIRECTIVES[name]] = True
        elif name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value if has_value else None)
            field = _DELTA_DIRECTIVES[name]
            if seconds is None or deltas.get(field, seconds) != seconds:
                if name not in malformed:
                    malformed.append(name)
                seconds = None
            deltas[field] = seconds
    return CacheControl(**deltas, **flags, malformed=tuple(malformed))


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without a usable directive the lifetime is ``0``,
    so the response is stale and must be revalidated.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age_header: str | int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are POSIX timestamps.  ``request_time`` defaults to
    ``response_time`` and ``date`` (the ``Date`` header) to no apparent age.
    A malformed ``Age`` header is ignored.
    """
    if request_time is None:
        request_time = response_time
    if isinstance(age_header, int) and not isinstance(age_header, bool):
        age_value = age_header if age_header >= 0 else 0
    else:
        age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored ``response`` of the given ``age``.

    Rules are applied in a fixed order so the result is deterministic:
    ``no-store``, then ``private`` in a shared cache, then ``no-cache``, then
    freshness.  A fresh ``immutable`` response is served even when the
    request asks for ``no-cache`` (RFC 8246).
    """
    lifetime = freshness_lifetime(response, shared=shared)

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return verdict(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return verdict(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return verdict(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return verdict(REVALIDATE, "response is older than the request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")

    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return verdict(SERVE_STALE, "stale response is within stale-while-revalidate")
    return verdict(REVALIDATE, "response is stale")
