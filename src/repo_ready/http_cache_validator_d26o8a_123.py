"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl`. Directive names are case-insensitive, quoted values
may contain commas, and the first occurrence of a repeated directive wins
(RFC 9111 section 4.2.1). Delta-seconds values that are negative, fractional
or otherwise not a plain integer are never raised as errors: the directive
is left unset and its name is recorded in :attr:`CacheControl.malformed`.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1
and 4.2.3. ``decide`` combines them into one of four actions, checked in
this order:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: response ``no-cache``; request ``no-cache`` (unless the
  stored response is fresh and ``immutable``); the age exceeds a request
  ``max-age``; or the response is stale and may not be served stale;
- ``store_fresh``: the stored response is fresh and can be served as is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, and neither ``must-revalidate`` nor
  (for shared caches) ``proxy-revalidate`` or ``s-maxage`` forbids it.

Invalid freshness information makes a response stale (lifetime 0), as
RFC 9111 section 4.2.1 recommends. ``Expires`` and heuristic freshness are
out of scope. Only the standard library is used and every function is pure.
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

# RFC 9111 section 1.2.2: larger delta-seconds values are capped to 2^31.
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
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; delta values are seconds or ``None``."""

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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if invalid.

    A single pair of surrounding double quotes is tolerated; values above
    :data:`MAX_DELTA_SECONDS` are capped to it.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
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
    """Parse a Cache-Control header value; never raises on bad input."""
    if not header:
        return CacheControl()
    fields: dict[str, object] = {}
    seen: set[str] = set()
    malformed: list[str] = []
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value if sep else None)
            if seconds is None:
                malformed.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Qualified forms such as private="Set-Cookie" still set the flag.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, malformed=tuple(malformed))  # type: ignore[arg-type]


def _as_cache_control(value: str | CacheControl | None) -> CacheControl:
    return value if isinstance(value, CacheControl) else parse_cache_control(value)


def freshness_lifetime(response: str | CacheControl | None, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``. A malformed
    applicable directive yields 0 so the response is treated as stale.
    """
    cc = _as_cache_control(response)
    if shared and (cc.s_maxage is not None or "s-maxage" in cc.malformed):
        return cc.s_maxage or 0
    return cc.max_age or 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch. ``date`` is the parsed ``Date``
    header (defaults to ``response_time``) and ``age`` the ``Age`` header,
    which is ignored when malformed.
    """
    if isinstance(age, int) and not isinstance(age, bool):
        age_value = age if age >= 0 else 0
    elif isinstance(age, str):
        age_value = parse_delta_seconds(age) or 0
    else:
        age_value = 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: str | CacheControl | None,
    response: str | CacheControl | None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle ``request`` given a stored ``response``.

    ``age`` is the stored response's current age in seconds, typically from
    :func:`current_age`; ``shared`` selects shared- versus private-cache rules.
    """
    req = _as_cache_control(request)
    res = _as_cache_control(response)
    lifetime = freshness_lifetime(res, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if res.no_store or req.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and res.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if res.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    if req.no_cache and not (fresh and res.immutable):
        return result(REVALIDATE, "request no-cache requires revalidation")
    if req.max_age is not None and age > req.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    staleness = age - lifetime
    window = res.stale_while_revalidate
    if window is None or staleness > window:
        return result(REVALIDATE, "response is stale")
    if res.must_revalidate:
        return result(REVALIDATE, "must-revalidate forbids serving stale")
    if shared and (res.proxy_revalidate or res.s_maxage is not None):
        return result(REVALIDATE, "shared cache may not serve stale under proxy-revalidate/s-maxage")
    return result(SERVE_STALE, "within stale-while-revalidate window")
