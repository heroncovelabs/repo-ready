"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861 /
RFC 8246 for ``stale-while-revalidate`` and ``immutable``.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header (a string, an iterable of header lines, or ``None``).  Directive names
are case-insensitive, commas inside quoted strings do not split directives,
and quoted delta-seconds values (``max-age="60"``) are accepted.  The
delta-seconds directives ``max-age``, ``s-maxage`` and
``stale-while-revalidate`` must be non-negative integers; a negative,
fractional, non-numeric, empty or conflicting duplicate value is never
raised as an error -- the directive is dropped and its name recorded in
:attr:`CacheControl.invalid`.  Values above :data:`MAX_DELTA_SECONDS` are
clamped to it (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  :func:`decide` combines them into one of four
deterministic actions, checked in this order:

``bypass``
    Do not use or store the response: ``no-store`` on the request or the
    response, or ``private`` on a response held by a shared cache.
``revalidate``
    Response ``no-cache``, request ``no-cache``, a request ``max-age`` the
    current age exceeds, or a stale response outside its
    ``stale-while-revalidate`` window.
``store_fresh``
    The response is fresh (``current_age < freshness_lifetime``).
``serve_stale``
    The response is stale but still within ``stale-while-revalidate``
    seconds of expiring; serve it while revalidating in the background.

A shared cache takes ``s-maxage`` over ``max-age``; a private cache ignores
``s-maxage``.  A response whose governing freshness directive was malformed
is treated as stale, as RFC 9111 section 4.2.1 recommends.  ``immutable``
and ``public`` are parsed and reported but do not change the action: a
request ``no-cache`` is honoured even for an immutable response.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

MAX_DELTA_SECONDS = 2147483648

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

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
    """The action a cache should take, with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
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


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header; never raises on malformed input."""
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    else:
        lines = [line for line in header if isinstance(line, str)]

    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    for line in lines:
        for directive in _split_directives(line):
            name, has_value, raw = directive.partition("=")
            name = name.strip().lower()
            if name in _DELTA_DIRECTIVES:
                seconds = parse_delta_seconds(raw) if has_value else None
                if seconds is None or deltas.get(name, seconds) != seconds:
                    invalid.add(name)
                else:
                    deltas[name] = seconds
            elif name in _FLAG_DIRECTIVES:
                # The qualified forms (no-cache="Set-Cookie") are treated as
                # the unqualified directive, the conservative reading.
                flags.add(name)

    for name in invalid:
        deltas.pop(name, None)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(sorted(invalid)),
    )


def _as_cache_control(value: str | Iterable[str] | CacheControl | None) -> CacheControl:
    return value if isinstance(value, CacheControl) else parse_cache_control(value)


def freshness_lifetime(response: str | Iterable[str] | CacheControl | None, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache uses ``s-maxage`` when present; otherwise ``max-age`` is
    used.  A malformed governing directive, or none at all, yields ``0``.
    """
    cc = _as_cache_control(response)
    if shared:
        if cc.s_maxage is not None:
            return cc.s_maxage
        if "s-maxage" in cc.invalid:
            return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    response_time: float,
    now: float,
    request_time: float | None = None,
    date_value: float | None = None,
    age_value: str | int | None = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  ``age_value`` is the ``Age`` header;
    a malformed or negative value is ignored (treated as ``0``).
    """
    if isinstance(age_value, int) and not isinstance(age_value, bool):
        age = age_value if age_value >= 0 else 0
    else:
        age = parse_delta_seconds(age_value) or 0
    request_time = response_time if request_time is None else request_time
    date_value = response_time if date_value is None else date_value

    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: str | Iterable[str] | CacheControl | None,
    *,
    age: int,
    shared: bool,
    request: str | Iterable[str] | CacheControl | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of ``age`` seconds."""
    res = _as_cache_control(response)
    req = _as_cache_control(request)
    age = max(0, age)
    lifetime = freshness_lifetime(res, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if res.no_store:
        return result("bypass", "response no-store")
    if req.no_store:
        return result("bypass", "request no-store")
    if shared and res.private:
        return result("bypass", "private response in a shared cache")
    if res.no_cache:
        return result("revalidate", "response no-cache")
    if req.no_cache:
        return result("revalidate", "request no-cache")
    if req.max_age is not None and age > req.max_age:
        return result("revalidate", "age exceeds request max-age")
    if age < lifetime:
        return result("store_fresh", "fresh")
    swr = res.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result("serve_stale", "within stale-while-revalidate window")
    return result("revalidate", "stale")
