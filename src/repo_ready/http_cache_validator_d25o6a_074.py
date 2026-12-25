"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` field value into a :class:`CacheControl`.
Directive names are matched case-insensitively, values may be tokens or
quoted strings, and when a directive repeats the first occurrence wins.  The
recognised directives are ``max-age``, ``s-maxage``, ``stale-while-revalidate``
(delta-seconds), and ``no-cache``, ``no-store``, ``must-revalidate``,
``immutable``, ``private`` and ``public`` (flags; a field-name list such as
``private="Set-Cookie"`` is treated as the unqualified directive, which is the
conservative reading).  Unknown directives are ignored.

A delta-seconds value that is missing, negative, fractional or otherwise not
a plain run of digits is never raised as an error: the directive is recorded
in :attr:`CacheControl.invalid` and its value is left as ``None``.  Following
RFC 9111 section 4.2.1, a response whose applicable freshness directive is
invalid is treated as stale (freshness lifetime ``0``).  Values above
:data:`MAX_DELTA_SECONDS` are clamped to it (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` implements RFC 9111 section 4.2.1 (``s-maxage``
for shared caches, then ``max-age``, then ``Expires - Date``; no heuristic
freshness), :func:`current_age` implements section 4.2.3, and
:func:`decide_cache_action` combines them into one of :data:`ACTIONS`:

``bypass``
    ``no-store`` on the request or response (checked first, so it overrides
    every other directive), or a ``private`` response in a shared cache.
``revalidate``
    The response says ``no-cache``, the request says ``no-cache`` or its
    ``max-age`` is exceeded, or the response is stale and may not be served
    stale.
``store_fresh``
    The response is fresh (``freshness_lifetime > current_age``).  A fresh
    ``immutable`` response ignores request ``no-cache`` and ``max-age``
    (RFC 8246).
``serve_stale``
    The response is stale by no more than its ``stale-while-revalidate``
    window (RFC 5861) and does not carry ``must-revalidate``; the cache
    serves it while revalidating in the background.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_DELTA_SECONDS = 2**31

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "must-revalidate", "immutable", "private", "public"}
)
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """The recognised directives of one ``Cache-Control`` field value."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers it was based on."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    text = value.strip()
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` field value."""
    values: dict[str, int | bool] = {}
    invalid: list[str] = []
    for part in _split_directives(header or ""):
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        if not name or name in values or name in invalid:
            continue
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw) if sep else None)
            if seconds is None:
                invalid.append(name)
            else:
                values[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[name] = True
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in values,
        no_store="no-store" in values,
        must_revalidate="must-revalidate" in values,
        immutable="immutable" in values,
        private="private" in values,
        public="public" in values,
        invalid=tuple(invalid),
    )


def _coerce(cache_control: str | CacheControl | None) -> CacheControl:
    if isinstance(cache_control, CacheControl):
        return cache_control
    return parse_cache_control(cache_control)


def freshness_lifetime(
    response: str | CacheControl | None,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    ``expires`` and ``date`` are the ``Expires`` and ``Date`` header values
    as epoch seconds, used only when no ``max-age`` applies.
    """
    cc = _coerce(response)
    candidates = (("s-maxage", cc.s_maxage),) if shared else ()
    candidates += (("max-age", cc.max_age),)
    for name, value in candidates:
        if name in cc.invalid:
            return 0
        if value is not None:
            return value
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> float:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    All times are epoch seconds.  A malformed ``Age`` header is ignored.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide_cache_action(
    response: str | CacheControl | None,
    *,
    age: float,
    shared: bool,
    request: str | CacheControl | None = None,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache handles a response of ``age`` seconds."""
    resp = _coerce(response)
    req = _coerce(request)
    lifetime = freshness_lifetime(resp, shared=shared, expires=expires, date=date)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if resp.no_store or req.no_store:
        return decision("bypass", "no-store")
    if shared and resp.private:
        return decision("bypass", "private response in shared cache")
    if resp.no_cache:
        return decision("revalidate", "response no-cache")
    fresh = lifetime > age
    if fresh and resp.immutable:
        return decision("store_fresh", "fresh immutable response")
    if req.no_cache:
        return decision("revalidate", "request no-cache")
    if req.max_age is not None and age > req.max_age:
        return decision("revalidate", "request max-age exceeded")
    if fresh:
        return decision("store_fresh", "fresh")
    swr = resp.stale_while_revalidate
    if swr is not None and not resp.must_revalidate and age - lifetime <= swr:
        return decision("serve_stale", "within stale-while-revalidate")
    return decision("revalidate", "stale")
