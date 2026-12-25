"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted arguments (``max-age="60"``) are accepted, and the
first occurrence of a repeated directive wins (RFC 9111 section 4.2.1).
Malformed age arguments (missing, negative or non-integer) never raise: the
value is left as ``None`` and the directive name is recorded in
:attr:`CacheControl.invalid`.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response (it beats every other
  directive), or a ``private`` response offered to a shared cache;
- ``revalidate``: response ``no-cache``, request ``no-cache`` or an exceeded
  request ``max-age``, or a stale response outside its
  ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window (RFC 5861);
- ``store_fresh``: a fresh response that can be served from the cache.

A fresh ``immutable`` response (RFC 8246) ignores request ``no-cache`` and
``max-age``, which browsers send on reload.  Invalid freshness information is
treated as stale, as RFC 9111 section 4.2.1 recommends.
"""

from __future__ import annotations

import math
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

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as RFC 9111 delta-seconds, or ``None`` if malformed.

    Accepts non-negative ints and digit-only strings (optionally quoted);
    results are clamped to :data:`MAX_DELTA_SECONDS`.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to caching decisions."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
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
    """Parse a ``Cache-Control`` field value; unknown directives are ignored."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(header):
        name, has_value, value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in invalid:
                continue
            seconds = parse_delta_seconds(value) if has_value else None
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


def _coerce(cache_control: CacheControl | str | None) -> CacheControl:
    if isinstance(cache_control, CacheControl):
        return cache_control
    return parse_cache_control(cache_control)


def _check_time(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def freshness_lifetime(
    response: CacheControl | str | None,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both fall back to
    ``expires - date`` (epoch seconds).  Without explicit freshness, or with a
    malformed governing directive, the lifetime is 0 (no heuristics are used).
    """
    cc = _coerce(response)
    if shared:
        if cc.s_maxage is not None:
            return cc.s_maxage
        if "s-maxage" in cc.invalid:
            return 0
    if cc.max_age is not None:
        return cc.max_age
    if "max-age" in cc.invalid:
        return 0
    if expires is not None and date is not None:
        delta = _check_time(expires, "expires") - _check_time(date, "date")
        return max(0, min(int(delta), MAX_DELTA_SECONDS))
    return 0


def current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date: float | None = None,
    age: object = None,
) -> int:
    """Return the current age of a stored response (RFC 9111 4.2.3).

    Times are epoch seconds.  ``age`` is the ``Age`` header value; a malformed
    one is ignored rather than raising.
    """
    now = _check_time(now, "now")
    request_time = _check_time(request_time, "request_time")
    response_time = _check_time(response_time, "response_time")
    if response_time < request_time:
        raise ValueError("response_time must not precede request_time")
    age_value = parse_delta_seconds(age) or 0
    apparent_age = 0.0 if date is None else max(0.0, response_time - _check_time(date, "date"))
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str

    @property
    def fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def decide(
    response: CacheControl | str | None,
    *,
    current_age: int,
    shared: bool,
    request: CacheControl | str | None = None,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored ``response`` for ``request``.

    A malformed request ``max-age`` is treated as ``max-age=0``.
    """
    if isinstance(current_age, bool) or not isinstance(current_age, int) or current_age < 0:
        raise ValueError("current_age must be a non-negative integer")
    resp = _coerce(response)
    req = _coerce(request)
    lifetime = freshness_lifetime(resp, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if resp.no_store:
        return result(BYPASS, "response has no-store")
    if req.no_store:
        return result(BYPASS, "request has no-store")
    if shared and resp.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if resp.no_cache:
        return result(REVALIDATE, "response has no-cache")
    fresh = lifetime > current_age
    if fresh and resp.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if req.no_cache:
        return result(REVALIDATE, "request has no-cache")
    request_max_age = 0 if "max-age" in req.invalid else req.max_age
    if request_max_age is not None and current_age > request_max_age:
        return result(REVALIDATE, "current age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = resp.stale_while_revalidate
    if window is not None and current_age < lifetime + window:
        return result(SERVE_STALE, "stale response is within stale-while-revalidate")
    return result(REVALIDATE, "response is stale")
