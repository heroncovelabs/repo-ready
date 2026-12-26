"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` header
values into a :class:`CacheControl`. Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
quoted delta-seconds (``max-age="60"``) are accepted. Age directives whose
value is missing, negative or not an integer are never raised as errors:
they are left as ``None`` and their names are listed in ``malformed``.

``decide_cache_action`` combines a response, an optional request and the
response timing into a :class:`CacheDecision` with one of four actions.
The rules are checked in this order:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache;
- ``revalidate``: response ``no-cache``, or request ``no-cache`` unless the
  response is fresh and ``immutable``;
- ``store_fresh``: the current age is below the freshness lifetime and within
  any request ``max-age``;
- ``serve_stale``: the response is stale by no more than its
  ``stale-while-revalidate`` window (never when a shared cache applies
  ``s-maxage``, which carries ``proxy-revalidate`` semantics);
- ``revalidate`` otherwise.

A malformed applicable ``max-age``/``s-maxage`` makes the response stale
(RFC 9111 section 4.2.1). Times are seconds since the epoch and only the
Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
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
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds are replaced by 2**31.
_MAX_DELTA_SECONDS = 2**31
_DELTA_SECONDS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one request or response ``Cache-Control``."""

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
    """The action a cache should take, with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(value: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = escaped = False
    for ch in value:
        if escaped:
            escaped = False
        elif in_quotes and ch == "\\":
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(raw: str) -> int | None:
    """Return non-negative integer seconds, or ``None`` if ``raw`` is invalid."""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        raw = raw[1:-1]
    if not _DELTA_SECONDS.fullmatch(raw):
        return None
    return min(int(raw), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one header value, or several header lines, into directives."""
    if header is None:
        return CacheControl()
    value = header if isinstance(header, str) else ",".join(header)
    fields: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(value):
        name, _, raw = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(raw)
            if seconds is None:
                malformed.append(name)
            else:
                fields[_AGE_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, malformed=tuple(malformed))  # type: ignore[arg-type]


def _uses_s_maxage(response: CacheControl, shared: bool) -> bool:
    return shared and (response.s_maxage is not None or "s-maxage" in response.malformed)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage``; then ``max-age``; then ``Expires``
    minus ``Date``. Without any of these the lifetime is 0 (no heuristics).
    """
    if _uses_s_maxage(response, shared):
        return response.s_maxage or 0
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: str | int | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    ``age`` is the ``Age`` header value; an invalid one is ignored. A missing
    ``date`` or ``request_time`` defaults to ``response_time``.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    age_value = _parse_delta_seconds(str(age)) if age is not None else None
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: str | int | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should treat a stored response."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(
        response, shared=shared, expires=expires, date=date if date is not None else response_time
    )
    age_now = current_age(
        now=now, response_time=response_time, request_time=request_time, date=date, age=age
    )

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, reason)

    if response.no_store or request.no_store:
        side = "response" if response.no_store else "request"
        return decision(BYPASS, f"no-store on the {side}")
    if shared and response.private:
        return decision(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires revalidation")

    fresh = age_now < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return decision(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age_now > request.max_age:
        return decision(REVALIDATE, "current age exceeds request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")

    staleness = age_now - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window and not _uses_s_maxage(response, shared):
        return decision(SERVE_STALE, "stale within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
