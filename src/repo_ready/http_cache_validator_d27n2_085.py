"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` header
values into a :class:`CacheControl`.  Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
unknown directives are ignored.  Age arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; anything else is
recorded in :attr:`CacheControl.invalid` instead of raising.

``decide`` combines a response (and optionally a request) with timing data
and returns a :class:`CacheDecision` whose action is one of:

- ``bypass``: the response must not be stored or reused (``no-store``, or a
  ``private`` / unauthorised response in a shared cache);
- ``revalidate``: a stored response may only be reused after validation;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window;
- ``store_fresh``: the response is fresh and may be stored and reused.

All times are seconds since the epoch, so identical inputs always yield
identical decisions.  Heuristic freshness is not applied.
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
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: delta-seconds too large to represent become 2^31.
_MAX_DELTA_SECONDS = 2**31
_DELTA_SECONDS = re.compile(r"[0-9]+")

_AGE_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
# Field-name arguments (e.g. ``no-cache="Set-Cookie"``) are treated as the
# unqualified, more restrictive form.
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "private": "private",
    "public": "public",
    "immutable": "immutable",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``invalid`` lists, in header order, the age directives whose argument
    was missing, negative or not an integer.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def _parse_delta_seconds(value: str) -> int | None:
    if not _DELTA_SECONDS.fullmatch(value):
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
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one header value, or several header lines, into directives."""
    if header is None:
        lines: Iterable[str] = ()
    elif isinstance(header, str):
        lines = (header,)
    else:
        lines = header

    fields: dict[str, int | bool] = {}
    seen: set[str] = set()
    invalid: list[str] = []
    for line in lines:
        for directive in _split_directives(line):
            name, has_value, raw_value = directive.partition("=")
            name = name.strip().lower()
            if name in seen:
                continue
            seen.add(name)
            if name in _FLAG_DIRECTIVES:
                fields[_FLAG_DIRECTIVES[name]] = True
            elif name in _AGE_DIRECTIVES:
                value = raw_value.strip()
                if len(value) >= 2 and value[0] == value[-1] == '"':
                    value = value[1:-1]
                seconds = _parse_delta_seconds(value) if has_value else None
                if seconds is None:
                    invalid.append(name)
                else:
                    fields[_AGE_DIRECTIVES[name]] = seconds
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def _coerce(value: CacheControl | str | Iterable[str] | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` (shared caches only) beats ``max-age``, which beats
    ``Expires - Date``.  A malformed directive that would have been selected
    makes the response stale (lifetime 0) rather than falling through.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: int | str | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    ``request_time`` and ``date`` default to ``response_time``.  A malformed
    ``Age`` header value is ignored.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    age_value = _parse_delta_seconds(str(age).strip()) if age is not None else None

    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl | str | Iterable[str] | None,
    request: CacheControl | str | Iterable[str] | None = None,
    *,
    shared: bool,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    expires: float | None = None,
    age: int | str | None = None,
    authorization: bool = False,
) -> CacheDecision:
    """Decide how a shared or private cache handles a response.

    ``authorization`` marks a request carrying an ``Authorization`` header,
    which a shared cache may only store when the response is ``public``,
    ``must-revalidate`` or has ``s-maxage`` (RFC 9111 section 3.5).
    """
    res = _coerce(response)
    req = _coerce(request)
    lifetime = freshness_lifetime(
        res,
        shared=shared,
        date=response_time if date is None else date,
        expires=expires,
    )
    age_seconds = current_age(
        now=now,
        response_time=response_time,
        request_time=request_time,
        date=date,
        age=age,
    )
    notes = [f"ignored malformed response {name}" for name in res.invalid]
    notes += [f"ignored malformed request {name}" for name in req.invalid]

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_seconds, (*notes, reason))

    if res.no_store:
        return verdict(BYPASS, "response no-store")
    if req.no_store:
        return verdict(BYPASS, "request no-store")
    if shared and res.private:
        return verdict(BYPASS, "private response in shared cache")
    if (
        shared
        and authorization
        and not (res.public or res.must_revalidate or res.s_maxage is not None)
    ):
        return verdict(BYPASS, "authorized request without public, must-revalidate or s-maxage")
    if res.no_cache:
        return verdict(REVALIDATE, "response no-cache")
    if req.no_cache:
        return verdict(REVALIDATE, "request no-cache")

    if age_seconds < lifetime:
        if req.max_age is not None and age_seconds > req.max_age:
            if res.immutable:
                return verdict(STORE_FRESH, "fresh immutable response ignores request max-age")
            return verdict(REVALIDATE, "older than request max-age")
        return verdict(STORE_FRESH, "fresh")

    if res.must_revalidate or (shared and (res.proxy_revalidate or res.s_maxage is not None)):
        return verdict(REVALIDATE, "stale and must be revalidated")
    staleness = age_seconds - lifetime
    if res.stale_while_revalidate is not None and staleness < res.stale_while_revalidate:
        return verdict(SERVE_STALE, "stale within stale-while-revalidate window")
    return verdict(REVALIDATE, "stale")
