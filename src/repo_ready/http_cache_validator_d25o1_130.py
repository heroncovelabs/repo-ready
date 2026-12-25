"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

:func:`parse_cache_control` turns a request or response ``Cache-Control``
field value into a :class:`CacheControl`. Directive names are matched
case-insensitively and these directives are understood:

- ``max-age``, ``s-maxage`` and ``stale-while-revalidate`` (RFC 5861), whose
  argument must be delta-seconds: a non-negative integer, optionally quoted;
- ``no-cache``, ``no-store``, ``immutable`` (RFC 8246), ``private`` and
  ``public``, which are flags; arguments such as ``private="Set-Cookie"`` are
  accepted and ignored.

Unknown directives are ignored, as RFC 9111 requires. A malformed
delta-seconds argument (negative, fractional, missing or non-numeric) never
raises: the directive is left unset and its name is listed in
:attr:`CacheControl.malformed`. When a directive repeats, its first valid
occurrence is used.

:func:`decide_cache_action` combines a :class:`StoredResponse` with the
request's ``Cache-Control`` and returns a :class:`CacheDecision` holding the
freshness lifetime, the current age and one of :data:`ACTIONS`:

- ``bypass``: the request or response carries ``no-store`` (this takes
  precedence over every other directive), or a shared cache holds a
  ``private`` response; the cache must not be used;
- ``revalidate``: the stored response must be validated with the origin
  first, because the response carries ``no-cache``, it is stale, or the
  request's ``no-cache`` / ``max-age`` rules it out;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while it is
  revalidated in the background;
- ``store_fresh``: the stored response is fresh and may be served as is.

A fresh ``immutable`` response is served even when the request asks for
revalidation (for example a reload sending ``no-cache``), as RFC 8246 intends.
Only the Python standard library is used and the outcome depends solely on
the inputs, so decisions are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "StoredResponse",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped here.
MAX_DELTA_SECONDS = 2147483648

_DELTA_DIRECTIVES = {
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

_DIGITS = re.compile(r"[0-9]+")
_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9a-z]+")


@dataclass(frozen=True)
class CacheControl:
    """The understood directives of one ``Cache-Control`` field value."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    # Names of directives whose argument was rejected, in order of appearance.
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class StoredResponse:
    """A cached response; times are integer seconds since the epoch.

    ``request_time`` and ``response_time`` are when the cache sent the request
    and received the response; ``date`` and ``expires`` are the parsed
    ``Date`` and ``Expires`` fields, and ``age`` the raw ``Age`` field value.
    """

    cache_control: str | None
    request_time: int
    response_time: int
    date: int | None = None
    expires: int | None = None
    age: str | None = None


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds in ``value``, or ``None`` when it is malformed."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` field value."""
    values: dict[str, object] = {}
    malformed: list[str] = []
    for part in _split_directives(header or ""):
        name, has_value, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if not _TOKEN.fullmatch(name):
            malformed.append(name)
            continue
        if name in _DELTA_DIRECTIVES:
            field = _DELTA_DIRECTIVES[name]
            seconds = _parse_delta_seconds(raw_value.strip() if has_value else None)
            if seconds is None:
                malformed.append(name)
            else:
                values.setdefault(field, seconds)
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, malformed=tuple(malformed))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``; otherwise ``max-age`` is used, then
    ``Expires`` minus ``Date``. A malformed ``s-maxage`` (shared caches) or
    ``max-age`` makes the response stale, as section 4.2.1 recommends, and no
    heuristic freshness is applied.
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
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(stored: StoredResponse, now: int) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Only the first member of the ``Age`` field is used, and an invalid value
    is ignored (section 5.1).
    """
    age_value = 0
    if stored.age is not None:
        age_value = _parse_delta_seconds(stored.age.split(",")[0].strip()) or 0
    date_value = stored.date if stored.date is not None else stored.response_time
    apparent_age = max(0, stored.response_time - date_value)
    response_delay = max(0, stored.response_time - stored.request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - stored.response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    stored: StoredResponse,
    *,
    now: int,
    shared: bool,
    request_cache_control: str | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should answer a request."""
    response = parse_cache_control(stored.cache_control)
    request = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(response, shared=shared, date=stored.date, expires=stored.expires)
    age = current_age(stored, now)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store:
        return decision(BYPASS, "response no-store")
    if request.no_store:
        return decision(BYPASS, "request no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")

    if age < lifetime:
        if response.immutable:
            return decision(STORE_FRESH, "fresh immutable response")
        if request.no_cache:
            return decision(REVALIDATE, "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return decision(REVALIDATE, "older than request max-age")
        return decision(STORE_FRESH, "fresh response")

    swr = response.stale_while_revalidate
    if swr is not None and age <= lifetime + swr and not request.no_cache:
        return decision(SERVE_STALE, "within stale-while-revalidate")
    return decision(REVALIDATE, "stale response")
