"""Parse HTTP ``Cache-Control`` headers and decide cache actions (RFC 9111).

:func:`parse_cache_control` turns a request or response ``Cache-Control``
field value into a :class:`CacheControl`.  Directive names are matched
case-insensitively, commas inside quoted strings do not split directives, and
the first occurrence of a repeated directive wins (RFC 9111 section 4.2.1).

Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers.  Malformed values
such as ``-5``, ``1.5``, ``abc`` or a missing argument never raise: the
directive is left unset and its name is recorded in
:attr:`CacheControl.invalid`.  Values beyond 2**31 are clamped to 2**31
(RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3, and :func:`decide` combines them into one of four deterministic
actions:

- ``"bypass"``: the response must not be stored or served from the cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``"revalidate"``: the stored response must be validated with the origin;
- ``"serve_stale"``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``"store_fresh"``: the stored response is fresh and may be served as is.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "BYPASS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH: Literal["store_fresh"] = "store_fresh"
REVALIDATE: Literal["revalidate"] = "revalidate"
SERVE_STALE: Literal["serve_stale"] = "serve_stale"
BYPASS: Literal["bypass"] = "bypass"

CacheAction = Literal["store_fresh", "revalidate", "serve_stale", "bypass"]

_MAX_DELTA_SECONDS = 2**31
_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "private": "private",
    "public": "public",
    "immutable": "immutable",
}


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` field value.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``invalid`` in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen by :func:`decide` and the figures behind it."""

    action: CacheAction
    reason: str
    freshness_lifetime: int
    current_age: int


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
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if char == "\\" and not escaped:
                escaped = True
                continue
            result.append(char)
            escaped = False
        return "".join(result)
    return value


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer, or ``None`` if ``value`` is malformed."""
    if value is None or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on bad input."""
    if not header:
        return CacheControl()
    fields: dict[str, Any] = {}
    seen: set[str] = set()
    invalid: list[str] = []
    for part in _split_directives(header):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        value = _unquote(raw_value.strip()) if sep else None
        if name in _DELTA_DIRECTIVES:
            if name in seen:
                continue
            seen.add(name)
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-qualified forms such as no-cache="Set-Cookie" are treated
            # as the unqualified directive, which is the conservative reading.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))


def parse_age(header: str | None) -> int | None:
    """Parse an ``Age`` field value, returning ``None`` if absent or invalid.

    Per RFC 9111 section 5.1 only the first list member is used.
    """
    if header is None:
        return None
    return _parse_delta_seconds(header.split(",", 1)[0].strip())


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``.  A response whose
    applicable lifetime directive is malformed is treated as already stale,
    as is one without explicit freshness information (no heuristics).
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    All times are seconds since the epoch; ``age_value`` is the parsed
    ``Age`` header (see :func:`parse_age`), with ``None`` treated as 0.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose what a cache should do with a stored ``response``.

    Rules are applied in order, so the result is deterministic:

    1. ``no-store`` on the request or response bypasses the cache;
    2. a shared cache bypasses ``private`` responses;
    3. response ``no-cache`` forces revalidation;
    4. a fresh ``immutable`` response is served without revalidation, even
       when the request asks for it (RFC 8246);
    5. request ``no-cache`` or an exceeded request ``max-age`` forces
       revalidation;
    6. a fresh response is served;
    7. a stale response inside its ``stale-while-revalidate`` window is
       served stale; anything else is revalidated.
    """
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    fresh = lifetime > age
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
