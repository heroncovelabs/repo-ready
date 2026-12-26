"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively and delta-seconds values may be bare or quoted. A
delta-seconds directive that is missing its value, is negative, is not an
integer, or appears more than once is never raised as an error: its value is
left as ``None`` and its name is recorded in ``CacheControl.invalid``.

``freshness_lifetime`` (RFC 9111 section 4.2.1) and ``current_age`` (section
4.2.3) compute the inputs that ``decide`` folds into one of four actions:

- ``bypass``: ``no-store`` was sent, or a shared cache saw ``private``;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating;
- ``revalidate``: the response must be validated with the origin first.

An invalid applicable ``max-age``/``s-maxage`` makes the response stale, as
section 4.2.1 recommends. Qualified ``no-cache="..."`` and ``private="..."``
forms are treated conservatively as their unqualified forms. Timestamps are
seconds since the epoch and only the standard library is used.
"""

from __future__ import annotations

import math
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
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2^31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse a delta-seconds value, returning ``None`` when it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text.isascii() or not text.isdigit():
        return None
    return min(int(text), _MAX_DELTA_SECONDS)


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
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value if sep else None)
            attr = _DELTA_DIRECTIVES[name]
            if seconds is None or name in seen:
                fields[attr] = None
                if name not in invalid:
                    invalid.append(name)
            elif name not in invalid:
                fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
        seen.add(name)
    return CacheControl(invalid=tuple(invalid), **fields)  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage``; all caches then use ``max-age`` and
    finally ``Expires - Date``. Without explicit freshness the lifetime is 0.
    """
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, math.floor(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    A malformed ``Age`` header is ignored and counts as zero.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return math.floor(corrected_initial_age + resident_time)


def _stale_prohibited(response: CacheControl, *, shared: bool) -> bool:
    """Whether directives forbid serving the response once stale (§4.2.4)."""
    if response.must_revalidate:
        return True
    return shared and (response.proxy_revalidate or response.s_maxage is not None)


def decide(
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    request: CacheControl | None = None,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should handle a stored response."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "shared caches must not store private responses")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")

    if age < lifetime:
        if request.no_cache and not response.immutable:
            return result(REVALIDATE, "request no-cache requires validation")
        if "max-age" in request.invalid or (
            request.max_age is not None and age > request.max_age
        ):
            return result(REVALIDATE, "response is older than request max-age")
        return result(STORE_FRESH, "response is fresh")

    swr = response.stale_while_revalidate
    if (
        swr is not None
        and age < lifetime + swr
        and not request.no_cache
        and not _stale_prohibited(response, shared=shared)
    ):
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
