"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

:func:`parse_cache_control` turns a request or response ``Cache-Control``
header into a :class:`CacheControl` value.  Directive names are matched
case-insensitively, quoted values are accepted, and unknown directives are
ignored.  When a directive appears more than once, the first occurrence wins.

Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers.  Malformed values never raise: the directive is left
unset and its name is recorded in :attr:`CacheControl.invalid`.  A response
whose applicable freshness directive is malformed is treated as stale, as
RFC 9111 section 4.2.1 recommends.

:func:`current_age` implements the age calculation of RFC 9111 section 4.2.3
and :func:`decide` combines both headers into one of the deterministic
actions ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than this are capped to it.
MAX_DELTA_SECONDS = 2**31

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
    """Recognised directives from one ``Cache-Control`` header."""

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
    """The action a cache should take, with the values that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return *value* as non-negative seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split *header* on commas that are not inside a quoted string."""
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
    """Parse a request or response ``Cache-Control`` header value."""
    values: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if has_value else None
            if seconds is None:
                invalid.append(name)
            else:
                values[_AGE_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Qualified forms such as private="Set-Cookie" are honoured as
            # the unqualified, more restrictive directive.
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, invalid=tuple(invalid))


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds.

    Shared caches prefer ``s-maxage`` over ``max-age``.  A malformed
    applicable directive, or no directive at all, yields ``0`` (stale).
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    return response.max_age if response.max_age is not None else 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
    age_value: int = 0,
) -> int:
    """Return the current age in seconds per RFC 9111 section 4.2.3.

    All times are seconds since the epoch; *age_value* is the parsed ``Age``
    header (``0`` when absent).
    """
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache handles *response* for *request* at the given *age*.

    Precedence, most restrictive first: ``no-store`` on either side bypasses
    the cache, as does ``private`` in a shared cache; response ``no-cache``
    forces revalidation; a fresh response is served unless the request
    demands a fresher one (``immutable`` responses ignore that demand); a
    stale response is served within its ``stale-while-revalidate`` window,
    otherwise it is revalidated.
    """
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    if age < lifetime:
        if response.immutable:
            return result(STORE_FRESH, "fresh immutable response")
        if request.no_cache:
            return result(REVALIDATE, "request no-cache")
        if "max-age" in request.invalid:
            return result(REVALIDATE, "malformed request max-age")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")

    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
