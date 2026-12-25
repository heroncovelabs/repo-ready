"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or response
``Cache-Control`` header into a :class:`CacheControl`.  Directive names are
matched case-insensitively; the recognised ones are ``max-age``, ``s-maxage``,
``stale-while-revalidate`` (RFC 5861), ``no-cache``, ``no-store``,
``immutable`` (RFC 8246), ``private`` and ``public``.  Anything else is kept in
:attr:`CacheControl.extensions`.

Age directives take delta-seconds (``1*DIGIT``, optionally quoted).  A
negative, fractional, non-numeric or missing value never raises: the directive
is left unset and its name recorded in :attr:`CacheControl.malformed`, so a
response with a broken ``max-age`` has no freshness lifetime and is treated as
stale (RFC 9111 section 4.2.1).  When a directive repeats, the first
occurrence wins, and values above ``2**31`` are capped there (section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` follow sections 4.2.1 and
4.2.3.  :func:`decide` combines them into one of four actions:

``bypass``
    ``no-store`` on the request or response, or a ``private`` response seen
    by a shared cache.  ``no-store`` takes precedence over everything else.
``revalidate``
    ``no-cache`` on the request or response, a stale response outside its
    ``stale-while-revalidate`` window, or a response older than the
    request's ``max-age`` (ignored for a fresh ``immutable`` response).
``serve_stale``
    A stale response still within its ``stale-while-revalidate`` window.
``store_fresh``
    A fresh response that may be stored and served as is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

BYPASS = "bypass"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
STORE_FRESH = "store_fresh"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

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
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()
    extensions: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    quoted = escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds in ``value``, or ``None`` when it is malformed."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or ``""`` yields no directives."""
    values: dict[str, object] = {}
    malformed: list[str] = []
    extensions: dict[str, str | None] = {}
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw = directive.partition("=")
        name = name.strip().lower()
        value = raw.strip() if sep else None
        if name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                malformed.append(name)
            else:
                values[_AGE_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
        else:
            extensions[name] = value
    return CacheControl(**values, malformed=tuple(malformed), extensions=extensions)


def _as_cache_control(header: str | CacheControl | None) -> CacheControl:
    if isinstance(header, CacheControl):
        return header
    return parse_cache_control(header)


def freshness_lifetime(response: str | CacheControl | None, *, shared: bool) -> int:
    """Seconds a response stays fresh; ``s-maxage`` overrides ``max-age`` in shared caches."""
    directives = _as_cache_control(response)
    if shared and directives.s_maxage is not None:
        return directives.s_maxage
    if directives.max_age is not None:
        return directives.max_age
    return 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
    age_value: int = 0,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3 (all times in epoch seconds)."""
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, corrected_initial_age + resident_time)


def decide(
    response: str | CacheControl | None,
    request: str | CacheControl | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide whether a cache stores/serves, revalidates, serves stale or bypasses."""
    if age < 0:
        raise ValueError(f"age must be non-negative, got {age}")
    resp = _as_cache_control(response)
    req = _as_cache_control(request)
    lifetime = freshness_lifetime(resp, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if resp.no_store or req.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and resp.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if resp.no_cache or req.no_cache:
        return result(REVALIDATE, "no-cache requires validation before reuse")
    fresh = lifetime > age
    if req.max_age is not None and age > req.max_age and not (fresh and resp.immutable):
        return result(REVALIDATE, "response is older than the request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    swr = resp.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "stale response within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
