"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` header -- a string, an iterable of header field
lines, or ``None`` -- into a :class:`CacheControl`.  Directive names are
matched case-insensitively, commas inside quoted strings do not split
directives, and quoted delta-seconds (``max-age="60"``) are accepted as RFC
9111 section 5.2 asks of recipients.  When a directive appears more than
once, the first occurrence is used.

The understood directives are ``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``no-cache``, ``no-store``, ``immutable``,
``private`` and ``public``.  An age directive whose value is missing,
negative or not an integer (``max-age=-1``, ``max-age=1.5``,
``s-maxage=abc``) is rejected: its value stays ``None`` and its name is
listed in :attr:`CacheControl.invalid`.  Values above ``2**31`` are capped
there (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3.  :func:`decide` combines them into one of four actions:

``bypass``
    The response must not be stored or served from cache: ``no-store`` on
    the request or response, ``private`` in a shared cache, or a request
    carrying ``Authorization`` in a shared cache without ``public`` or
    ``s-maxage`` on the response.
``revalidate``
    The stored response must be validated with the origin first: a
    ``no-cache`` request or response, a request ``max-age`` the response is
    older than, or a stale response outside its ``stale-while-revalidate``
    window.
``serve_stale``
    The response is stale but within ``stale-while-revalidate``, so it may
    be served while it is revalidated in the background.
``store_fresh``
    The response is fresh and may be stored and served as is.  A fresh
    ``immutable`` response stays fresh even past a request ``max-age``
    (a reload, RFC 8246), but not past a request ``no-cache``.

Checks run in that order, so ``no-store`` always wins.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """The understood directives of one ``Cache-Control`` header."""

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
    """The action a cache should take, with the numbers it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header (or its field lines) into :class:`CacheControl`."""
    if header is None:
        return CacheControl()
    text = header if isinstance(header, str) else ",".join(header)

    seen: set[str] = set()
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(text):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value)) if has_value else None
            if seconds is None:
                invalid.append(name)
            ages[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)

    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Invalid freshness information makes the response
    stale (lifetime ``0``), as do absent directives.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: object = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  ``date_value`` is the response's
    ``Date`` header (``response_time`` when absent) and ``age_value`` its
    ``Age`` header; a malformed ``Age`` is ignored.
    """
    age = parse_delta_seconds(age_value) if age_value is not None else None
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    has_authorization: bool = False,
) -> CacheDecision:
    """Decide the cache action for ``response`` at ``age`` seconds old."""
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if shared and has_authorization and not (response.public or response.s_maxage is not None):
        return result(BYPASS, "authorized request in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "no-cache response")
    if request.no_cache:
        return result(REVALIDATE, "no-cache request")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
