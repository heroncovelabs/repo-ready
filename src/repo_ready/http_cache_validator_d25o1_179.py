"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header -- a string, an iterable of field lines, or ``None`` -- into a
:class:`CacheControl`.  Directive names are matched case-insensitively and
quoted arguments are unquoted.  Delta-seconds arguments (``max-age``,
``s-maxage``, ``stale-while-revalidate``) must be non-negative integers;
anything else (``max-age=-1``, ``max-age=1.5``, ``max-age=abc``, a missing
argument) leaves the value as ``None`` and records the directive name in
:attr:`CacheControl.malformed` instead of raising.  Values beyond 2**31 are
capped at 2**31 as RFC 9111 section 1.2.2 recommends.  When a directive
repeats, the first occurrence wins.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  A malformed freshness directive makes the
response stale (lifetime 0), and responses without explicit freshness get
no heuristic lifetime.

:func:`decide_cache_action` combines both into one of four actions, checked
in this order:

``bypass``
    ``no-store`` on the request or response, or ``private`` on a response
    seen by a shared cache.  ``no-store`` therefore takes precedence over
    every other directive.
``revalidate``
    The response carries ``no-cache``; the request carries ``no-cache`` or a
    ``max-age`` the current age exceeds (unless the response is fresh and
    ``immutable``); or the response is stale and cannot be served stale.
``store_fresh``
    The response is fresh: its freshness lifetime exceeds its current age.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window
    and not restricted by ``must-revalidate`` (or ``proxy-revalidate`` in a
    shared cache).  The cache serves it while revalidating in the
    background.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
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
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


@dataclasses.dataclass(frozen=True)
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
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    malformed: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = _unquote(value.strip())
    if not _DELTA_SECONDS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header into a :class:`CacheControl`."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    values: dict[str, object] = {}
    malformed: list[str] = []
    for item in _split_directives(header):
        name, _, argument = item.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            field = _DELTA_DIRECTIVES[name]
            seconds = parse_delta_seconds(argument)
            if seconds is None:
                if name not in malformed:
                    malformed.append(name)
            else:
                values.setdefault(field, seconds)
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, malformed=tuple(malformed))


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  A malformed directive that would have applied makes
    the response stale.
    """
    names = ("s-maxage", "max-age") if shared else ("max-age",)
    for name in names:
        value = getattr(response, _DELTA_DIRECTIVES[name])
        if value is not None:
            return value
        if name in response.malformed:
            return 0
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: object = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  ``request_time`` defaults to
    ``response_time`` and ``date`` (the ``Date`` header) is optional.  ``age``
    is the ``Age`` header value; a malformed one is ignored.
    """
    if request_time is None:
        request_time = response_time
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response: str | Iterable[str] | CacheControl | None,
    request: str | Iterable[str] | CacheControl | None = None,
    *,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Decide what a shared or private cache does with a stored response.

    ``response`` and ``request`` are ``Cache-Control`` headers (or already
    parsed :class:`CacheControl` values) and ``age`` is the response's current
    age in seconds, as returned by :func:`current_age`.
    """
    response_cc = _as_cache_control(response)
    request_cc = _as_cache_control(request)
    lifetime = freshness_lifetime(response_cc, shared=shared)
    age = max(0, age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response_cc.no_store:
        return decision(BYPASS, "response no-store")
    if request_cc.no_store:
        return decision(BYPASS, "request no-store")
    if shared and response_cc.private:
        return decision(BYPASS, "private response in shared cache")
    if response_cc.no_cache:
        return decision(REVALIDATE, "response no-cache")

    fresh = lifetime > age
    if not (fresh and response_cc.immutable):
        if request_cc.no_cache:
            return decision(REVALIDATE, "request no-cache")
        if request_cc.max_age is not None and age > request_cc.max_age:
            return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    must_revalidate = response_cc.must_revalidate or (
        shared and response_cc.proxy_revalidate
    )
    window = response_cc.stale_while_revalidate
    if must_revalidate:
        return decision(REVALIDATE, "stale and must revalidate")
    if window is not None and age < lifetime + window:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, "stale")


def _as_cache_control(
    header: str | Iterable[str] | CacheControl | None,
) -> CacheControl:
    if isinstance(header, CacheControl):
        return header
    return parse_cache_control(header)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    items: list[str] = []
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
            items.append("".join(current))
            current = []
            continue
        current.append(char)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] == '"':
        return re.sub(r"\\(.)", r"\1", text[1:-1])
    return text
