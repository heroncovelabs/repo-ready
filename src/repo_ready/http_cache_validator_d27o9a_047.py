"""Parse HTTP Cache-Control headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` header into a :class:`CacheControl`.  Directive
names are case-insensitive, arguments may be bare tokens or quoted strings,
and the first occurrence of a repeated directive wins.  The recognised
directives are ``max-age``, ``s-maxage``, ``stale-while-revalidate``,
``no-cache``, ``no-store``, ``immutable``, ``private``, ``public``,
``must-revalidate`` and ``proxy-revalidate``; anything else is ignored.

The delta-seconds directives (``max-age``, ``s-maxage`` and
``stale-while-revalidate``) need a non-negative integer argument.  A missing,
negative or non-integer argument never raises: the directive name is listed
in :attr:`CacheControl.malformed` and its value is ``None``.  A malformed
freshness directive makes the response stale (RFC 9111 section 4.2.1), and a
malformed ``stale-while-revalidate`` allows no stale serving.  Values above
2147483648 are capped at that value (RFC 9111 section 1.2.2).

:func:`compute_current_age` implements the age calculation of RFC 9111
section 4.2.3, :func:`freshness_lifetime` the lifetime of section 4.2.1
(``s-maxage`` overrides ``max-age`` in a shared cache only; there is no
heuristic freshness), and :func:`decide_cache_action` combines them into a
:class:`CacheDecision`.  Its action is one of:

``bypass``
    ``no-store`` in the request or response, or a ``private`` response in a
    shared cache.  ``no-store`` takes precedence over every other directive.
``revalidate``
    The response carries ``no-cache``, the request carries ``no-cache`` or a
    ``max-age`` the response is older than, or the response is stale and may
    not be served stale.
``store_fresh``
    The response is fresh and can be served from the cache.  A fresh
    ``immutable`` response is served even when the request asks for
    revalidation (RFC 8246).
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window
    (RFC 5861): serve it and revalidate in the background.  Not allowed with
    ``must-revalidate``, nor in a shared cache with ``proxy-revalidate`` or
    ``s-maxage``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

DELTA_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)
MAX_DELTA_SECONDS = 2147483648

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one ``Cache-Control`` header."""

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


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int
    shared: bool

    @property
    def is_fresh(self) -> bool:
        return self.current_age < self.freshness_lifetime


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as capped delta-seconds, or ``None`` when malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _DELTA_SECONDS_RE.fullmatch(text):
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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value or a sequence of header lines."""
    if header is None:
        return CacheControl()
    if isinstance(header, str):
        lines = [header]
    else:
        lines = list(header)
        if not all(isinstance(line, str) for line in lines):
            raise TypeError("Cache-Control header lines must be strings")

    seen: set[str] = set()
    values: dict[str, object] = {}
    malformed: list[str] = []
    for line in lines:
        for part in _split_directives(line):
            name, _, raw_value = part.partition("=")
            name = name.strip().lower()
            if not name or name in seen:
                continue
            seen.add(name)
            if name in DELTA_SECONDS_DIRECTIVES:
                seconds = parse_delta_seconds(_unquote(raw_value.strip()))
                if seconds is None:
                    malformed.append(name)
                values[name] = seconds
            elif name in FLAG_DIRECTIVES:
                values[name] = True

    return CacheControl(
        **{name.replace("-", "_"): value for name, value in values.items()},
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds; 0 when absent or malformed."""
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    return response.max_age or 0


def compute_current_age(
    *,
    response_time: float,
    now: float,
    request_time: float | None = None,
    date_value: float | None = None,
    age_value: object = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  ``request_time`` and ``date_value``
    default to ``response_time``.  ``age_value`` is the ``Age`` header; a
    missing or malformed value counts as 0.
    """
    if request_time is None:
        request_time = response_time
    if date_value is None:
        date_value = response_time
    age = parse_delta_seconds(age_value) or 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response: CacheControl,
    *,
    current_age: int,
    request: CacheControl | None = None,
    shared: bool = False,
) -> CacheDecision:
    """Decide how a cache handles ``response`` at ``current_age`` seconds."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, current_age, shared)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")

    fresh = current_age < lifetime
    if fresh and response.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache")
    if "max-age" in request.malformed:
        return decision(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and current_age > request.max_age:
        return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    stale_forbidden = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate or 0
    if not stale_forbidden and current_age < lifetime + window:
        return decision(SERVE_STALE, "within stale-while-revalidate")
    return decision(REVALIDATE, "stale")
