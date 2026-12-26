"""Parse ``Cache-Control`` headers and decide how a cache may use a response.

Pure standard library, following RFC 9111 (HTTP Caching).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
field value (a string, or a sequence of field lines that are joined with
commas) into a :class:`CacheControl`.  Directive names are matched
case-insensitively and quoted arguments are unquoted.  The delta-seconds
directives ``max-age``, ``s-maxage`` and ``stale-while-revalidate`` must be
non-negative integers; any other value (``-1``, ``1.5``, ``abc``, a missing
argument) is rejected -- the directive is left unset and its name is recorded
in :attr:`CacheControl.malformed` -- instead of raising.  When a directive
appears more than once, its first occurrence wins (RFC 9111 section 4.2.1).
The qualified forms ``private="field"`` and ``no-cache="field"`` are treated
like their unqualified forms, which is the conservative reading.

:func:`freshness_lifetime` implements RFC 9111 section 4.2.1 for explicit
directives: a shared cache prefers ``s-maxage`` over ``max-age``; a private
cache ignores ``s-maxage``.  A malformed directive in effect makes the
response stale (lifetime ``0``), as does the absence of any explicit lifetime
(no heuristic freshness is applied).

:func:`current_age` implements the age calculation of RFC 9111 section 4.2.3.

:func:`decide_cache_action` combines both into one of four actions, checked
in this order:

``bypass``
    The request or response carries ``no-store`` (which overrides every
    other directive), or a shared cache sees a ``private`` response.
``revalidate``
    The response carries ``no-cache``; or the request carries ``no-cache``
    or a ``max-age`` the current age exceeds, unless the response is
    ``immutable`` and still fresh.
``store_fresh``
    The response is fresh: its current age is below its freshness lifetime.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window
    and not bound by ``must-revalidate`` (or ``proxy-revalidate`` in a
    shared cache); it may be served while revalidating in the background.
``revalidate``
    Any other stale response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Largest delta-seconds value kept; larger values are capped (RFC 9111 1.2.2).
MAX_DELTA_SECONDS = 2**31

DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "private",
    "public",
    "immutable",
    "must-revalidate",
    "proxy-revalidate",
)

_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives of one ``Cache-Control`` header; unset deltas are ``None``."""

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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(value: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
    for char in value:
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
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_delta_seconds(value: str | int | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if value is None:
        return None
    text = _unquote(value.strip())
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Sequence[str] | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` field value."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)
    fields: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for part in _split_directives(header):
        name, has_value, raw = part.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw) if has_value else None
            if seconds is None:
                malformed.append(name)
            else:
                fields[name.replace("-", "_")] = seconds
        elif name in FLAG_DIRECTIVES:
            fields[name.replace("-", "_")] = True
    return CacheControl(**fields, malformed=tuple(malformed))


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in seconds (RFC 9111 4.2.1)."""
    names = ("s-maxage", "max-age") if shared else ("max-age",)
    for name in names:
        if name in response.malformed:
            return 0
        seconds = getattr(response, name.replace("-", "_"))
        if seconds is not None:
            return seconds
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_header: str | int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  ``date`` defaults to
    ``response_time``; a malformed ``Age`` header value counts as ``0``.
    """
    age_value = parse_delta_seconds(age_header) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    request_header: str | Sequence[str] | None,
    response_header: str | Sequence[str] | None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a shared or private cache may use a stored response.

    ``age`` is the response's current age in seconds (see :func:`current_age`).
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(0, age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        side = "response" if response.no_store else "request"
        return decision(BYPASS, f"{side} has no-store")
    if shared and response.private:
        return decision(BYPASS, "shared cache cannot store a private response")
    if response.no_cache:
        return decision(REVALIDATE, "response has no-cache")
    fresh = age < lifetime
    if not (response.immutable and fresh):
        if request.no_cache:
            return decision(REVALIDATE, "request has no-cache")
        if request.max_age is not None and age > request.max_age:
            return decision(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    window = response.stale_while_revalidate
    if window is not None and not must_revalidate and age < lifetime + window:
        return decision(SERVE_STALE, "stale within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
