"""Parse ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header into a :class:`CacheControl`.  Directive names are matched
case-insensitively, values may be quoted, and unrecognised directives are
ignored.  When a directive appears more than once the first occurrence wins.
The delta-seconds directives (``max-age``, ``s-maxage`` and
``stale-while-revalidate``) must be non-negative integers; values larger than
2**31 are capped at 2**31 (RFC 9111 section 1.2.2).  A missing, negative or
non-integer value never raises: the directive is left unset and its name is
recorded in :attr:`CacheControl.malformed`.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  A malformed freshness directive makes the lifetime
zero, so the response is stale (section 4.2.1).  Expires and heuristic
freshness are not considered.

:func:`decide` combines both headers into one :class:`CacheDecision`, whose
action is checked in this order:

``bypass``
    The request or response carries ``no-store``, or a shared cache sees a
    ``private`` response.  ``no-store`` takes precedence over everything.
``revalidate``
    The response carries ``no-cache``, or the request carries a malformed
    ``max-age`` or a ``max-age`` the current age exceeds.
``store_fresh``
    The response is fresh.  A request ``no-cache`` forces ``revalidate``
    instead, unless the response is ``immutable``.
``serve_stale``
    The response is stale but still within its ``stale-while-revalidate``
    window; it may be served while it is revalidated in the background.  Not
    allowed with response ``must-revalidate`` or request ``no-cache``.
``revalidate``
    Any other stale response.

Qualified ``no-cache="field"`` and ``private="field"`` forms are treated as
their unqualified forms, which is the conservative reading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Union

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives read from one ``Cache-Control`` header."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: Union[str, int, None]) -> Optional[int]:
    """Return ``value`` as delta-seconds, or ``None`` if it is not valid.

    Accepts a non-negative integer or its decimal string, optionally quoted.
    Results are capped at :data:`MAX_DELTA_SECONDS`.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        seconds = value
    elif isinstance(value, str):
        text = value.strip()
        if len(text) >= 2 and text[0] == text[-1] == '"':
            text = text[1:-1].strip()
        if not _DIGITS.fullmatch(text):
            return None
        seconds = int(text)
    else:
        return None
    if seconds < 0:
        return None
    return min(seconds, MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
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


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    fields: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, has_value, value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value) if has_value else None
            if seconds is None:
                malformed.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(malformed=tuple(malformed), **fields)  # type: ignore[arg-type]


def _as_cache_control(header: Union[str, CacheControl, None]) -> CacheControl:
    if isinstance(header, CacheControl):
        return header
    return parse_cache_control(header)


def freshness_lifetime(
    response: Union[str, CacheControl, None], *, shared: bool = False
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  A malformed directive that would apply, or no
    directive at all, gives a lifetime of zero.
    """
    cc = _as_cache_control(response)
    if shared and (cc.s_maxage is not None or "s-maxage" in cc.malformed):
        return cc.s_maxage or 0
    return cc.max_age or 0


def current_age(
    *,
    response_time: float,
    now: float,
    request_time: Optional[float] = None,
    date: Optional[float] = None,
    age_header: Union[str, int, None] = None,
) -> float:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  ``request_time`` defaults to
    ``response_time`` and ``date`` (the ``Date`` header) to ``response_time``.
    A malformed ``Age`` header is ignored.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: Union[str, CacheControl, None],
    response: Union[str, CacheControl, None],
    *,
    age: float,
    shared: bool = False,
) -> CacheDecision:
    """Decide how a cache may use a stored ``response`` of current ``age``.

    ``request`` and ``response`` are ``Cache-Control`` header values or parsed
    :class:`CacheControl` objects; ``shared`` selects shared-cache rules.
    """
    req = _as_cache_control(request)
    resp = _as_cache_control(response)
    lifetime = freshness_lifetime(resp, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if resp.no_store or req.no_store:
        return result(BYPASS, "no-store")
    if shared and resp.private:
        return result(BYPASS, "private response in a shared cache")
    if resp.no_cache:
        return result(REVALIDATE, "response no-cache")
    if "max-age" in req.malformed:
        return result(REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return result(REVALIDATE, "older than request max-age")
    if age < lifetime:
        if req.no_cache and not resp.immutable:
            return result(REVALIDATE, "request no-cache")
        return result(STORE_FRESH, "fresh")
    window = resp.stale_while_revalidate or 0
    if not resp.must_revalidate and not req.no_cache and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
