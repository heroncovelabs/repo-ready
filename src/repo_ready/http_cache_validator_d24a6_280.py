"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` field value (or several field lines) into a
:class:`CacheControl`.  Directive names are matched case-insensitively,
quoted arguments are unquoted, unknown directives are ignored and, when a
directive repeats, its first occurrence wins.  The argument of ``private``
and ``no-cache`` (a list of field names) is ignored, so the qualified forms
behave like the unqualified ones -- the conservative reading.

The delta-seconds directives (``max-age``, ``s-maxage`` and
``stale-while-revalidate``) must be a non-negative integer.  A missing,
negative, fractional or otherwise malformed value is never raised as an
error: the directive is left unset and its name is recorded in
:attr:`CacheControl.invalid`.  Per RFC 9111 section 4.2.1 a response whose
applicable freshness directive is invalid is treated as stale.  Values above
``2**31`` are clamped to ``2**31`` (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3, and :func:`decide` combines them into one of four
actions:

``bypass``
    ``no-store`` on the request or response, or ``private`` on a response
    held by a shared cache.  ``no-store`` takes precedence over everything.
``revalidate``
    The response carries ``no-cache``, the request carries ``no-cache`` or a
    ``max-age`` the stored response is older than, or the response is stale
    and may not be served stale.
``serve_stale``
    The response is stale but still within its ``stale-while-revalidate``
    window (RFC 5861), so it may be served while revalidating in the
    background.  Never chosen when ``must-revalidate`` applies, nor in a
    shared cache when ``proxy-revalidate`` or ``s-maxage`` applies.
``store_fresh``
    The stored response is fresh and may be served without contacting the
    origin.  A fresh ``immutable`` response (RFC 8246) ignores request
    ``no-cache`` and ``max-age``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Literal

DELTA_SECONDS_MAX = 2**31

Action = Literal["store_fresh", "revalidate", "serve_stale", "bypass"]
ACTIONS: tuple[Action, ...] = ("store_fresh", "revalidate", "serve_stale", "bypass")

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}
_ESCAPED_CHAR = re.compile(r"\\(.)")


@dataclass(frozen=True)
class CacheControl:
    """Directives of one ``Cache-Control`` header; ``None`` means absent or invalid."""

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
    invalid: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures it was based on."""

    action: Action
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as RFC 9111 delta-seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), DELTA_SECONDS_MAX)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value, or several field lines, case-insensitively."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)
    deltas: dict[str, int] = {}
    flags: dict[str, bool] = {}
    invalid: set[str] = set()
    for directive in _split_directives(header):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            attribute = _DELTA_DIRECTIVES[name]
            if attribute in deltas or name in invalid:
                continue
            seconds = parse_delta_seconds(_unquote(raw_value)) if has_value else None
            if seconds is None:
                invalid.add(name)
            else:
                deltas[attribute] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**deltas, **flags, invalid=frozenset(invalid))


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  An invalid applicable directive yields ``0``
    (stale), as does the absence of both.
    """
    if shared and (response.s_maxage is not None or "s-maxage" in response.invalid):
        return response.s_maxage or 0
    if response.max_age is not None or "max-age" in response.invalid:
        return response.max_age or 0
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> float:
    """Return the stored response's current age in seconds (RFC 9111 section 4.2.3).

    All times are seconds since the epoch: ``date`` is the response's
    ``Date``, ``request_time`` and ``response_time`` are when the request was
    sent and the response received, and ``now`` is the present.  A malformed
    ``Age`` header is ignored.
    """
    if response_time < request_time:
        raise ValueError("response_time must not precede request_time")
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl | str | None,
    request: CacheControl | str | None = None,
    *,
    current_age: float,
    shared: bool,
) -> CacheDecision:
    """Decide how a shared or private cache should handle a stored response."""
    if current_age < 0:
        raise ValueError("current_age must not be negative")
    response = _as_cache_control(response)
    request = _as_cache_control(request)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: Action, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store or request.no_store:
        return result("bypass", "no-store forbids storing the response")
    if shared and response.private:
        return result("bypass", "private response in a shared cache")
    if response.no_cache:
        return result("revalidate", "response no-cache requires revalidation")
    fresh = current_age < lifetime
    if fresh and response.immutable:
        return result("store_fresh", "fresh immutable response")
    if request.no_cache:
        return result("revalidate", "request no-cache requires revalidation")
    if request.max_age is not None and current_age > request.max_age:
        return result("revalidate", "older than the request max-age")
    if fresh:
        return result("store_fresh", "response is fresh")
    window = response.stale_while_revalidate
    if (
        window is not None
        and _may_serve_stale(response, shared=shared)
        and current_age - lifetime <= window
    ):
        return result("serve_stale", "within the stale-while-revalidate window")
    return result("revalidate", "response is stale")


def _may_serve_stale(response: CacheControl, *, shared: bool) -> bool:
    if response.must_revalidate:
        return False
    return not (shared and (response.proxy_revalidate or response.s_maxage is not None))


def _as_cache_control(value: CacheControl | str | None) -> CacheControl:
    return value if isinstance(value, CacheControl) else parse_cache_control(value)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return _ESCAPED_CHAR.sub(r"\1", value[1:-1])
    return value
