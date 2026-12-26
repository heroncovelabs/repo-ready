"""Parse ``Cache-Control`` headers and decide how a cache should use a response.

The module follows RFC 9111 (HTTP Caching), plus RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

Parsing
-------
:func:`parse_cache_control` accepts a request or response ``Cache-Control``
field value.  Directive names are case-insensitive, values may be tokens or
quoted strings, and commas inside quoted strings do not split directives.
The first occurrence of a repeated directive wins.  Delta-seconds directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be non-negative
integers; values above ``2**31`` are clamped to ``2**31`` (RFC 9111 §1.2.2).
A missing, negative or non-integer value never raises: the directive is left
unset and its name is recorded in :attr:`CacheControl.invalid`.

Decisions
---------
:func:`evaluate` returns one of four actions, checked in this order:

``bypass``
    ``no-store`` on the request or response, or a ``private`` response seen
    by a shared cache.
``revalidate``
    ``no-cache`` on the request or response; a request ``max-age`` exceeded
    by the current age (ignored while an ``immutable`` response is fresh);
    or a stale response that may not be served stale.
``store_fresh``
    The response is fresh: its freshness lifetime exceeds its current age.
``serve_stale``
    The response is stale by no more than ``stale-while-revalidate`` seconds
    and neither ``must-revalidate`` nor, in a shared cache,
    ``proxy-revalidate`` or ``s-maxage`` (which implies it) forbids it.

Invalid ``max-age`` or ``s-maxage`` values make the response stale, as RFC
9111 §4.2.1 encourages; invalid request directives are ignored.  No heuristic
freshness is applied, so a response without explicit freshness is stale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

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
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` field value."""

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
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures that led to it."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside quoted strings."""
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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` if it is malformed."""
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` field value."""
    fields: dict[str, int | bool] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for part in _split_directives(header or ""):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        value = _unquote(raw_value.strip()) if sep else None
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))


def parse_age(header: str | None) -> int | None:
    """Parse an ``Age`` field value, ignoring it if invalid (RFC 9111 §5.1)."""
    if header is None:
        return None
    return _parse_delta_seconds(header.split(",", 1)[0].strip())


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return the freshness lifetime in seconds (RFC 9111 §4.2.1).

    ``expires`` and ``date`` are the ``Expires`` and ``Date`` header values as
    seconds since the epoch; ``Expires`` is used only when both are given.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    age_value: float | None,
    date: float | None,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age in seconds (RFC 9111 §4.2.3)."""
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def evaluate(
    request_cache_control: str | None,
    response_cache_control: str | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    age: str | None = None,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a cache should use a stored response for a new request.

    Times are seconds since the epoch: ``request_time`` and ``response_time``
    bracket the original exchange, ``now`` is the time of the new request,
    ``date`` and ``expires`` are the response's header values.  ``age`` is
    the raw ``Age`` header value.
    """
    request = parse_cache_control(request_cache_control)
    response = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(
        response,
        shared=shared,
        expires=expires,
        date=date if date is not None else response_time,
    )
    age_now = current_age(
        age_value=parse_age(age),
        date=date,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, reason)

    if request.no_store or response.no_store:
        return decide(BYPASS, "no-store")
    if shared and response.private:
        return decide(BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return decide(REVALIDATE, "no-cache")
    fresh = lifetime > age_now
    if fresh and response.immutable:
        return decide(STORE_FRESH, "fresh immutable response")
    if request.max_age is not None and age_now > request.max_age:
        return decide(REVALIDATE, "older than request max-age")
    if fresh:
        return decide(STORE_FRESH, "fresh")
    if response.must_revalidate:
        return decide(REVALIDATE, "stale with must-revalidate")
    if shared and (response.proxy_revalidate or response.s_maxage is not None):
        return decide(REVALIDATE, "stale with proxy-revalidate in shared cache")
    window = response.stale_while_revalidate
    if window is not None and age_now - lifetime <= window:
        return decide(SERVE_STALE, "within stale-while-revalidate")
    return decide(REVALIDATE, "stale")
