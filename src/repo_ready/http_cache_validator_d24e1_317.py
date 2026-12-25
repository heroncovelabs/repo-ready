"""Parse ``Cache-Control`` headers and decide what an HTTP cache should do.

Pure standard library, following RFC 9111 (HTTP Caching) plus the
``immutable`` (RFC 8246) and ``stale-while-revalidate`` (RFC 5861) extensions.

Parsing
-------
:func:`parse_cache_control` accepts a header value, an iterable of header
lines (joined as one comma-separated list) or ``None``.  Directive names are
case-insensitive; values may be tokens or quoted strings.  Only the first
occurrence of a directive is used (RFC 9111 section 4.2.1).  Unknown
directives are ignored.

``max-age``, ``s-maxage`` and ``stale-while-revalidate`` take delta-seconds:
ASCII digits only.  A missing, negative, fractional or otherwise malformed
value never raises; the directive is left unset and its name is recorded in
:attr:`CacheControl.invalid`.  Values beyond 2**31 are clamped to 2**31
(RFC 9111 section 1.2.2).

Decisions
---------
:func:`decide_cache_action` combines a request and a response header with the
response's current ``age`` (see :func:`current_age`) and returns a
:class:`CacheDecision` whose ``action`` is one of :data:`ACTIONS`.  Rules are
applied in this order:

1. ``no-store`` on the request or the response: ``bypass``.
2. ``private`` on the response in a shared cache: ``bypass`` (qualified
   ``private="field"`` is treated like the unqualified form).
3. ``no-cache`` on the response: ``revalidate``.
4. Fresh response (age below the freshness lifetime): ``store_fresh``, unless
   the request carries ``no-cache`` or a ``max-age`` the age exceeds, in which
   case ``revalidate``.  An ``immutable`` fresh response ignores request
   ``no-cache``.
5. Stale response within its ``stale-while-revalidate`` window and without
   ``must-revalidate`` (or, in a shared cache, ``proxy-revalidate`` or
   ``s-maxage``): ``serve_stale``.
6. Otherwise: ``revalidate``.

A malformed freshness directive makes the response stale (lifetime ``0``)
rather than falling back to another source of freshness.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

#: Possible values of :attr:`CacheDecision.action`.
ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

#: Largest delta-seconds value kept; larger values are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DIGITS = re.compile(r"[0-9]+")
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


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; ``None`` means absent or invalid."""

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
    #: Names of directives whose value was malformed, in header order.
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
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
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value or list of header lines."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value.strip()) if has_value else None)
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))


def _as_cache_control(header: CacheControl | str | Iterable[str] | None) -> CacheControl:
    if isinstance(header, CacheControl):
        return header
    return parse_cache_control(header)


def freshness_lifetime(
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    ``expires`` and ``date`` are the parsed ``Expires`` and ``Date`` header
    values as epoch seconds; they are used only without ``max-age``.
    """
    cc = _as_cache_control(response)
    if shared:
        if "s-maxage" in cc.invalid:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.invalid:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int | str | None = None,
) -> float:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds.  ``date_value`` defaults to ``response_time``;
    ``age_value`` is the ``Age`` header and counts as ``0`` when absent or
    malformed.
    """
    if isinstance(age_value, str):
        age_value = parse_delta_seconds(age_value)
    if age_value is None or age_value < 0:
        age_value = 0
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    request: CacheControl | str | Iterable[str] | None,
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool,
    age: float,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide whether a cache may reuse ``response`` for ``request``.

    ``age`` is the response's current age in seconds (see :func:`current_age`).
    """
    req = _as_cache_control(request)
    resp = _as_cache_control(response)
    lifetime = freshness_lifetime(resp, shared=shared, expires=expires, date=date)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store or resp.no_store:
        return decision("bypass", "no-store")
    if shared and resp.private:
        return decision("bypass", "private response in shared cache")
    if resp.no_cache:
        return decision("revalidate", "response no-cache")

    if age < lifetime:
        if req.max_age is not None and age > req.max_age:
            return decision("revalidate", "older than request max-age")
        if req.no_cache and not resp.immutable:
            return decision("revalidate", "request no-cache")
        return decision("store_fresh", "fresh")

    must_revalidate = resp.must_revalidate or (
        shared and (resp.proxy_revalidate or resp.s_maxage is not None)
    )
    staleness = age - lifetime
    if (
        not must_revalidate
        and resp.stale_while_revalidate is not None
        and staleness <= resp.stale_while_revalidate
    ):
        return decision("serve_stale", "within stale-while-revalidate")
    return decision("revalidate", "stale")
