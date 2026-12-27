"""Parse ``Cache-Control`` headers and decide how a cache may reuse a response.

The module follows RFC 9111 (HTTP Caching) plus the ``stale-while-revalidate``
(RFC 5861) and ``immutable`` (RFC 8246) extensions:

* :func:`parse_cache_control` turns a request or response ``Cache-Control``
  value into a :class:`CacheControl`.  Directive names are matched
  case-insensitively, the first occurrence of a repeated directive wins and
  unknown directives are ignored.  Malformed delta-seconds values (negative,
  fractional, non-numeric or missing) are never coerced: the value is left as
  ``None`` and the directive name is listed in :attr:`CacheControl.invalid`.
* :func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
  and 4.2.3.  A response whose governing ``s-maxage``/``max-age`` is invalid
  is treated as stale, as section 4.2.1 encourages.  No heuristic freshness
  is applied.
* :func:`evaluate_cache` combines both into a deterministic
  :class:`CacheAction` for a shared or private cache.

All times are seconds since the epoch, supplied by the caller.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

# RFC 9111 section 1.2.2: values too large to represent become 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_QUOTED_PAIR_RE = re.compile(r"\\(.)")
_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "public": "public",
}
_FIELD_LIST_DIRECTIVES = {"no-cache": "no_cache", "private": "private"}


class CacheAction(Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header value."""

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
    # Field names of the qualified forms, e.g. ``no-cache="Set-Cookie"``.
    no_cache_fields: tuple[str, ...] = ()
    private_fields: tuple[str, ...] = ()
    # Names of delta-seconds directives whose value was malformed.
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative delta-seconds value, or ``None`` if malformed."""
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value.strip()):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        raw_name, has_value, raw_value = directive.partition("=")
        name = raw_name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        value = _unquote(raw_value.strip()) if has_value else None
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
        elif name in _FIELD_LIST_DIRECTIVES:
            attribute = _FIELD_LIST_DIRECTIVES[name]
            fields[attribute] = True
            if value:
                fields[f"{attribute}_fields"] = tuple(
                    field.strip().lower() for field in value.split(",") if field.strip()
                )
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1)."""
    if shared and (response.s_maxage is not None or "s-maxage" in response.invalid):
        return response.s_maxage if response.s_maxage is not None else 0
    if response.max_age is not None or "max-age" in response.invalid:
        return response.max_age if response.max_age is not None else 0
    if date is not None and expires is not None:
        return max(0, math.floor(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | None = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    ``age`` is the raw ``Age`` header value; a malformed value is ignored.
    """
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return min(math.floor(corrected_initial_age + resident_time), MAX_DELTA_SECONDS)


def evaluate_cache(
    response_header: str | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    request_header: str | None = None,
    date: float | None = None,
    expires: float | None = None,
    age: str | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache may use a stored response."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age_seconds = current_age(
        request_time=request_time, response_time=response_time, now=now, date=date, age=age
    )

    def decide(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_seconds, reason)

    if response.no_store or request.no_store:
        return decide(CacheAction.BYPASS, "no-store")
    if shared and response.private and not response.private_fields:
        return decide(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache and not response.no_cache_fields:
        return decide(CacheAction.REVALIDATE, "response no-cache")

    fresh = age_seconds < lifetime
    if fresh and response.immutable:
        return decide(CacheAction.STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decide(CacheAction.REVALIDATE, "request no-cache")
    if request.max_age is not None or "max-age" in request.invalid:
        if age_seconds > (request.max_age or 0):
            return decide(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return decide(CacheAction.STORE_FRESH, "fresh")

    # RFC 9111 4.2.4: these directives forbid serving stale responses.
    if response.must_revalidate:
        return decide(CacheAction.REVALIDATE, "stale with must-revalidate")
    if shared and (response.proxy_revalidate or response.s_maxage is not None):
        return decide(CacheAction.REVALIDATE, "stale with proxy-revalidate semantics")
    swr = response.stale_while_revalidate
    if swr is not None and age_seconds < lifetime + swr:
        return decide(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decide(CacheAction.REVALIDATE, "stale")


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
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return _QUOTED_PAIR_RE.sub(r"\1", value[1:-1])
    return value
