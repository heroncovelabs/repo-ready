"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` field value (a string, or an iterable of field
lines) into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted arguments may contain commas
(``private="Set-Cookie, X-Id"``), and when a directive repeats the first
occurrence wins (RFC 9111 section 4.2.1).

Delta-seconds directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``,
``max-stale``, ``min-fresh``) must carry a non-negative integer.  A missing,
negative or non-integer argument never raises: the directive is dropped and a
message is recorded in :attr:`CacheControl.errors`.  A response with such an
error has invalid freshness information and is treated as stale (RFC 9111
section 4.2.1); a malformed request directive is simply ignored.  Values above
2**31 are clamped to 2**31 (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` follow RFC 9111 sections
4.2.1 and 4.2.3.  :func:`decide_cache_action` combines them into one of four
actions, checked in this order:

``bypass``
    ``no-store`` in the request or the response, or ``private`` on a response
    seen by a shared cache.  ``no-store`` takes precedence over everything.
``revalidate``
    ``no-cache`` in the request or the response, a request ``max-age`` or
    ``min-fresh`` the stored response does not satisfy, or a stale response
    that cannot be served stale.
``store_fresh``
    The response is fresh (its freshness lifetime exceeds its current age).
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window or
    the request's ``max-stale`` allowance, and neither ``must-revalidate`` nor
    (for shared caches) ``proxy-revalidate`` forbids serving it stale.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "max-stale": "max_stale",
    "min-fresh": "min_fresh",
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
# A comma that is not inside a quoted-string.
_LIST_SEPARATOR_RE = re.compile(r',(?=(?:[^"]*"[^"]*")*[^"]*$)')


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; ``None`` means "absent"."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    max_stale_any: bool = False
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action plus the figures it was based on."""

    action: str
    reason: str
    freshness_lifetime: float
    current_age: float

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value without ever raising."""
    if header is None:
        return CacheControl()
    text = header if isinstance(header, str) else ",".join(header)
    fields: dict[str, object] = {}
    errors: list[str] = []
    seen: set[str] = set()
    for item in _LIST_SEPARATOR_RE.split(text):
        name, has_value, raw_value = item.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if has_value else None
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
        elif name == "max-stale" and value is None:
            fields["max_stale_any"] = True
        elif name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                errors.append(f"invalid {name} value: {value!r}")
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
    return CacheControl(**fields, errors=tuple(errors))


def _to_timestamp(value: float | str | None) -> float | None:
    """Convert epoch seconds or an HTTP-date to epoch seconds; ``None`` if invalid."""
    if value is None or isinstance(value, (int, float)):
        return value
    try:
        return parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _parse_age(value: int | str | None) -> int:
    """Read an ``Age`` value; invalid values are ignored (RFC 9111 section 5.1)."""
    if isinstance(value, int):
        return value if value >= 0 else 0
    if value is None:
        return 0
    seconds = _parse_delta_seconds(value.split(",")[0].strip())
    return 0 if seconds is None else seconds


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | str | None = None,
    date: float | str | None = None,
) -> float:
    """Return the response's freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``expires`` and ``date`` are epoch seconds or HTTP-date strings.  An
    unparseable ``Expires`` means "already expired".
    """
    if response.errors:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None:
        expires_at = _to_timestamp(expires)
        date_at = _to_timestamp(date)
        if expires_at is None or date_at is None:
            return 0
        return max(0.0, expires_at - date_at)
    return 0


def current_age(
    *,
    age: int | str | None = None,
    date: float | str | None = None,
    request_time: float = 0.0,
    response_time: float = 0.0,
    now: float = 0.0,
) -> float:
    """Return the stored response's current age in seconds (RFC 9111 section 4.2.3)."""
    date_value = _to_timestamp(date)
    apparent_age = 0.0 if date_value is None else max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = _parse_age(age) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    request: str | Iterable[str] | CacheControl | None,
    response: str | Iterable[str] | CacheControl | None,
    *,
    shared: bool,
    age: int | str | None = None,
    date: float | str | None = None,
    expires: float | str | None = None,
    request_time: float = 0.0,
    response_time: float = 0.0,
    now: float = 0.0,
) -> CacheDecision:
    """Decide how a shared or private cache should handle a stored response."""
    req = request if isinstance(request, CacheControl) else parse_cache_control(request)
    resp = response if isinstance(response, CacheControl) else parse_cache_control(response)
    lifetime = freshness_lifetime(resp, shared=shared, expires=expires, date=date)
    age_now = current_age(
        age=age, date=date, request_time=request_time, response_time=response_time, now=now
    )

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age_now)

    if resp.no_store or req.no_store:
        return decision("bypass", "no-store")
    if shared and resp.private:
        return decision("bypass", "private response in a shared cache")
    if resp.no_cache or req.no_cache:
        return decision("revalidate", "no-cache")
    if resp.errors:
        return decision("revalidate", "invalid freshness information")
    if req.max_age is not None and age_now > req.max_age:
        return decision("revalidate", "older than request max-age")
    if req.min_fresh is not None and lifetime - age_now < req.min_fresh:
        return decision("revalidate", "fresh for less than request min-fresh")
    if lifetime > age_now:
        return decision("store_fresh", "fresh")

    staleness = age_now - lifetime
    if resp.must_revalidate or (shared and resp.proxy_revalidate):
        return decision("revalidate", "stale and must revalidate")
    if resp.stale_while_revalidate is not None and staleness <= resp.stale_while_revalidate:
        return decision("serve_stale", "within stale-while-revalidate")
    if req.max_stale_any or (req.max_stale is not None and staleness <= req.max_stale):
        return decision("serve_stale", "within request max-stale")
    return decision("revalidate", "stale")
