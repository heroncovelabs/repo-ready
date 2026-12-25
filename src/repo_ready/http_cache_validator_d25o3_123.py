"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively, quoted arguments are unquoted, and commas inside quoted
strings (``private="Set-Cookie, X-Token"``) do not split directives.  The
first occurrence of a repeated directive wins (RFC 9111 section 4.2.1).

Delta-seconds arguments (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers.  Negative, fractional, empty or otherwise
malformed values never raise: the directive is left unset and its name is
recorded in :attr:`CacheControl.malformed`.  A response whose freshness
directive is malformed is treated as stale, so it is revalidated rather than
served.  Values above 2**31 are clamped to 2**31 as RFC 9111 section 1.2.2
recommends.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3; ``decide`` combines them into one deterministic
:class:`CacheAction` for a shared or private cache.  Qualified ``private`` and
``no-cache`` forms are conservatively treated as their unqualified forms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"^[0-9]+$")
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
}
_FRESHNESS_DIRECTIVES = ("max-age", "s-maxage")


class CacheAction(str, Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer, or ``None`` if *value* is malformed."""
    if value is None:
        return None
    text = _unquote(value.strip())
    if not _DELTA_SECONDS_RE.match(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` yields no directives."""
    fields: dict[str, Any] = {}
    seen: set[str] = set()
    malformed: list[str] = []
    for directive in _split_directives(header or ""):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if has_value else None
            if seconds is None:
                malformed.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(malformed=tuple(malformed), **fields)


def _has_malformed_freshness(response: CacheControl) -> bool:
    return any(name in response.malformed for name in _FRESHNESS_DIRECTIVES)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds.

    ``s-maxage`` overrides ``max-age`` for shared caches, which overrides
    ``Expires - Date``.  Malformed freshness directives make the response
    stale (lifetime 0); no heuristic freshness is applied.
    """
    if _has_malformed_freshness(response):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds per RFC 9111 section 4.2.3.

    A malformed ``Age`` header is ignored (treated as 0).
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose how a cache handles *response* for *request* at *age* seconds.

    Precedence: ``no-store`` (either side) and ``private`` in a shared cache
    bypass the cache; response ``no-cache`` or a malformed response freshness
    directive always revalidates; request ``no-cache`` or an exceeded request
    ``max-age`` revalidates unless the response is fresh and ``immutable``;
    otherwise fresh responses are served, stale ones within
    ``stale-while-revalidate`` are served stale, and the rest are revalidated.
    """
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")
    if _has_malformed_freshness(response):
        return result(CacheAction.REVALIDATE, "malformed freshness directive")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(CacheAction.STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(CacheAction.REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")
    stale_window = response.stale_while_revalidate or 0
    if age < lifetime + stale_window:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
