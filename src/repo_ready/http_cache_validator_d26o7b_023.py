"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
quoted values (``max-age="60"``) are accepted as RFC 9111 section 5.2 asks.
Delta-seconds values that are negative, non-integer or missing are never
raised as errors: the directive is dropped and its name is recorded in
``CacheControl.malformed``.  Values above 2147483648 are capped to it
(section 1.2.2).

``freshness_lifetime`` and ``current_age`` follow sections 4.2.1 and 4.2.3.
No heuristic freshness is applied, so a response without a usable explicit
lifetime is treated as stale.  ``decide`` combines both into one of the
deterministic actions ``store_fresh``, ``revalidate``, ``serve_stale`` or
``bypass`` for either a shared or a private cache.  Field-name qualified forms
such as ``private="Set-Cookie"`` are handled conservatively as unqualified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_MAX_DELTA_SECONDS = 2**31
_DIRECTIVE_RE = re.compile(r'([^,=\s]+)(?:\s*=\s*("(?:[^"\\]|\\.)*"|[^,]*))?')
_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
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
}


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    fields: dict[str, object] = {}
    seen: set[str] = set()
    malformed: list[str] = []
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name = match.group(1).lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(match.group(2))
            if seconds is None:
                malformed.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, malformed=tuple(malformed))  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in seconds (section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    it.  An invalid governing directive makes the response stale (lifetime 0).
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int = 0,
) -> float:
    """Return the current age in seconds (section 4.2.3).

    Times are seconds since the epoch; ``date_value`` defaults to
    ``response_time`` when the response carried no usable ``Date`` header.
    """
    if date_value is None:
        date_value = response_time
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    age: float,
    *,
    shared: bool,
) -> CacheDecision:
    """Choose how a cache should handle a stored ``response`` of ``age``."""
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
