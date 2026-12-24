"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively; malformed delta-seconds values (negative, non-integer or
empty) are never raised as errors but recorded in ``CacheControl.malformed``
and left unset, so a hostile header cannot crash the cache.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response reaching
  a shared cache; nothing may be stored or served from cache;
- ``revalidate``: the stored response must be validated with the origin
  (``no-cache``, a request ``max-age`` exceeded, or staleness beyond any
  ``stale-while-revalidate`` window);
- ``serve_stale``: stale, but within ``stale-while-revalidate``, so it may be
  served while revalidating in the background;
- ``store_fresh``: the response is fresh and may be stored and served.

No heuristic freshness is applied: a response without a usable explicit
lifetime is treated as stale, which is the conservative reading of the RFC.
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
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds beyond 2^31 are clamped to 2^31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}

# One comma-separated directive; commas inside quoted-strings do not split.
_DIRECTIVE_RE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*")+')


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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures that led to it."""

    action: str
    freshness_lifetime: int
    current_age: float
    reasons: tuple[str, ...]


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    if value.startswith('"') and value.endswith('"') and len(value) >= 2:
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; unknown directives are ignored.

    When a directive repeats, its first occurrence wins.
    """
    fields: dict[str, object] = {}
    malformed: list[str] = []
    for part in _DIRECTIVE_RE.findall(header or ""):
        name, has_value, value = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            attr = _DELTA_DIRECTIVES[name]
            seconds = _parse_delta_seconds(value.strip() if has_value else None)
            if seconds is None:
                malformed.append(name)
            elif attr not in fields:
                fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, malformed=tuple(malformed))  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. A malformed governing directive makes the response stale.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed or response.max_age is None:
        return 0
    return response.max_age


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
    date_value: float | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch; ``age_value`` is the ``Age`` header and
    ``date_value`` the ``Date`` header, when present.
    """
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    apparent_age = 0.0 if date_value is None else max(0.0, response_time - date_value)
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    return corrected_initial_age + (now - response_time)


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    age: float,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache handles ``response`` at the given current ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)
    fresh = age < lifetime

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (reason,))

    if response.no_store:
        return verdict(BYPASS, "response has no-store")
    if request.no_store:
        return verdict(BYPASS, "request has no-store")
    if shared and response.private:
        return verdict(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response has no-cache")
    if request.no_cache and not (fresh and response.immutable):
        return verdict(REVALIDATE, "request has no-cache")
    if request.max_age is not None and age > request.max_age:
        return verdict(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return verdict(SERVE_STALE, "stale within stale-while-revalidate window")
    return verdict(REVALIDATE, "response is stale")
