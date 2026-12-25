"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively
and quoted values are unquoted. Age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``max-stale``) must be non-negative integers
(delta-seconds); malformed values are never raised as errors but recorded in
:attr:`CacheControl.invalid` and treated as absent, except that a malformed
``max-age``/``s-maxage`` makes the response stale (RFC 9111 section 4.2.1).

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3. ``decide`` combines them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache;
- ``revalidate``: ``no-cache``, the request's ``max-age`` is exceeded, or the
  stored response is stale and may not be served stale;
- ``serve_stale``: stale, but within ``stale-while-revalidate`` or the
  request's ``max-stale`` allowance;
- ``store_fresh``: the stored response is fresh and may be used as is.

Qualified ``no-cache="field"`` and ``private="field"`` forms are handled
conservatively, as if unqualified. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate", "max-stale")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "private",
    "public",
    "immutable",
    "must-revalidate",
    "proxy-revalidate",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    max_stale_any: bool = False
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
    """The chosen cache action with the inputs and reason behind it."""

    action: str
    reason: str
    freshness_lifetime: int
    age: int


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


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` if missing or malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on malformed input."""
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    max_stale_any = False
    for directive in _split_directives(header or ""):
        name, sep, raw = directive.partition("=")
        name = name.strip().lower()
        value = raw if sep else None
        if name in _AGE_DIRECTIVES:
            if name in ages or name in invalid:
                continue  # RFC 9111 section 4.2.1: use the first occurrence.
            if name == "max-stale" and value is None:
                max_stale_any = True
                ages[name] = None
                continue
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                ages[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        max_stale=ages.get("max-stale"),
        max_stale_any=max_stale_any,
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(invalid),
    )


def parse_age_header(value: str | None) -> int:
    """Parse an ``Age`` header; invalid values are ignored (RFC 9111 5.1)."""
    if value is None:
        return 0
    first = value.split(",", 1)[0]
    seconds = _parse_delta_seconds(first)
    return 0 if seconds is None else seconds


def freshness_lifetime(
    response: CacheControl, *, shared: bool, expires_delta: int | None = None
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``. A malformed directive that would have applied makes
    the response stale (lifetime 0). ``expires_delta`` (``Expires`` minus
    ``Date``) is the fallback when no max-age directive is present.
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
    if expires_delta is not None:
        return max(0, expires_delta)
    return 0


def current_age(
    *,
    age_value: int,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3)."""
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    shared: bool,
    age: int,
    expires_delta: int | None = None,
) -> CacheDecision:
    """Choose the cache action for a stored response of the given ``age``."""
    if not isinstance(request, CacheControl):
        request = parse_cache_control(request)
    if not isinstance(response, CacheControl):
        response = parse_cache_control(response)
    age = max(0, age)
    lifetime = freshness_lifetime(response, shared=shared, expires_delta=expires_delta)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache or request.no_cache:
        return result(REVALIDATE, "no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "request max-age exceeded")
    if age < lifetime:
        return result(STORE_FRESH, "fresh")

    staleness = age - lifetime
    # RFC 9111 5.2.2.10: s-maxage implies proxy-revalidate for shared caches.
    if response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        return result(REVALIDATE, "stale and must revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and staleness < swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    if request.max_stale_any or (
        request.max_stale is not None and staleness <= request.max_stale
    ):
        return result(SERVE_STALE, "within request max-stale")
    return result(REVALIDATE, "stale")
