"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively; age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers, and any malformed
value is recorded in :attr:`CacheControl.malformed` instead of raising.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache; the cache must neither serve nor store the response;
- ``revalidate``: ``no-cache``, a request ``max-age`` the stored response is
  too old for, or a stale response outside its ``stale-while-revalidate``
  window;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window, served while revalidating in background;
- ``store_fresh``: the stored response is fresh and may be served as is.

A fresh ``immutable`` response (RFC 8246) is served even when the request
carries ``no-cache``, as a browser reload does. No heuristic freshness is
applied, and only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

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
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are capped at 2^31.
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

# One directive: a token name, optionally followed by a token or quoted value.
_DIRECTIVE_RE = re.compile(
    r'\s*([^\s,=]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,]*))?\s*(?:,|$)'
)
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; unset age directives are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed.

    Negative numbers, fractions and anything other than ASCII digits are
    rejected; an optional surrounding pair of double quotes is tolerated.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control header value.

    Unknown directives are ignored. An age directive with a missing, negative
    or non-integer value, or repeated with conflicting values, is left unset
    and its name added to ``malformed``.
    """
    ages: dict[str, int] = {}
    flags: set[str] = set()
    malformed: set[str] = set()
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name, value = match.group(1).lower(), match.group(2)
        if name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None or ages.get(name, seconds) != seconds:
                malformed.add(name)
            else:
                ages[name] = seconds
    for name in malformed:
        ages.pop(name, None)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=frozenset(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both fall back to
    ``expires - date``. A malformed governing directive makes the response
    stale (lifetime 0), as RFC 9111 encourages.
    """
    has_s_maxage = response.s_maxage is not None or "s-maxage" in response.malformed
    if shared and has_s_maxage:
        return response.s_maxage or 0
    if response.max_age is not None or "max-age" in response.malformed:
        return response.max_age or 0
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
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch. A missing or malformed ``Age`` header
    counts as 0, and a missing ``Date`` as the response time.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = 0.0 if date is None else max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose the action for serving a stored ``response`` to ``request``.

    ``age`` is the response's current age, as returned by ``current_age``.
    Checks run in a fixed order, so ``no-store`` always wins over every other
    directive.
    """
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    fresh = age < lifetime
    if response.no_cache:
        return result(REVALIDATE, "response requires revalidation (no-cache)")
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request requires revalidation (no-cache)")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "response older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
