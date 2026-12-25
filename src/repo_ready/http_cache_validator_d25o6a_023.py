"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` header
values into a :class:`CacheControl`.  Directive names are matched
case-insensitively and values may be tokens or quoted strings.  Age-like
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
``delta-seconds`` (a non-negative integer); malformed values such as ``-1``,
``1.5`` or ``abc`` never raise, they are dropped and listed in
:attr:`CacheControl.invalid`.  When a directive repeats, the first occurrence
wins (RFC 9111 section 4.2.1).

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide_cache_action`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: the response demands it (``no-cache``), the request demands
  it (``no-cache`` or a ``max-age`` the stored age exceeds), or the response
  is stale outside any ``stale-while-revalidate`` window;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating.

A fresh ``immutable`` response (RFC 8246) is served without revalidation even
when the request asks for ``no-cache`` or ``max-age=0``.  Only the Python
standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
# One comma-separated list element; commas inside quoted strings do not split.
_ELEMENT = re.compile(r'(?:"(?:[^"\\]|\\.)*"?|[^,"])+')
_NUMERIC_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
)


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None or not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Numeric fields are ``None`` when the directive is absent or malformed;
    names of malformed directives are listed in ``invalid``.  Field-name
    qualified forms such as ``private="Set-Cookie"`` are treated as the
    unqualified directive.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    invalid: tuple[str, ...] = ()


def parse_cache_control(headers: str | Iterable[str] | None) -> CacheControl:
    """Parse one ``Cache-Control`` value, or several header lines, safely."""
    if headers is None:
        return CacheControl()
    text = headers if isinstance(headers, str) else ",".join(headers)

    seen: dict[str, str | None] = {}
    for element in _ELEMENT.findall(text):
        name, has_value, value = element.partition("=")
        name = name.strip().lower()
        if name:
            seen.setdefault(name, _unquote(value.strip()) if has_value else None)

    numbers: dict[str, int | None] = {}
    invalid: list[str] = []
    for name in _NUMERIC_DIRECTIVES:
        if name not in seen:
            continue
        numbers[name] = _parse_delta_seconds(seen[name])
        if numbers[name] is None:
            invalid.append(name)
    flags = {name: name in seen for name in _FLAG_DIRECTIVES}

    return CacheControl(
        max_age=numbers.get("max-age"),
        s_maxage=numbers.get("s-maxage"),
        stale_while_revalidate=numbers.get("stale-while-revalidate"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        must_revalidate=flags["must-revalidate"],
        invalid=tuple(invalid),
    )


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; malformed values yield ``None``."""
    return None if value is None else _parse_delta_seconds(value.strip())


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` applies to shared caches only and overrides ``max-age``,
    which overrides ``Expires - Date`` (both given as epoch seconds).  A
    malformed governing directive makes the response stale (lifetime 0), and
    no heuristic freshness is applied.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    age_value: int | None,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    ``age_value`` is the parsed ``Age`` header (``None`` counts as 0); the
    other arguments are epoch seconds.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action plus the figures and reason behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def decide_cache_action(
    response: CacheControl,
    age: int,
    *,
    request: CacheControl | None = None,
    shared: bool = True,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should treat a stored response of current ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return decision(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    if fresh and response.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "response is older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")

    window = response.stale_while_revalidate
    if window is not None and not response.must_revalidate and age < lifetime + window:
        return decision(SERVE_STALE, "stale within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
