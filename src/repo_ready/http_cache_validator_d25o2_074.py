"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively; delta-seconds values (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers. Malformed values
never raise: the directive is left unset and its name is recorded in
``CacheControl.malformed``.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by a
  shared cache; the response must not be stored or served from cache;
- ``revalidate``: the response must be validated with the origin first
  (``no-cache``, request ``no-cache``/``max-age`` limits, or stale beyond any
  ``stale-while-revalidate`` window);
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating;
- ``store_fresh``: the response is fresh and may be stored and served.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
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
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: values too large to represent are capped at 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")
# A directive is a token optionally followed by "=" and a token or quoted string.
_DIRECTIVE = re.compile(r'\s*([^=,\s]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,]*?))?\s*(?:,|$)')


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; unset delta-seconds are ``None``."""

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
    """The action a cache should take, with the inputs that produced it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is not valid.

    Surrounding double quotes are tolerated, as RFC 9111 asks recipients to
    accept them. Negative, fractional and non-numeric values are rejected.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on malformed input.

    The first occurrence of a repeated directive wins. Unknown directives are
    ignored; delta-seconds directives with missing or invalid values are
    recorded in ``malformed`` and left unset.
    """
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for match in _DIRECTIVE.finditer(header or ""):
        name = match.group(1).lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in malformed:
                continue
            seconds = parse_delta_seconds(match.group(2))
            if seconds is None:
                malformed.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``. A malformed lifetime directive makes the response
    stale (lifetime 0), as does the absence of any explicit lifetime.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if "max-age" in response.malformed:
        return 0
    return response.max_age if response.max_age is not None else 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
    age_value: int = 0,
) -> int:
    """Return the response's current age in seconds (RFC 9111 section 4.2.3).

    All times are integer seconds on the same clock; ``age_value`` is the
    parsed ``Age`` header (see :func:`parse_delta_seconds`).
    """
    for field, value in (
        ("date_value", date_value),
        ("request_time", request_time),
        ("response_time", response_time),
        ("now", now),
        ("age_value", age_value),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field} must be an integer")
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    apparent_age = max(0, response_time - date_value)
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    return corrected_initial_age + (now - response_time)


def decide(
    response_header: str | None,
    *,
    age: int,
    request_header: str | None = None,
    shared: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle a response of the given ``age``.

    ``shared`` selects shared-cache semantics (``s-maxage`` applies and
    ``private`` responses are bypassed). The result is fully determined by
    the arguments.
    """
    if isinstance(age, bool) or not isinstance(age, int):
        raise TypeError("age must be an integer")
    if age < 0:
        raise ValueError("age must be non-negative")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)
    reasons = [f"malformed response directive: {name}" for name in response.malformed]
    reasons += [f"malformed request directive: {name}" for name in request.malformed]

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if response.no_store or request.no_store:
        return verdict(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return verdict(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response no-cache requires validation")

    fresh = age < lifetime
    if fresh and response.immutable:
        return verdict(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return verdict(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return verdict(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate or 0
    if age < lifetime + window:
        return verdict(SERVE_STALE, "stale within stale-while-revalidate window")
    return verdict(REVALIDATE, "response is stale")
