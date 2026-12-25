"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, quoted values are honoured, and the first occurrence of a
repeated directive wins (RFC 9111 section 4.2.1). Delta-seconds values that
are missing, negative or non-integer never raise: the directive is left unset
and its name is recorded in ``CacheControl.invalid``.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache;
- ``revalidate``: the stored response is stale, carries ``no-cache`` or
  malformed freshness directives, or the request demands validation;
- ``serve_stale``: stale, but still inside ``stale-while-revalidate``;
- ``store_fresh``: the stored response is fresh and may be served as is.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped at 2^31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES: frozenset[str] = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES: frozenset[str] = frozenset(
    {"no-cache", "no-store", "immutable", "private", "public", "must-revalidate"}
)


@dataclass(frozen=True)
class CacheControl:
    """Recognised Cache-Control directives; delta values are ``None`` when absent."""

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


@dataclass(frozen=True)
class CacheDecision:
    """The action for a stored response, with the numbers that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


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


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the non-negative integer in ``value``, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when absent or malformed."""
    return _parse_delta_seconds(value)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(raw_value if sep else None)
            if seconds is None:
                invalid.append(name)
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
        must_revalidate="must-revalidate" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Seconds the response stays fresh (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``. A malformed governing
    directive makes the response stale (lifetime ``0``) rather than falling
    back to a less specific one.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int | None = None,
) -> int:
    """Current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch; a missing or malformed ``Age`` header
    (``age_value=None``) counts as zero.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose the action for a stored ``response`` of the given ``age``."""
    lifetime = freshness_lifetime(response, shared=shared)

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return verdict(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return verdict(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response requires validation (no-cache)")
    if {"max-age", "s-maxage"} & set(response.invalid):
        return verdict(REVALIDATE, "malformed freshness directive in response")

    fresh = age < lifetime
    if fresh and response.immutable:
        return verdict(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return verdict(REVALIDATE, "request requires validation (no-cache)")
    if "max-age" in request.invalid:
        return verdict(REVALIDATE, "malformed max-age in request")
    if request.max_age is not None and age > request.max_age:
        return verdict(REVALIDATE, "older than request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")
    if (
        not response.must_revalidate
        and response.stale_while_revalidate is not None
        and age < lifetime + response.stale_while_revalidate
    ):
        return verdict(SERVE_STALE, "within stale-while-revalidate window")
    return verdict(REVALIDATE, "response is stale")
