"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do.

Pure standard library, following RFC 9111.  :func:`parse_cache_control`
turns a request or response ``Cache-Control`` header into a
:class:`CacheControl`.  Directive names are matched case-insensitively and
unknown directives are ignored.  The directives understood are ``max-age``,
``s-maxage``, ``stale-while-revalidate`` (delta-seconds) and ``no-cache``,
``no-store``, ``immutable``, ``private``, ``public`` (flags).  The qualified
forms ``no-cache="field"`` and ``private="field"`` are treated as their
unqualified forms, which is the conservative reading RFC 9111 allows.

A delta-seconds value must be a non-negative integer, optionally quoted.  A
missing, negative or non-integer value is never raised as an error: the
directive is recorded in :attr:`CacheControl.invalid` and its value is left
as ``None``.  When a directive repeats, the first occurrence wins.  Values
above ``2**31`` are capped at ``2**31`` (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` (section 4.2.1) and :func:`current_age`
(section 4.2.3) implement the RFC calculations, and :func:`decide_cache_action`
combines them into one of four deterministic actions:

``bypass``
    The response must not be stored or served from cache: ``no-store`` on
    the request or response, ``private`` in a shared cache, or an
    authenticated request answered without ``public`` or ``s-maxage`` in a
    shared cache.
``revalidate``
    The stored response has to be validated with the origin first:
    ``no-cache`` on the request or response, an age beyond the request's
    ``max-age``, or a stale response outside its ``stale-while-revalidate``
    window.  A response with invalid freshness information is stale.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while it is revalidated in the background.
``store_fresh``
    The response is fresh and may be stored and served as is.  A fresh
    ``immutable`` response ignores the request's ``no-cache`` and
    ``max-age`` (RFC 8246), so a reload does not revalidate it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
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


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value (or several field lines)."""
    if header is None:
        return CacheControl()
    lines = [header] if isinstance(header, str) else list(header)
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for line in lines:
        for directive in _split_directives(line):
            name, has_value, value = directive.partition("=")
            name = name.strip().lower()
            if name in _DELTA_DIRECTIVES:
                if name in deltas or name in invalid:
                    continue
                seconds = parse_delta_seconds(value) if has_value else None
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
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``.  A response without
    a usable lifetime, or with an invalid one, has a lifetime of ``0``.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int | None = None,
) -> int:
    """Return the stored response's current age in whole seconds.

    Times are epoch seconds.  ``date_value`` is the response's ``Date`` and
    ``age_value`` its ``Age`` header (see :func:`parse_delta_seconds`); either
    may be ``None`` when absent or malformed.
    """
    date = response_time if date_value is None else date_value
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    age: int,
    *,
    shared: bool = False,
    authenticated: bool = False,
) -> CacheDecision:
    """Decide what a private or ``shared`` cache does with a stored response.

    ``age`` is the response's current age (see :func:`current_age`) and
    ``authenticated`` says whether the request carried ``Authorization``.
    """
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in a shared cache")
    shareable = response.public or response.s_maxage is not None
    if shared and authenticated and not shareable:
        return decision(BYPASS, "authenticated request without public or s-maxage")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")

    fresh = lifetime > age
    if fresh and response.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return decision(SERVE_STALE, "within stale-while-revalidate")
    return decision(REVALIDATE, "stale")
