"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads one or more ``Cache-Control`` field values
into a :class:`CacheControl`.  Directive names are case-insensitive, the first
occurrence of a repeated directive wins and unknown directives are ignored.
The delta-seconds arguments of ``max-age``, ``s-maxage`` and
``stale-while-revalidate`` must be non-negative integers, optionally quoted;
values above 2**31 are capped (RFC 9111 section 1.2.2).  A negative,
fractional, empty or otherwise non-numeric argument never raises: the
directive's value stays ``None`` and its name is recorded in
:attr:`CacheControl.malformed`.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111 sections
4.2.1 and 4.2.3.  A malformed lifetime directive makes the response stale, as
RFC 9111 encourages for invalid freshness information.  No heuristic
freshness is applied, so a response without an explicit lifetime is stale.

:func:`decide_cache_action` combines both with the request's directives into
one :class:`CacheAction`, checked in this order:

``bypass``
    ``no-store`` on the request or response, or ``private`` on a response
    held by a shared cache: the response must not be stored or reused.
``revalidate``
    ``no-cache`` on the request or response (field-name qualified forms are
    treated like the unqualified one), or a request ``max-age`` the cached
    response is older than.  A malformed request ``max-age`` counts as
    ``max-age=0``.  A fresh ``immutable`` response ignores the request
    ``max-age`` (a normal reload) but not a request ``no-cache`` (a forced
    reload).
``store_fresh``
    The response is fresh: its freshness lifetime exceeds its current age.
``serve_stale``
    The response is stale, but its current age is still below its freshness
    lifetime plus ``stale-while-revalidate``: it may be served while it is
    revalidated in the background.

Any other stale response gets ``revalidate``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

MAX_DELTA_SECONDS = 2**31
"""Largest delta-seconds value kept; larger values are capped to it."""

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


class CacheAction(StrEnum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Directives of one request's or response's ``Cache-Control`` header."""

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
    action: CacheAction
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return *value* as delta-seconds, or ``None`` when it is not valid."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_age(value: int | str | None) -> int:
    """Return the ``Age`` header value in seconds, ignoring an invalid one.

    A list-valued field uses its first member (RFC 9111 section 5.1).
    """
    if isinstance(value, int):
        return max(0, value)
    if value is None:
        return 0
    age = parse_delta_seconds(value.split(",", 1)[0])
    return 0 if age is None else age


def _split_directives(value: str) -> list[str]:
    """Split a field value on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
    for char in value:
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
    """Parse one ``Cache-Control`` field value, or several field lines."""
    if header is None:
        return CacheControl()
    lines = [header] if isinstance(header, str) else list(header)
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for line in lines:
        for directive in _split_directives(line):
            name, has_value, argument = directive.partition("=")
            name = name.strip().lower()
            if name in _DELTA_DIRECTIVES and name not in deltas:
                seconds = parse_delta_seconds(argument) if has_value else None
                deltas[name] = seconds
                if seconds is None:
                    malformed.append(name)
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


def _coerce(directives: CacheControl | str | Iterable[str] | None) -> CacheControl:
    if isinstance(directives, CacheControl):
        return directives
    return parse_cache_control(directives)


def freshness_lifetime(
    response: CacheControl | str | Iterable[str] | None, *, shared: bool
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.
    """
    cc = _coerce(response)
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if shared and "s-maxage" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_value: int | str | None = None,
) -> int:
    """Return the cached response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  *date_value* is the response's
    ``Date`` (the response time when absent) and *age_value* its ``Age``
    header, either already parsed or as the raw field value.
    """
    if date_value is None:
        date_value = response_time
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = parse_age(age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response: CacheControl | str | Iterable[str] | None,
    *,
    age: int,
    shared: bool,
    request: CacheControl | str | Iterable[str] | None = None,
) -> CacheDecision:
    """Decide how a cache holding *response* at current *age* may use it."""
    response_cc = _coerce(response)
    request_cc = _coerce(request)
    lifetime = freshness_lifetime(response_cc, shared=shared)
    age = max(0, age)

    def decision(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response_cc.no_store:
        return decision(CacheAction.BYPASS, "response has no-store")
    if request_cc.no_store:
        return decision(CacheAction.BYPASS, "request has no-store")
    if shared and response_cc.private:
        return decision(CacheAction.BYPASS, "private response in a shared cache")
    if response_cc.no_cache:
        return decision(CacheAction.REVALIDATE, "response has no-cache")
    if request_cc.no_cache:
        return decision(CacheAction.REVALIDATE, "request has no-cache")

    fresh = lifetime > age
    request_max_age = request_cc.max_age
    if request_max_age is None and "max-age" in request_cc.malformed:
        request_max_age = 0
    if request_max_age is not None and age > request_max_age:
        if not (fresh and response_cc.immutable):
            return decision(CacheAction.REVALIDATE, "older than request max-age")

    if fresh:
        return decision(CacheAction.STORE_FRESH, "response is fresh")
    swr = response_cc.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decision(CacheAction.REVALIDATE, "response is stale")
