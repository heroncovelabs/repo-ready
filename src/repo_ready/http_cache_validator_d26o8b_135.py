"""Parse ``Cache-Control`` headers and decide what an HTTP cache should do.

Pure standard library, following RFC 9111 (HTTP Caching) plus RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header.  Directive names are case-insensitive, quoted values are unquoted and
commas inside quoted strings do not split directives.  When a directive
appears more than once the first occurrence wins.  Unknown directives are
ignored.  The delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must hold a non-negative integer; a missing,
negative, fractional or otherwise non-numeric value is rejected -- the
directive's value is left as ``None`` and its name is listed in
:attr:`CacheControl.invalid` -- and never raises.  Values beyond
:data:`MAX_DELTA_SECONDS` are clamped to it (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` uses ``s-maxage`` in a shared cache, otherwise
``max-age``.  A response whose governing directive is malformed is treated as
already stale (lifetime 0), as RFC 9111 section 4.2.1 encourages; with no
explicit lifetime at all the lifetime is also 0 (no heuristic freshness).

:func:`current_age` implements the age calculation of RFC 9111 section 4.2.3.

:func:`decide_cache_action` returns one :class:`CacheAction`, checked in this
order:

``bypass``
    ``no-store`` on the request or the response, or a ``private`` response in
    a shared cache: the response must not be stored or served from cache.
``revalidate``
    A ``no-cache`` response; a ``no-cache`` request (unless the response is
    fresh and ``immutable``); a request ``max-age`` the current age exceeds;
    or a stale response that may not be served stale.
``store_fresh``
    The response is fresh (current age below its freshness lifetime).
``serve_stale``
    The response is stale but still inside its ``stale-while-revalidate``
    window and neither ``must-revalidate`` nor, in a shared cache,
    ``proxy-revalidate`` or ``s-maxage`` (which implies it) forbids it.

Any other stale response is ``revalidate``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

#: Largest delta-seconds value kept; larger values are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)
_DIGITS = re.compile(r"[0-9]+")
# One directive: a token name, optionally followed by a token or quoted value.
_DIRECTIVE = re.compile(
    r'\s*([^\s=,"]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,"]*))?\s*(?:,|$)'
)


class CacheAction(StrEnum):
    """What a cache should do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    #: Names of delta-seconds directives whose value was malformed.
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action together with the figures it was based on."""

    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; never raises on bad input."""
    directives: dict[str, str | None] = {}
    text = header or ""
    position = 0
    while position < len(text):
        match = _DIRECTIVE.match(text, position)
        if match is None:
            # Skip a garbled fragment up to the next comma.
            comma = text.find(",", position)
            position = len(text) if comma == -1 else comma + 1
            continue
        position = match.end()
        name = match.group(1).lower()
        raw = match.group(2)
        directives.setdefault(name, None if raw is None else _unquote(raw))

    values: dict[str, int | None] = {}
    invalid: list[str] = []
    for name in _DELTA_DIRECTIVES:
        if name not in directives:
            values[name] = None
            continue
        values[name] = _parse_delta_seconds(directives[name])
        if values[name] is None:
            invalid.append(name)

    flags = {name: name in directives for name in _FLAG_DIRECTIVES}
    return CacheControl(
        max_age=values["max-age"],
        s_maxage=values["s-maxage"],
        stale_while_revalidate=values["stale-while-revalidate"],
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        must_revalidate=flags["must-revalidate"],
        proxy_revalidate=flags["proxy-revalidate"],
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Seconds the response stays fresh; ``s-maxage`` wins in shared caches."""
    has_s_maxage = response.s_maxage is not None or "s-maxage" in response.invalid
    if shared and has_s_maxage:
        return response.s_maxage or 0
    return response.max_age or 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_header: str | None = None,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3.

    Times are seconds since the epoch.  A missing ``date`` contributes no
    apparent age; a missing or malformed ``Age`` header counts as 0.
    """
    apparent_age = max(0, response_time - date) if date is not None else 0
    age_text = age_header.strip() if age_header else None
    age_value = _parse_delta_seconds(age_text) or 0
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, corrected_initial_age + resident_time)


def decide_cache_action(
    response_header: str | None,
    *,
    age: int,
    shared: bool,
    request_header: str | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache should do with a response.

    ``age`` is the response's current age in seconds (see
    :func:`current_age`); it must not be negative.
    """
    if age < 0:
        raise ValueError(f"age must not be negative, got {age}")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(CacheAction.BYPASS, "no-store forbids caching")
    if shared and response.private:
        return decision(CacheAction.BYPASS, "private response in a shared cache")
    if response.no_cache:
        return decision(CacheAction.REVALIDATE, "response no-cache requires validation")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return decision(CacheAction.REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return decision(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return decision(CacheAction.STORE_FRESH, "response is fresh")

    if response.must_revalidate:
        return decision(CacheAction.REVALIDATE, "stale and must-revalidate")
    if shared and (response.proxy_revalidate or response.s_maxage is not None):
        return decision(CacheAction.REVALIDATE, "stale and proxy-revalidate")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return decision(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decision(CacheAction.REVALIDATE, "response is stale")
