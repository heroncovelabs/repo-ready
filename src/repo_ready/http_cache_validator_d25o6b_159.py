"""Parse ``Cache-Control`` headers and decide how a cache handles a request.

Implements the parts of RFC 9111 needed to answer "may this stored response
be reused?": directive parsing (section 5.2), freshness lifetime (4.2.1),
current age (4.2.3), plus the ``immutable`` (RFC 8246) and
``stale-while-revalidate`` (RFC 5861) extensions.

Directive names are case-insensitive.  Malformed delta-seconds values
(negative, non-integer, missing) never raise: the directive is recorded in
:attr:`CacheControl.invalid` and handled conservatively.  An invalid
``max-age``/``s-maxage`` makes the response stale (as RFC 9111 4.2.1
encourages), while an invalid ``stale-while-revalidate`` is ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 1.2.2: delta-seconds larger than this are treated as this value.
MAX_DELTA_SECONDS = 2**31

_DIRECTIVE_RE = re.compile(
    r'\s*(?P<name>[^\s=,]+)\s*(?:=\s*(?P<value>"(?:[^"\\]|\\.)*"|[^\s,]*))?\s*(?:,|$)'
)
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to freshness decisions."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers it was based on."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer delta-seconds value, or ``None`` if malformed.

    The quoted form (``"60"``) is accepted; values are capped at
    :data:`MAX_DELTA_SECONDS`.
    """
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored; when a directive repeats, the first
    occurrence wins.
    """
    seen: dict[str, str | None] = {}
    for match in _DIRECTIVE_RE.finditer(header or ""):
        seen.setdefault(match.group("name").lower(), match.group("value"))

    invalid: set[str] = set()

    def seconds(name: str, *, on_invalid: int | None) -> int | None:
        if name not in seen:
            return None
        parsed = parse_delta_seconds(seen[name])
        if parsed is None:
            invalid.add(name)
            return on_invalid
        return parsed

    return CacheControl(
        max_age=seconds("max-age", on_invalid=0),
        s_maxage=seconds("s-maxage", on_invalid=0),
        stale_while_revalidate=seconds("stale-while-revalidate", on_invalid=None),
        no_cache="no-cache" in seen,
        no_store="no-store" in seen,
        must_revalidate="must-revalidate" in seen,
        immutable="immutable" in seen,
        private="private" in seen,
        public="public" in seen,
        invalid=frozenset(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    ``s-maxage`` overrides ``max-age`` in shared caches only.  Without either
    directive the lifetime is 0 (no heuristic freshness is applied).
    """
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
    age_header: str | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 4.2.3).

    Times are seconds since the epoch.  A missing ``Date`` contributes no
    apparent age; a missing or malformed ``Age`` header counts as 0.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = 0.0 if date_value is None else max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    age: float,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should answer a request from a stored response.

    ``age`` is the stored response's current age (see :func:`current_age`)
    and ``shared`` selects shared-cache (proxy/CDN) versus private-cache
    semantics.  Rules are checked from most to least restrictive, so the
    result is deterministic for any combination of directives.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared)
    fresh = age < lifetime

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    # RFC 8246: a fresh immutable response is reused even on reload.
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    if response.must_revalidate:
        return result(REVALIDATE, "stale with must-revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
