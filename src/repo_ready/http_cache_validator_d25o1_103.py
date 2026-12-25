"""Parse ``Cache-Control`` headers and decide how a cache treats a response.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861 /
RFC 8246 for ``stale-while-revalidate`` and ``immutable``.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
field value (a string, an iterable of field lines, or ``None``) into a
:class:`CacheControl`.  Directive names are matched case-insensitively,
commas inside quoted strings do not split directives, and quoted arguments
(``max-age="60"``) are accepted as RFC 9111 section 5.2 asks of recipients.
When a directive repeats, its first occurrence wins.

Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) take
delta-seconds: one or more ASCII digits, capped at :data:`MAX_DELTA_SECONDS`.
A missing, negative or non-integer argument never raises; the directive is
left unset and its name is recorded in :attr:`CacheControl.malformed`.  A
response with a malformed freshness directive is treated as stale, as
RFC 9111 section 4.2.1 encourages.

:func:`freshness_lifetime` and :func:`compute_current_age` implement
sections 4.2.1 and 4.2.3, and :func:`evaluate_cache` combines them into one
of four actions:

``bypass``
    ``no-store`` on the request or the response, or a ``private`` response
    in a shared cache.  The response must not be stored or served from cache.
``revalidate``
    The response carries ``no-cache``, the request carries ``no-cache``, the
    request's ``max-age`` is below the current age (ignored for a fresh
    ``immutable`` response), or the response is stale outside its
    ``stale-while-revalidate`` window.
``store_fresh``
    The response is fresh: its freshness lifetime exceeds its current age.
``serve_stale``
    The response is stale but within ``stale-while-revalidate`` seconds of
    its lifetime, so it may be served while a revalidation runs.
"""

from __future__ import annotations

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
    "compute_current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Largest delta-seconds value kept; larger values are capped (RFC 9111 1.2.2).
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}

HeaderValue = str | Iterable[str] | None


@dataclass(frozen=True)
class CacheControl:
    """The recognised directives of one ``Cache-Control`` header."""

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
    """What a cache should do with a response, and why."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is not valid."""
    if value is None:
        return None
    value = _unquote(value.strip())
    if not (value.isascii() and value.isdigit()):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: HeaderValue) -> CacheControl:
    """Parse a ``Cache-Control`` field value into a :class:`CacheControl`."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)
    fields: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for item in _split_directives(header):
        name, has_value, value = item.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(value) if has_value else None
            if seconds is None:
                malformed.append(name)
            else:
                fields[_AGE_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, malformed=tuple(malformed))


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``.  A malformed
    directive that would have applied makes the lifetime zero, so the
    response is stale.  Without either directive the lifetime is zero; no
    heuristic freshness is assumed.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def compute_current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    All times are seconds since the epoch: ``date`` from the ``Date`` header,
    ``request_time`` and ``response_time`` when the request was sent and the
    response received, and ``now``.  A missing or malformed ``Age`` header
    counts as zero.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def evaluate_cache(
    response_header: HeaderValue,
    request_header: HeaderValue = None,
    *,
    current_age: int,
    shared: bool = False,
) -> CacheDecision:
    """Decide the cache action for a response of age ``current_age`` seconds.

    ``shared`` selects shared-cache rules (``s-maxage`` applies and
    ``private`` responses are bypassed) instead of private-cache rules.
    """
    if current_age < 0:
        raise ValueError(f"current_age must be non-negative, got {current_age}")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)
    fresh = lifetime > current_age

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, current_age)

    if response.no_store:
        return decide(BYPASS, "response no-store")
    if request.no_store:
        return decide(BYPASS, "request no-store")
    if shared and response.private:
        return decide(BYPASS, "private response in shared cache")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache")
    if request.no_cache:
        return decide(REVALIDATE, "request no-cache")
    if request.max_age is not None and current_age > request.max_age:
        if not (fresh and response.immutable):
            return decide(REVALIDATE, "older than request max-age")
    if fresh:
        return decide(STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and current_age < lifetime + window:
        return decide(SERVE_STALE, "within stale-while-revalidate")
    return decide(REVALIDATE, "stale")


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    items: list[str] = []
    current: list[str] = []
    quoted = escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            items.append("".join(current))
            current = []
            continue
        current.append(char)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _unquote(value: str) -> str:
    """Strip one pair of surrounding double quotes from ``value``."""
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value
