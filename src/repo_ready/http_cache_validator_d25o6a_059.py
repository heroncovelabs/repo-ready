"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively and quoted values are unwrapped.  Age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers (RFC 9111 section 1.2.2); anything else is never
raised as an error but recorded in :attr:`CacheControl.malformed` and the
directive is treated as absent.

``decide`` combines the request and response directives with timing data to
compute the freshness lifetime (section 4.2.1), the current age (section
4.2.3) and one deterministic action, checked in this order:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by
  a shared cache;
- ``revalidate``: a ``no-cache`` response, malformed freshness information
  (treated as stale per section 4.2.1), or a ``no-cache`` request for a
  response that is not fresh and ``immutable`` (RFC 8246);
- ``store_fresh``: the response is fresh and satisfies any request
  ``max-age`` limit;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window (RFC 5861);
- ``revalidate``: otherwise.

Field-qualified ``private="..."`` and ``no-cache="..."`` forms are handled
conservatively, as if they applied to the whole response.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "BYPASS",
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

# RFC 9111 section 1.2.2: delta-seconds larger than 2**31 are clamped to it.
_MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Age directives are ``None`` when absent or malformed; ``malformed`` lists
    the names of directives whose value was rejected, in header order.
    """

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
    """Outcome of :func:`decide` with the reasons that led to ``action``."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...] = field(default_factory=tuple)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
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
    """Return a clamped delta-seconds value, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored.  When an age directive repeats, the
    first valid value wins.
    """
    if not header:
        return CacheControl()
    values: dict[str, Any] = {}
    malformed: list[str] = []
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(raw_value if sep else None)
            if seconds is None:
                malformed.append(name)
            else:
                values.setdefault(_AGE_DIRECTIVES[name], seconds)
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, malformed=tuple(malformed))


def parse_age_header(value: str | None) -> int | None:
    """Parse an ``Age`` header; ``None`` when absent or malformed."""
    return _parse_delta_seconds(value)


def _malformed_freshness(response: CacheControl, *, shared: bool) -> tuple[str, ...]:
    """Malformed directives that would otherwise determine freshness."""
    relevant = ("max-age", "s-maxage") if shared else ("max-age",)
    return tuple(name for name in response.malformed if name in relevant)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    ``s-maxage`` applies to shared caches only and overrides ``max-age``,
    which in turn overrides ``expires - date``.  Malformed ``max-age`` or
    ``s-maxage`` makes the response stale (lifetime 0).  No heuristic
    freshness is applied.
    """
    if _malformed_freshness(response, shared=shared):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int | None = None,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3.

    Times are seconds since the epoch.  A missing ``date`` contributes no
    apparent age and a missing ``age`` counts as zero.
    """
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    expires: float | None = None,
    age: int | None = None,
) -> CacheDecision:
    """Choose the cache action for a stored ``response`` and a new ``request``."""
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    age_now = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=age,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, (reason,))

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing or reusing the response")
    if shared and response.private:
        return result(BYPASS, "private response must not be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation before reuse")
    malformed = _malformed_freshness(response, shared=shared)
    if malformed:
        return result(REVALIDATE, "malformed freshness directives: " + ", ".join(malformed))

    fresh = age_now < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache requires validation")
    if fresh:
        if request.max_age is not None and age_now > request.max_age:
            return result(REVALIDATE, "current age exceeds request max-age")
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age_now < lifetime + window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
