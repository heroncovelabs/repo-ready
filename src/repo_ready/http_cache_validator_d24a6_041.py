"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively; the delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be plain non-negative integers, optionally
quoted. Malformed values never raise: the directive name is recorded in
``CacheControl.invalid`` and freshness computations treat it as stale, as
RFC 9111 section 4.2.1 encourages. Duplicate directives keep the first
occurrence. Field-name qualified ``no-cache`` and ``private`` are treated as
their unqualified, more conservative forms.

``decide_cache_action`` combines both headers with the timing data of a
stored response and returns one of four deterministic actions:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache; ``no-store`` takes precedence over everything else;
- ``store_fresh``: the stored response is fresh and may be served as-is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``revalidate``: the response must be validated with the origin first.

Only the Python standard library is used. Timestamps are seconds since the
epoch; callers parse HTTP dates themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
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
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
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
_DIRECTIVE = re.compile(r'([^\s=,"]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,"]*))?\s*(?:,|$)')
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one ``Cache-Control`` header."""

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
    """Outcome of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds in ``value``, or ``None`` if it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _directives(header: str) -> tuple[list[tuple[str, str | None]], list[str]]:
    """Split ``header`` into ``(name, value)`` pairs and unparseable tokens."""
    pairs: list[tuple[str, str | None]] = []
    malformed: list[str] = []
    pos = 0
    while pos < len(header):
        if header[pos] in ", \t":
            pos += 1
            continue
        match = _DIRECTIVE.match(header, pos)
        if match is None:
            end = header.find(",", pos)
            end = len(header) if end == -1 else end
            malformed.append(header[pos:end].strip())
            pos = end + 1
            continue
        pairs.append((match.group(1).lower(), match.group(2)))
        pos = match.end()
    return pairs, malformed


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    if not header:
        return CacheControl()
    pairs, invalid = _directives(header)
    fields: dict[str, object] = {}
    for name, value in pairs:
        if name in _DELTA_DIRECTIVES:
            attr = _DELTA_DIRECTIVES[name]
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            elif attr not in fields:
                fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` overrides ``max-age`` in shared caches; ``Expires`` minus
    ``Date`` is the fallback. No heuristic freshness is applied, and a
    malformed applicable directive makes the response stale (lifetime 0).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    response_time: float,
    now: float,
    request_time: float | None = None,
    date: float | None = None,
    age: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``age`` is the raw ``Age`` header value; a malformed value is ignored.
    ``request_time`` and ``date`` default to ``response_time``.
    """
    request_time = response_time if request_time is None else request_time
    date = response_time if date is None else date
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    response_time: float,
    now: float,
    request_time: float | None = None,
    date: float | None = None,
    age: str | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a request for a stored response."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age_now = current_age(
        response_time=response_time,
        now=now,
        request_time=request_time,
        date=date,
        age=age,
    )

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return decision(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires validation")
    fresh = age_now < lifetime
    if fresh and response.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age_now > request.max_age:
        return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age_now - lifetime <= window:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
