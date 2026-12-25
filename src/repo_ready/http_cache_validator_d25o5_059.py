"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl`. Directive names are matched
case-insensitively, quoted-string values are accepted, and when a directive
repeats its first occurrence wins (RFC 9111 section 4.2.1). Delta-seconds
values that are missing, negative or non-integer are never fatal: the
directive is dropped and its name is recorded in ``CacheControl.invalid``.

``decide`` combines both headers with a :class:`ResponseTiming` and picks one
deterministic action, checking these rules in order:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: response ``no-cache``, or request ``no-cache`` unless the
  response is ``immutable`` and still fresh;
- ``store_fresh``: the response is fresh and satisfies any request
  ``max-age``;
- ``serve_stale``: the response is stale but still inside its
  ``stale-while-revalidate`` window (RFC 5861);
- ``revalidate``: anything else.

A response with malformed freshness information is treated as stale, as
RFC 9111 section 4.2.1 recommends. Only the standard library is used.
"""

from __future__ import annotations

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
    "ResponseTiming",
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

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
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
    """Recognised directives of one ``Cache-Control`` field value."""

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
class ResponseTiming:
    """Clock readings in seconds used by the RFC 9111 age calculation.

    ``request_time`` and ``response_time`` are when the request was sent and
    the response received, ``now`` is the current time, ``date`` is the
    response ``Date`` header (if any) and ``age`` its ``Age`` header value.
    """

    request_time: float
    response_time: float
    now: float
    date: float | None = None
    age: int = 0


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: float
    reasons: tuple[str, ...]


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer from a delta-seconds value, else ``None``."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; ``None`` means no header."""
    if not header:
        return CacheControl()
    values: dict[str, object] = {}
    invalid: list[str] = []
    for directive in _split_directives(header):
        name, sep, raw = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            field = _DELTA_DIRECTIVES[name]
            seconds = parse_delta_seconds(raw if sep else None)
            if seconds is None:
                if name not in invalid:
                    invalid.append(name)
            else:
                values.setdefault(field, seconds)
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, invalid=tuple(invalid))  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    A shared cache prefers ``s-maxage`` over ``max-age``. Malformed or
    missing freshness information yields ``0`` (the response is stale).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(timing: ResponseTiming) -> float:
    """Current age in seconds per RFC 9111 section 4.2.3."""
    if isinstance(timing.age, bool) or not isinstance(timing.age, int) or timing.age < 0:
        raise ValueError("age must be a non-negative integer")
    apparent_age = 0.0
    if timing.date is not None:
        apparent_age = max(0.0, timing.response_time - timing.date)
    response_delay = max(0.0, timing.response_time - timing.request_time)
    corrected_age_value = timing.age + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, timing.now - timing.response_time)
    return corrected_initial_age + resident_time


def decide(
    request_header: str | None,
    response_header: str | None,
    timing: ResponseTiming,
    *,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored response and a new request."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared)
    age = current_age(timing)
    fresh = lifetime > age

    def result(action: str, *reasons: str) -> CacheDecision:
        invalid = tuple(f"ignored malformed response {name}" for name in response.invalid)
        invalid += tuple(f"ignored malformed request {name}" for name in request.invalid)
        return CacheDecision(action, lifetime, age, reasons + invalid)

    if response.no_store:
        return result(BYPASS, "response no-store")
    if request.no_store:
        return result(BYPASS, "request no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache and not (response.immutable and fresh):
        return result(REVALIDATE, "request no-cache")
    if fresh:
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
