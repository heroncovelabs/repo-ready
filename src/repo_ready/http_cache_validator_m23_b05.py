"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
the first occurrence of a repeated directive wins, and unknown directives are
ignored. Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be delta-seconds (RFC 9111 section 1.2.2); a negative, non-integer or
missing value is never raised as an error but recorded in
``CacheControl.invalid``.

``decide`` combines both headers with the response's current age (see
``current_age``) and returns one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by a
  shared cache;
- ``revalidate``: ``no-cache``, a request ``max-age`` the response exceeds, or a
  stale response with no usable ``stale-while-revalidate`` window;
- ``store_fresh``: the response is fresh;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window.

A malformed age directive never extends freshness: as RFC 9111 section 4.2.1
encourages, a response with invalid freshness information is treated as stale.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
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
    """Parsed Cache-Control directives; ``invalid`` names malformed ones."""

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
    """The chosen action plus the numbers and reason that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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
    """Return delta-seconds as an int, or ``None`` when malformed."""
    if value is None:
        return None
    value = value.strip()
    # RFC 9111 section 5.2: accept the quoted form too.
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not (value.isascii() and value.isdigit()):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; malformed parts never raise."""
    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(value if sep else None)
            if seconds is None:
                invalid.append(name)
            else:
                fields[_AGE_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (``private="Set-Cookie"``) are treated as
            # the unqualified directive, which is the conservative reading.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header; malformed values are ignored (``None``)."""
    return _parse_delta_seconds(value)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    Shared caches prefer ``s-maxage`` over ``max-age``; both fall back to
    ``expires - date`` (epoch seconds) and then to zero. An invalid directive
    that would have been used makes the lifetime zero.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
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
    age_value: int | None = None,
    date_value: float | None = None,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3."""
    apparent_age = 0.0
    if date_value is not None:
        apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Choose the cache action for a stored response that is ``age`` seconds old."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    fresh = lifetime > age

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")
    # RFC 8246: an immutable response is not revalidated while fresh.
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache requires validation")
    if "max-age" in request.invalid:
        return result(REVALIDATE, "request max-age is malformed")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "response is older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
