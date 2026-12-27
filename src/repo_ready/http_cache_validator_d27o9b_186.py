"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl`. Directive names are matched case-insensitively, the
first occurrence of a repeated directive wins, and malformed delta-seconds
values (negative, fractional, non-numeric or missing) never raise: the
directive is recorded in :attr:`CacheControl.invalid` and its value is left
as ``None``.

``decide`` combines a response's and (optionally) a request's directives with
the stored response's current age and picks one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache; the cache must not use or store the response;
- ``revalidate``: ``no-cache``, a request ``max-age`` the response is older
  than, or a stale response outside its ``stale-while-revalidate`` window;
- ``serve_stale``: stale, but within ``stale-while-revalidate`` seconds;
- ``store_fresh``: the stored response is fresh and may be served as is.

Following RFC 9111 section 4.2.1, a response whose ``max-age`` (or, in a
shared cache, ``s-maxage``) is malformed is treated as stale. Malformed
request directives are ignored. Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2^31.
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
    """Parsed Cache-Control directives; delta values are seconds or ``None``."""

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
    """The chosen action plus the inputs and reasons that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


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
    """Return the delta-seconds value, or ``None`` if it is not ``1*DIGIT``."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; unknown directives are ignored."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")

    values: dict[str, object] = {}
    invalid: list[str] = []
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if sep else None
        if name in _DELTA_DIRECTIVES:
            attr = _DELTA_DIRECTIVES[name]
            if attr in values or name in invalid:
                continue
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                values[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-qualified forms (``private="Set-Cookie"``) are honoured as
            # the unqualified directive, which is the more restrictive reading.
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, invalid=tuple(invalid))  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    A shared cache prefers ``s-maxage`` over ``max-age``. Malformed values of
    the governing directive make the response stale (lifetime ``0``), as does
    the absence of any explicit freshness information.
    """
    if shared and (response.s_maxage is not None or "s-maxage" in response.invalid):
        return response.s_maxage or 0
    return response.max_age or 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
    age_value: int = 0,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3.

    All times are seconds since the epoch; ``age_value`` is the received
    ``Age`` header value.
    """
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Pick the cache action for a stored response that is ``age`` seconds old."""
    if age < 0:
        raise ValueError("age must be non-negative")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, *reasons: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reasons)

    if response.no_store:
        return result(BYPASS, "response has no-store")
    if request.no_store:
        return result(BYPASS, "request has no-store")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response has no-cache")
    if request.no_cache:
        return result(REVALIDATE, "request has no-cache")

    fresh = lifetime > age
    if request.max_age is not None and age > request.max_age:
        if not (fresh and response.immutable):
            return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    window = response.stale_while_revalidate or 0
    if age < lifetime + window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
