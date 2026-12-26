"""Parse HTTP ``Cache-Control`` headers and decide cache actions (RFC 9111).

:func:`parse_cache_control` turns a request or response ``Cache-Control``
field value into a :class:`CacheControl`.  Directive names are matched
case-insensitively, list members may carry quoted arguments containing
commas (``private="Set-Cookie, X-Foo"``), and unknown directives are ignored.

Delta-seconds arguments (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers, optionally quoted.  A negative, fractional,
missing or otherwise non-integer argument never raises: the directive is left
unset and its name is recorded in :attr:`CacheControl.malformed`.  Following
RFC 9111 section 4.2.1, a response whose applicable freshness directive is
malformed is treated as stale (freshness lifetime ``0``).  When a directive is
repeated, the first occurrence wins.  Values above 2**31 are clamped to 2**31
(RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3, and :func:`decide` combines them into one deterministic action:

``bypass``
    Do not use or store a cached response: ``no-store`` on the request or
    response, or a ``private`` response seen by a shared cache.
``revalidate``
    A stored response exists but must be validated with the origin first.
``store_fresh``
    The response is fresh and may be stored and served as is.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while a background revalidation runs.

Precedence is ``bypass`` > forced revalidation (``no-cache``) > freshness >
``stale-while-revalidate`` > ``revalidate``.  A fresh ``immutable`` response
ignores request ``no-cache`` and ``max-age`` (RFC 8246).  ``must-revalidate``
(and ``proxy-revalidate`` for shared caches) forbids serving stale.

Only the Python standard library is used.
"""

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
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; unset delta values are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if invalid."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_members(header: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
    members: list[str] = []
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
            members.append("".join(current))
            current = []
            continue
        current.append(char)
    members.append("".join(current))
    return [member.strip() for member in members if member.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; ``None`` or ``""`` means none."""
    values: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for member in _split_members(header or ""):
        name, sep, argument = member.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(argument if sep else None)
            if seconds is None:
                malformed.append(name)
            else:
                values[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, malformed=tuple(malformed))


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``.  A malformed applicable directive or no explicit lifetime
    yields ``0`` (stale).
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    age_value: int,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch; ``age_value`` is the parsed ``Age``
    header (use ``0`` when absent or invalid).  Negative intermediate values
    from clock skew are clamped to zero.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide the cache action for a response of ``age`` seconds."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    age = max(0, age)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = lifetime > age
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if "max-age" in request.malformed:
        return result(REVALIDATE, "malformed request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result(REVALIDATE, "stale and must revalidate")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
