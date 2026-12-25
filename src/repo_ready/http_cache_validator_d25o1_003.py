"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a ``CacheControl`` record.  Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
quoted values may contain commas.  Delta-seconds values that are negative,
non-integer or missing are never raised as errors: the directive is recorded
in ``CacheControl.malformed`` and its value becomes ``0``, so an invalid
``max-age`` makes the response stale (RFC 9111 section 4.2.1) and an invalid
``stale-while-revalidate`` grants no stale window.

``evaluate`` combines both headers with the timing of the exchange and
returns one deterministic action for a stored response:

* ``bypass`` - the response must not be served from this cache
  (``no-store`` on either side, or ``private`` in a shared cache);
* ``revalidate`` - a conditional request is required first;
* ``serve_stale`` - stale, but inside the ``stale-while-revalidate`` window;
* ``store_fresh`` - fresh, serve it as is.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means the directive is absent."""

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
    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; ``None`` or ``""`` yields defaults."""
    values: dict[str, object] = {}
    malformed: list[str] = []
    for item in _split_directives(header or ""):
        name, has_value, raw = item.partition("=")
        name = name.strip().lower()
        if not name or name in values or name in malformed:
            continue
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(raw if has_value else None)
            if seconds is None:
                malformed.append(name)
                seconds = 0
            values[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[name] = True
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in values,
        no_store="no-store" in values,
        immutable="immutable" in values,
        private="private" in values,
        public="public" in values,
        malformed=tuple(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """RFC 9111 section 4.2.1: s-maxage (shared only), then max-age, then Expires."""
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
    age: str | None = None,
) -> float:
    """RFC 9111 section 4.2.3 age calculation.

    ``date`` defaults to ``response_time``; an invalid ``Age`` header is
    ignored (section 5.1) and counts as zero.
    """
    date_value = response_time if date is None else date
    age_value = _parse_age_header(age)
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def evaluate(
    response_header: str | None,
    *,
    request_header: str | None = None,
    shared: bool = False,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a new request."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(
        response,
        shared=shared,
        date=response_time if date is None else date,
        expires=expires,
    )
    age_now = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=age,
    )

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, reason)

    if response.no_store or request.no_store:
        return decide(BYPASS, "no-store")
    if shared and response.private:
        return decide(BYPASS, "private response in shared cache")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache")
    if request.no_cache:
        return decide(REVALIDATE, "request no-cache")

    fresh = age_now < lifetime
    # RFC 8246: a fresh immutable response is not revalidated on reload.
    if request.max_age is not None and age_now > request.max_age:
        if not (fresh and response.immutable):
            return decide(REVALIDATE, "older than request max-age")
    if fresh:
        return decide(STORE_FRESH, "fresh")
    stale_window = response.stale_while_revalidate or 0
    if age_now < lifetime + stale_window:
        return decide(SERVE_STALE, "within stale-while-revalidate")
    return decide(REVALIDATE, "stale")


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    items: list[str] = []
    current: list[str] = []
    quoted = False
    escaped = False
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


def _parse_delta_seconds(raw: str | None) -> int | None:
    """Return a non-negative integer (clamped to 2^31), or ``None`` if invalid."""
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _parse_age_header(age: str | None) -> int:
    if age is None:
        return 0
    seconds = _parse_delta_seconds(age.split(",")[0])
    return 0 if seconds is None else seconds
