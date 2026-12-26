"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a ``CacheControl`` value. Directive names are matched case-insensitively.
Delta-seconds arguments (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers (RFC 9111 section 1.2.2); malformed or
conflicting values are recorded in ``CacheControl.invalid`` instead of raising.
A response with invalid freshness information is treated as stale
(RFC 9111 section 4.2.1).

``decide`` combines a response's directives, its current age (see
``current_age``, RFC 9111 section 4.2.3) and optional request directives into
one of four deterministic actions:

* ``store_fresh``  - the stored response is fresh and may be served as is;
* ``revalidate``   - the stored response must be validated with the origin;
* ``serve_stale``  - the response is stale but inside its
  ``stale-while-revalidate`` window (RFC 5861), so it may be served while a
  background revalidation runs;
* ``bypass``       - the cache must not store or serve the response.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: values larger than 2**31 are capped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()

    @property
    def has_invalid_freshness(self) -> bool:
        return any(name in ("max-age", "s-maxage") for name in self.invalid)


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value; return None when malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; unknown directives are ignored."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if sep else None
            if seconds is None or deltas.get(name, seconds) != seconds:
                invalid.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. no-cache="Set-Cookie") are treated as the bare directive.
            flags.add(name)
    for name in invalid:
        deltas.pop(name, None)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(dict.fromkeys(invalid)),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``. Responses without
    explicit or with invalid freshness information get a lifetime of 0.
    """
    if response.has_invalid_freshness:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int | None = 0,
) -> float:
    """Compute the current age in seconds (RFC 9111 section 4.2.3).

    ``age_value`` is the parsed ``Age`` header; pass None when it was malformed.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response_header: str | None,
    age: float,
    *,
    request_header: str | None = None,
    shared: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.has_invalid_freshness:
        return result(REVALIDATE, "invalid request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and not response.has_invalid_freshness and staleness <= window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
