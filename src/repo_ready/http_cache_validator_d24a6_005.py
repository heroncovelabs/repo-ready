"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
the first occurrence of a repeated directive wins, and quoted values are
accepted (RFC 9111 section 5.2). Delta-seconds values that are negative,
non-integer or empty are never raised as errors: the directive is dropped and
its name is recorded in :attr:`CacheControl.malformed`.

``decide`` combines both headers with the RFC 9111 section 4.2.3 age
calculation and returns one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response reaching
  a shared cache; nothing may be stored or served from cache;
- ``revalidate``: ``no-cache`` on either side, a malformed freshness
  directive, a request ``max-age`` exceeded, or a stale response that may not
  be served stale;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window (RFC 5861), so it is served while a
  background revalidation runs;
- ``store_fresh``: the response is fresh and can be stored and served.

An ``immutable`` response (RFC 8246) that is still fresh ignores a request
``no-cache``, since its content will not change while fresh. Only the Python
standard library is used.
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

# RFC 9111 section 1.2.2: larger delta-seconds values are capped to 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to freshness decisions."""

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
    """The action a cache should take, with the numbers and reasons behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer for a delta-seconds value, else ``None``."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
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
    """Parse a ``Cache-Control`` header value; unknown directives are ignored."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    seen: set[str] = set()
    malformed: list[str] = []
    for directive in _split_directives(header or ""):
        name, has_value, value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value) if has_value else None
            if seconds is None:
                malformed.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``, then ``max-age``, then
    ``Expires - Date``. A malformed directive at the winning position makes
    the response stale (lifetime 0), as section 4.2.1 encourages.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.malformed:
        return 0
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int = 0,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3)."""
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = max(0, age) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    expires: float | None = None,
    age: int = 0,
) -> CacheDecision:
    """Decide how a shared or private cache handles a stored response."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age_now = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=age,
    )

    def result(action: str, *reasons: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, reasons)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store directive present")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")

    fresh = lifetime > age_now
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age_now > request.max_age:
        return result(REVALIDATE, "current age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    malformed = [name for name in ("max-age", "s-maxage") if name in response.malformed]
    if malformed:
        return result(REVALIDATE, f"malformed {', '.join(malformed)} treated as stale")
    # Section 4.2.4: an applicable s-maxage forbids serving stale responses.
    if shared and response.s_maxage is not None:
        return result(REVALIDATE, "stale response under s-maxage")
    window = response.stale_while_revalidate or 0
    if window > 0 and age_now - lifetime <= window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
