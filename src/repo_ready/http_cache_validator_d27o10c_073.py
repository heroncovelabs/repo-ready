"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, commas inside quoted arguments are respected, and the
first occurrence of a repeated directive wins (RFC 9111 section 4.2.1).
Age-valued directives must be ``delta-seconds`` (RFC 9111 section 1.2.2);
negative, fractional, missing or otherwise non-integer values never raise,
they are recorded in :attr:`CacheControl.malformed` and treated as absent.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: ``no-cache``, a request ``max-age`` the stored response is
  too old for, a malformed freshness directive, or a response that is stale
  beyond any ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window;
- ``store_fresh``: a fresh response that can be reused as-is.

Qualified ``no-cache="field"`` and ``private="field"`` forms are handled
conservatively, exactly like their unqualified forms. Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "DELTA_SECONDS_MAX",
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

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2^31.
DELTA_SECONDS_MAX = 2**31

_AGE_DIRECTIVES: tuple[str, ...] = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES: tuple[str, ...] = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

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
    reasons: tuple[str, ...] = field(default=())


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative ``delta-seconds`` value, or ``None`` if invalid."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), DELTA_SECONDS_MAX)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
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
    """Parse a request or response ``Cache-Control`` header value."""
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            if name in ages:
                continue
            seconds = parse_delta_seconds(raw_value) if sep else None
            if seconds is None:
                malformed.append(name)
            ages[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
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
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage``, then ``max-age``, then
    ``Expires`` minus ``Date`` (both as epoch seconds). A malformed
    freshness directive makes the response stale, so the lifetime is 0.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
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
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds. An invalid ``Age`` header value is ignored.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should treat a stored response."""
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (reason,))

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation before reuse")

    freshness_keys = ("s-maxage", "max-age") if shared else ("max-age",)
    if any(key in response.malformed for key in freshness_keys):
        return result(REVALIDATE, "malformed freshness directive treated as stale")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "response is older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "stale response within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
