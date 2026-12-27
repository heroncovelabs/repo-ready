"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
quoted values are unquoted. Delta-seconds values (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; malformed values
are never raised as errors but recorded in :attr:`CacheControl.invalid`, and
an invalid freshness directive makes the response stale (RFC 9111 §4.2.1).

``freshness_lifetime`` and ``current_age`` implement RFC 9111 §4.2.1 and
§4.2.3. ``decide`` folds both into one deterministic action:

- ``bypass``: ``no-store`` on either message, or ``private`` in a shared cache;
- ``revalidate``: ``no-cache``, a request ``max-age`` the response exceeds, or
  a stale response that may not be served stale;
- ``serve_stale``: stale, but within ``stale-while-revalidate`` (RFC 5861);
- ``store_fresh``: the response is fresh and may be served from cache.

Heuristic freshness is out of scope: a response without explicit expiration
has a freshness lifetime of zero. Field-qualified ``private`` and
``no-cache`` are treated conservatively, like their unqualified forms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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

# RFC 9111 §1.2.2: delta-seconds too large to represent are clamped to 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)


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
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action plus the figures and reasons behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...] = field(default_factory=tuple)


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if char == "\\" and not escaped:
                escaped = True
                continue
            result.append(char)
            escaped = False
        return "".join(result)
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on malformed input."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    seen: set[str] = set()
    for part in _split_directives(header or ""):
        raw_name, has_value, raw_value = part.partition("=")
        name = raw_name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = None
            if has_value:
                seconds = parse_delta_seconds(_unquote(raw_value.strip()))
            if seconds is None:
                invalid.add(name)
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
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(sorted(invalid)),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """RFC 9111 §4.2.1: ``s-maxage`` (shared only), then ``max-age``, else 0."""
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
    age_header: str | None = None,
) -> int:
    """RFC 9111 §4.2.3 current age; a malformed ``Age`` header counts as 0."""
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored ``response`` of the given ``age``."""
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, *reasons: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reasons)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = lifetime > age
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache")
    if "max-age" in request.invalid:
        return result(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    # RFC 9111 §5.2.2.10: s-maxage implies proxy-revalidate for shared caches.
    has_s_maxage = response.s_maxage is not None or "s-maxage" in response.invalid
    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or has_s_maxage)
    )
    if must_revalidate:
        return result(REVALIDATE, "stale", "must revalidate")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "stale", "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
