"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns one or more ``Cache-Control`` header values into a
:class:`CacheControl` record.  Directive names are matched case-insensitively,
commas inside quoted strings are respected, and the first occurrence of a
repeated directive wins (RFC 9111 section 4.2.1).  Delta-seconds arguments that
are negative, fractional or otherwise not a plain integer are never raised as
errors; the directive name is recorded in ``CacheControl.malformed`` instead.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` combines them into one of four deterministic actions:

* ``store_fresh`` - the stored response is fresh and may be used as is;
* ``revalidate``  - the cache must contact the origin before reuse;
* ``serve_stale`` - a stale response may be served while it is revalidated in
  the background (``stale-while-revalidate``, RFC 5861);
* ``bypass``      - the response must not be stored or served from this cache.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than this are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "immutable",
        "private",
        "public",
        "must-revalidate",
        "proxy-revalidate",
    }
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to caching decisions."""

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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` together with the figures it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse ``Cache-Control`` header value(s) into a :class:`CacheControl`."""
    if header is None:
        return CacheControl()
    lines = [header] if isinstance(header, str) else list(header)

    values: dict[str, int | bool] = {}
    malformed: list[str] = []
    for line in lines:
        for directive in _split_directives(line):
            name, sep, argument = directive.partition("=")
            name = name.strip().lower()
            if name in values or name in malformed:
                continue
            if name in _DELTA_DIRECTIVES:
                seconds = parse_delta_seconds(argument if sep else None)
                if seconds is None:
                    malformed.append(name)
                else:
                    values[name] = seconds
            elif name in _FLAG_DIRECTIVES:
                values[name] = True

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache=bool(values.get("no-cache", False)),
        no_store=bool(values.get("no-store", False)),
        immutable=bool(values.get("immutable", False)),
        private=bool(values.get("private", False)),
        public=bool(values.get("public", False)),
        must_revalidate=bool(values.get("must-revalidate", False)),
        proxy_revalidate=bool(values.get("proxy-revalidate", False)),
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

    A shared cache prefers ``s-maxage`` over ``max-age``; both take precedence
    over ``Expires - Date`` (epoch seconds).  An invalid governing directive
    makes the response stale, i.e. a lifetime of zero.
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
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 4.2.3); times are epoch seconds."""
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    request_header: str | Iterable[str] | None,
    response_header: str | Iterable[str] | None,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should treat a stored response of the given ``age``."""
    if age < 0:
        raise ValueError("age must be non-negative")
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")

    fresh = age < lifetime
    if fresh and response.immutable and not response.no_cache:
        return result(STORE_FRESH, "fresh immutable response")
    if response.no_cache or request.no_cache:
        return result(REVALIDATE, "no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result(REVALIDATE, "stale and must revalidate")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
