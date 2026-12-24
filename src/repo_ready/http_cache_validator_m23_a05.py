"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched case-insensitively,
the first occurrence of a directive wins, and malformed delta-seconds values
(negative, non-integer, missing) are recorded in ``invalid`` instead of
raising.

``evaluate_cache`` combines both headers with the response's age information
and returns one deterministic :class:`CacheDecision`:

- ``bypass``: ``no-store`` on either side, ``private`` in a shared cache, or a
  shared cache asked to reuse an authorized response not marked reusable;
- ``revalidate``: ``no-cache``, a request ``max-age`` the response exceeds,
  or a stale response outside its ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response within its ``stale-while-revalidate``
  window, to be served while it is revalidated in the background;
- ``store_fresh``: a fresh response that can be reused as is.

Freshness follows RFC 9111 section 4.2.1 (``s-maxage`` overrides ``max-age``
in shared caches only, then ``Expires`` minus ``Date``); a response with an
invalid freshness directive is treated as stale.  Age follows section 4.2.3.
Qualified ``no-cache`` and ``private`` (with field names) are handled like
their unqualified forms, which is the conservative choice.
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
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, or return ``None`` if malformed.

    Only non-empty runs of ASCII digits are valid; signs, decimals and other
    characters are rejected.  Values above ``2**31`` are clamped to it.
    """
    if value is None:
        return None
    value = value.strip()
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``invalid``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control header value."""
    if not header:
        return CacheControl()
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value)) if has_value else None
            if seconds is None:
                invalid.append(name)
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
        invalid=tuple(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds.

    ``expires`` and ``date`` are the parsed ``Expires`` and ``Date`` header
    values in epoch seconds.  Invalid freshness directives yield ``0`` (stale),
    as does a response with no explicit freshness information.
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
    age_value: int,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the response's current age in seconds (RFC 9111 section 4.2.3)."""
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`evaluate_cache`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]

    @property
    def fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def evaluate_cache(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
    authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a request.

    ``age`` is the response's current age in seconds (see :func:`current_age`)
    and ``authorization`` tells whether the request carried credentials.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    reasons = [f"invalid {side} directive: {name}"
               for side, parsed in (("request", request), ("response", response))
               for name in parsed.invalid]

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if request.no_store or response.no_store:
        return decide(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return decide(BYPASS, "private response in a shared cache")
    if shared and authorization and not (response.public or response.s_maxage is not None):
        return decide(BYPASS, "authorized request without public or s-maxage")
    if response.no_cache:
        return decide(REVALIDATE, "response requires revalidation (no-cache)")
    fresh = lifetime > age
    if fresh and response.immutable:
        return decide(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decide(REVALIDATE, "request requires revalidation (no-cache)")
    if request.max_age is not None and age > request.max_age:
        return decide(REVALIDATE, "response older than request max-age")
    if fresh:
        return decide(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decide(SERVE_STALE, "stale within stale-while-revalidate window")
    return decide(REVALIDATE, "response is stale")
