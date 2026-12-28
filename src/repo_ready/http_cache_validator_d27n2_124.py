"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are case-insensitive, quoted
values are unquoted, and the first occurrence of a repeated directive wins.
Malformed delta-seconds values (negative, fractional, non-numeric or
missing) never raise: the directive is dropped and its name is recorded in
``CacheControl.invalid``.  Per RFC 9111 section 4.2.1 a response whose
applicable freshness directive is invalid is treated as stale.

``decide`` combines a response, an optional request and the response's
current age into one deterministic action, checked in this order:

- ``bypass``: ``no-store`` on either side, ``private`` in a shared cache, or
  an authorized request in a shared cache without ``public``/``s-maxage``;
- ``revalidate``: response ``no-cache``, request ``max-age`` exceeded, or
  request ``no-cache`` (unless the response is fresh and ``immutable``);
- ``store_fresh``: the response is still fresh;
- ``serve_stale``: stale, but within the ``stale-while-revalidate`` window;
- ``revalidate``: stale beyond any window.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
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
    "compute_current_age",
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

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES: tuple[str, ...] = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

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
    """The action a cache should take, with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, or return ``None`` if malformed."""
    if value is None or not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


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
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    directives: dict[str, str | None] = {}
    for part in _split_directives(header or ""):
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if name and name not in directives:
            directives[name] = _unquote(value.strip()) if sep else None

    deltas: dict[str, int | None] = {}
    invalid: list[str] = []
    for name in _DELTA_DIRECTIVES:
        if name in directives:
            deltas[name] = parse_delta_seconds(directives[name])
            if deltas[name] is None:
                invalid.append(name)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in directives,
        no_store="no-store" in directives,
        immutable="immutable" in directives,
        private="private" in directives,
        public="public" in directives,
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``.  A missing or invalid applicable directive yields ``0``.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def compute_current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch; ``age_value`` is the ``Age`` header.
    """
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return int(corrected_initial_age + resident_time)


def _coerce(header: str | CacheControl | None) -> CacheControl:
    if isinstance(header, CacheControl):
        return header
    return parse_cache_control(header)


def decide(
    response: str | CacheControl | None,
    *,
    current_age: int,
    request: str | CacheControl | None = None,
    shared: bool = False,
    authorized: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle a stored response."""
    if current_age < 0:
        raise ValueError("current_age must be non-negative")
    resp = _coerce(response)
    req = _coerce(request)
    lifetime = freshness_lifetime(resp, shared=shared)
    fresh = current_age < lifetime

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if resp.no_store or req.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and resp.private:
        return result(BYPASS, "private response in a shared cache")
    if shared and authorized and not (resp.public or resp.s_maxage is not None):
        return result(BYPASS, "authorized request without public or s-maxage")
    if resp.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")
    if req.max_age is not None and current_age > req.max_age:
        return result(REVALIDATE, "older than request max-age")
    if req.no_cache and not (fresh and resp.immutable):
        return result(REVALIDATE, "request no-cache requires validation")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = resp.stale_while_revalidate
    if window is not None and current_age - lifetime < window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
