"""RFC 9111 Cache-Control parsing and a freshness/revalidation decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a ``CacheControl`` record. Directive names are matched
case-insensitively, the quoted form of delta-seconds (``max-age="60"``) is
accepted, and oversized values are clamped to 2**31 as RFC 9111 section 1.2.2
recommends. A delta-seconds directive whose value is missing, negative or not
an integer is not applied; its name is recorded in ``CacheControl.invalid``.
When a directive is repeated, the first occurrence wins.

``decide_cache_action`` computes the freshness lifetime (section 4.2.1) and the
current age (section 4.2.3) of a stored response, then picks one action:

- ``bypass``: the response must not be stored or served from this cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the cache must send a conditional request before use;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``store_fresh``: the response is fresh and may be stored and served.

Responses with invalid freshness information are treated as stale, per
section 4.2.1. Heuristic freshness is not applied: a response without
``max-age``, ``s-maxage`` or ``Expires`` has a freshness lifetime of zero.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than this are clamped to it.
MAX_DELTA_SECONDS = 2**31

DELTA_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")

# One directive: a token name with an optional token or quoted-string value.
_DIRECTIVE_RE = re.compile(
    r'\s*([^\s,=]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,]*))?\s*(?:,|$)'
)
_DIGITS_RE = re.compile(r"[0-9]+")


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
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer for ``value``, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DIGITS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; unknown directives are ignored."""
    flags: dict[str, bool] = {}
    deltas: dict[str, int] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name = match.group(1).lower()
        if name in seen:
            continue
        seen.add(name)
        if name in DELTA_SECONDS_DIRECTIVES:
            seconds = parse_delta_seconds(match.group(2))
            if seconds is None:
                invalid.append(name)
            else:
                deltas[name] = seconds
        else:
            flags[name] = True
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
        invalid=tuple(invalid),
    )


def _header(headers: Mapping[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return None


def _parse_http_date(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def freshness_lifetime(
    response_headers: Mapping[str, str], *, shared: bool, response_time: float
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1)."""
    cc = parse_cache_control(_header(response_headers, "cache-control"))
    if shared:
        if "s-maxage" in cc.invalid:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.invalid:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    expires_header = _header(response_headers, "expires")
    if expires_header is None:
        return 0
    expires = _parse_http_date(expires_header)
    if expires is None:
        return 0
    date = _parse_http_date(_header(response_headers, "date"))
    base = response_time if date is None else date
    return max(0, int(expires - base))


def current_age(
    response_headers: Mapping[str, str],
    *,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3)."""
    age_value = parse_delta_seconds(_header(response_headers, "age")) or 0
    date = _parse_http_date(_header(response_headers, "date"))
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response_headers: Mapping[str, str],
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    request_cache_control: str | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a request."""
    response_cc = parse_cache_control(_header(response_headers, "cache-control"))
    request_cc = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(
        response_headers, shared=shared, response_time=response_time
    )
    age = current_age(
        response_headers,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response_cc.no_store or request_cc.no_store:
        return decision(BYPASS, "no-store")
    if shared and response_cc.private:
        return decision(BYPASS, "private response in a shared cache")
    if response_cc.no_cache:
        return decision(REVALIDATE, "response no-cache")
    if request_cc.no_cache:
        return decision(REVALIDATE, "request no-cache")

    fresh = lifetime > age
    # RFC 8246: an immutable response is not revalidated on reload while fresh.
    if (
        request_cc.max_age is not None
        and age > request_cc.max_age
        and not (fresh and response_cc.immutable)
    ):
        return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    if response_cc.must_revalidate or (shared and response_cc.proxy_revalidate):
        return decision(REVALIDATE, "stale and must be revalidated")
    swr = response_cc.stale_while_revalidate
    if swr is not None and age <= lifetime + swr:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, "stale")
