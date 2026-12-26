"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
value into a ``CacheControl`` record.  Directive names are matched
case-insensitively and quoted values are unquoted.  Delta-seconds directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) that are negative,
non-integer or empty are never raised; they are recorded in
``CacheControl.invalid`` and treated as making the response stale (RFC 9111
section 4.2.1).  When a directive repeats, the first occurrence wins.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3.  ``decide`` maps those inputs to one of four deterministic actions:

* ``bypass`` -- ``no-store`` on either side, or ``private`` in a shared cache.
* ``revalidate`` -- ``no-cache``, a request ``max-age`` the stored response
  exceeds, or a stale response outside its ``stale-while-revalidate`` window.
* ``serve_stale`` -- stale, but within ``stale-while-revalidate``.
* ``store_fresh`` -- the response is fresh and may be stored and served.

A fresh ``immutable`` response is served without revalidation even when the
request carries ``no-cache`` (RFC 8246).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds beyond 2**31 are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_DELTA_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; delta values are ``None`` when absent."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of ``decide``: the action plus the inputs that produced it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer for a delta-seconds value, else ``None``."""
    if value is None:
        return None
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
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
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on malformed input."""
    seen: set[str] = set()
    deltas: dict[str, int] = {}
    invalid: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            delta = parse_delta_seconds(_unquote(raw_value)) if sep else None
            if delta is None:
                invalid.add(name)
            else:
                deltas[name] = delta
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in seen,
        no_store="no-store" in seen,
        immutable="immutable" in seen,
        private="private" in seen,
        public="public" in seen,
        invalid=frozenset(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both prefer
    ``Expires - Date``.  A malformed governing directive yields ``0``, as does
    the absence of any explicit freshness information.
    """
    if shared and ("s-maxage" in response.invalid or response.s_maxage is not None):
        return response.s_maxage or 0
    if "max-age" in response.invalid or response.max_age is not None:
        return response.max_age or 0
    if date is not None and expires is not None:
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
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    A malformed ``Age`` header is ignored (treated as ``0``); a missing
    ``Date`` falls back to ``response_time``.
    """
    age_value = parse_delta_seconds(age_header) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    lifetime: int,
    age: int,
) -> CacheDecision:
    """Choose the cache action for a stored response and incoming request."""
    request = request or CacheControl()

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = lifetime > age
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache")
    if "max-age" in request.invalid or (
        request.max_age is not None and age > request.max_age
    ):
        return result(REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(STORE_FRESH, "fresh")

    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")


def evaluate(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    expires: float | None = None,
    age_header: str | None = None,
) -> CacheDecision:
    """Parse both headers, compute lifetime and age, and return a decision."""
    response = parse_cache_control(response_header)
    return decide(
        response,
        parse_cache_control(request_header),
        shared=shared,
        lifetime=freshness_lifetime(
            response, shared=shared, date=date, expires=expires
        ),
        age=current_age(
            request_time=request_time,
            response_time=response_time,
            now=now,
            date=date,
            age_header=age_header,
        ),
    )
