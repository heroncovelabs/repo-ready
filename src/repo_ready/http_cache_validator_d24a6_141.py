"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
quoted values may contain commas, and the first occurrence of a directive
wins. Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers (RFC 9111 section 1.2.2); anything else, such as
``-5``, ``1.5`` or a missing value, is recorded in ``CacheControl.invalid``
instead of raising.

``compute_freshness_lifetime`` and ``compute_current_age`` follow RFC 9111
sections 4.2.1 and 4.2.3. ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response in a shared cache; nothing may be stored or reused;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``revalidate``: everything else, including ``no-cache`` and responses whose
  freshness information is malformed (which RFC 9111 says to treat as stale).

Field-name qualified forms (``no-cache="Set-Cookie"``, ``private="..."``) are
handled conservatively as their unqualified forms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped here.
_MAX_DELTA_SECONDS = 2**31
_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; malformed age directives are ``None``."""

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
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(raw: str | None) -> int | None:
    """Return ``raw`` as delta-seconds, or ``None`` if it is not a non-negative integer."""
    if raw is None or not _DELTA_SECONDS_RE.fullmatch(raw.strip()):
        return None
    return min(int(raw), _MAX_DELTA_SECONDS)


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
    """Parse a Cache-Control header value; never raises on malformed input."""
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    seen: set[str] = set()
    for part in _split_directives(header or ""):
        name, has_value, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            value = parse_delta_seconds(_unquote(raw_value.strip())) if has_value else None
            if value is None:
                invalid.add(name)
            ages[name] = value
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
        invalid=frozenset(invalid),
    )


def compute_freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. ``expires`` and ``date`` are epoch seconds used as a fallback.
    A malformed directive that would have been selected yields 0 (stale).
    """
    candidates = ("s-maxage", "max-age") if shared else ("max-age",)
    for name in candidates:
        if name in response.invalid:
            return 0
        value = response.s_maxage if name == "s-maxage" else response.max_age
        if value is not None:
            return value
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def compute_current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    age_value: int = 0,
    date_value: int | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3); times are epoch seconds."""
    if age_value < 0:
        raise ValueError("age_value must be non-negative")
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    apparent_age = 0 if date_value is None else max(0, response_time - date_value)
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    return corrected_initial_age + (now - response_time)


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    current_age: int,
    expires: int | None = None,
    date: int | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a request."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = compute_freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing or reusing the response")
    if shared and response.private:
        return result(BYPASS, "private response must not be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = current_age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and current_age > request.max_age:
        return result(REVALIDATE, "response is older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and current_age < lifetime + swr:
        return result(SERVE_STALE, "response is within its stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
