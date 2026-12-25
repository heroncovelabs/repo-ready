"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Directive names are matched case-insensitively. Delta-seconds values must be
non-negative integers (RFC 9111 section 1.2.2); malformed values are never
raised as errors but recorded in ``CacheControl.invalid``. A response whose
applicable freshness directive is malformed is treated as stale, as
RFC 9111 section 4.2.1 encourages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: values above 2**31 are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)

_DIGITS = re.compile(r"[0-9]+")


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
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of evaluating a cached response against a request."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse a delta-seconds value, returning ``None`` when malformed."""
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for char in header:
        if char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one Cache-Control field value or several field lines.

    Only the first occurrence of a directive is honoured (RFC 9111 section
    4.2.1); unknown directives are ignored.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    values: dict[str, int | bool | None] = {}
    invalid: list[str] = []
    for part in _split_directives(header):
        name, has_value, raw = part.partition("=")
        name = name.strip().lower()
        if not name or name in values:
            continue
        if name in DELTA_DIRECTIVES:
            raw = raw.strip()
            if len(raw) >= 2 and raw[0] == raw[-1] == '"':
                raw = raw[1:-1]
            seconds = parse_delta_seconds(raw if has_value else None)
            if seconds is None:
                invalid.append(name)
            values[name] = seconds
        elif name in FLAG_DIRECTIVES:
            values[name] = True

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache=bool(values.get("no-cache")),
        no_store=bool(values.get("no-store")),
        immutable=bool(values.get("immutable")),
        private=bool(values.get("private")),
        public=bool(values.get("public")),
        must_revalidate=bool(values.get("must-revalidate")),
        proxy_revalidate=bool(values.get("proxy-revalidate")),
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. Without explicit, valid freshness information the response
    is considered stale (lifetime 0).
    """
    if shared and "s-maxage" in response.invalid:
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
    age_header: str | None = None,
) -> int:
    """Current age in whole seconds (RFC 9111 section 4.2.3).

    A malformed ``Age`` header is ignored; negative intermediate values are
    clamped so clock skew never yields a negative age.
    """
    age_value = parse_delta_seconds(age_header.strip() if age_header else None) or 0
    apparent_age = max(0.0, response_time - date_value)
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
) -> CacheDecision:
    """Choose a deterministic cache action for a stored response."""
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    if age < lifetime:
        if response.immutable:
            return result(STORE_FRESH, "fresh and immutable")
        if request.no_cache:
            return result(REVALIDATE, "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")

    # RFC 9111 section 4.2.4: these directives forbid serving stale content;
    # s-maxage implies proxy-revalidate for shared caches.
    forbids_stale = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate
    if not forbids_stale and window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")


def evaluate(
    request_header: str | Iterable[str] | None,
    response_header: str | Iterable[str] | None,
    *,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Parse both Cache-Control headers and decide the cache action."""
    return decide(
        parse_cache_control(request_header),
        parse_cache_control(response_header),
        shared=shared,
        age=age,
    )
