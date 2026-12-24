"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
quoted values may contain commas.  Delta-seconds values that are negative,
non-integer or missing are rejected: the directive is left unset and its name
is recorded in :attr:`CacheControl.invalid` instead of raising.

``evaluate_cache`` combines both headers with the timing of a stored response
and returns a :class:`CacheDecision` whose ``action`` is one of:

- ``bypass``: the response must not be stored or served from this cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the stored response must be validated with the origin
  (``no-cache``, a request ``max-age`` it exceeds, or it is stale);
- ``store_fresh``: the response is fresh and may be stored and served;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating.

Freshness lifetime follows RFC 9111 section 4.2.1 (``s-maxage`` overrides
``max-age`` in shared caches, then ``Expires - Date``; no heuristics) and
current age follows section 4.2.3.  A malformed directive that would govern
freshness makes the response stale, as section 4.2.1 recommends.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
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
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2^31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}

_DIGITS = re.compile(r"[0-9]+")


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Directives recognised in one ``Cache-Control`` header.

    Qualified forms such as ``private="Set-Cookie"`` are treated like their
    unqualified counterparts.  ``invalid`` lists delta-seconds directives
    whose value was malformed; those directives are left as ``None``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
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
    fields: dict[str, object] = {}
    invalid: set[str] = set()
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            value = raw_value.strip()
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            seconds = parse_delta_seconds(value) if sep else None
            if seconds is None:
                invalid.add(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=frozenset(invalid))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date_value: float | None = None,
    expires_value: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1)."""
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires_value is not None and date_value is not None:
        return max(0, int(expires_value - date_value))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    A missing or malformed ``Age`` header counts as zero, and a missing
    ``Date`` is taken to be ``response_time``.
    """
    age_value = parse_delta_seconds(age_header) or 0
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def _malformed_reasons(label: str, cache_control: CacheControl) -> list[str]:
    return [
        f"ignored malformed {label} {name} directive"
        for name in sorted(cache_control.invalid)
    ]


def evaluate_cache(
    response_cache_control: str | None,
    *,
    request_cache_control: str | None = None,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    expires_value: float | None = None,
    age_header: str | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache handles a stored response.

    Times are seconds since the epoch.  Precedence is ``bypass``, then
    ``no-cache`` revalidation, then freshness, then ``serve_stale``, and
    finally revalidation of a stale response.
    """
    response = parse_cache_control(response_cache_control)
    request = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(
        response, shared=shared, date_value=date_value, expires_value=expires_value
    )
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date_value=date_value,
        age_header=age_header,
    )
    reasons = _malformed_reasons("response", response) + _malformed_reasons(
        "request", request
    )

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if response.no_store:
        return decide(BYPASS, "response no-store forbids storing")
    if request.no_store:
        return decide(BYPASS, "request no-store forbids storing")
    if shared and response.private:
        return decide(BYPASS, "response is private and the cache is shared")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache requires validation")

    fresh = lifetime > age
    # RFC 8246: an immutable response is not revalidated while it is fresh.
    if not (fresh and response.immutable):
        if request.no_cache:
            return decide(REVALIDATE, "request no-cache requires validation")
        if request.max_age is not None and age > request.max_age:
            return decide(REVALIDATE, "current age exceeds request max-age")

    if fresh:
        return decide(STORE_FRESH, f"fresh for another {lifetime - age}s")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decide(SERVE_STALE, "stale but within stale-while-revalidate window")
    return decide(REVALIDATE, "response is stale")
