"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched case-insensitively,
quoted arguments are unquoted, and the first occurrence of a repeated
directive wins.  Malformed delta-seconds arguments (negative, fractional,
missing, non-numeric) never raise: the directive is recorded in
``CacheControl.invalid`` with a message in ``CacheControl.errors``.

``evaluate`` combines the parsed headers with timing information to compute
the freshness lifetime (RFC 9111 §4.2.1), the current age (§4.2.3) and one
deterministic action:

- ``bypass``: the response must not be stored or reused (``no-store``,
  ``private`` in a shared cache, or an authorized request in a shared cache
  without ``public``/``s-maxage``/``must-revalidate``);
- ``revalidate``: the cached response must be validated with the origin;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``store_fresh``: the response is fresh and may be stored and reused.

Responses with malformed freshness directives are treated as stale, as
RFC 9111 §4.2.1 encourages.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
    "evaluate",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 §1.2.2: delta-seconds too large to represent are sent as 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_DIGITS = re.compile(r"[0-9]+")


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative delta-seconds value, or ``None`` if malformed."""
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds directives are ``None`` when absent or malformed; malformed
    ones are also listed in ``invalid``.  Qualified ``private``/``no-cache``
    forms (with field names) are treated as their unqualified forms.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()
    errors: tuple[str, ...] = ()


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = escaped = False
    for ch in header:
        if escaped:
            escaped = False
        elif in_quotes and ch == "\\":
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; never raises on bad input."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    errors: list[str] = []
    for part in _split_directives(header or ""):
        name, has_value, raw = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in invalid:
                continue
            value = _unquote(raw.strip()) if has_value else None
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.add(name)
                errors.append(f"{name}: expected non-negative integer seconds, got {value!r}")
            else:
                deltas[name] = seconds
        else:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=frozenset(invalid),
        errors=tuple(errors),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 §4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both caches fall
    back to ``expires - date``.  Malformed directives and missing freshness
    information yield ``0`` (stale); no heuristic freshness is applied.
    """
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_value: int = 0,
) -> int:
    """Return the current age in seconds (RFC 9111 §4.2.3).

    Times are epoch seconds; ``age_value`` is the parsed ``Age`` header.
    """
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    lifetime: int,
    age: int,
    shared: bool,
    has_authorization: bool = False,
) -> tuple[str, str]:
    """Return ``(action, reason)`` for a response of the given lifetime and age.

    ``immutable`` exempts a fresh response from request-driven revalidation
    (request ``no-cache`` or ``max-age``), per RFC 8246.
    """
    if request.no_store or response.no_store:
        return BYPASS, "no-store directive present"
    if shared and response.private:
        return BYPASS, "private response in a shared cache"
    if shared and has_authorization and not (
        response.public or response.s_maxage is not None or response.must_revalidate
    ):
        return BYPASS, "authorized request without public, s-maxage or must-revalidate"
    if response.no_cache:
        return REVALIDATE, "response no-cache"
    if age < lifetime:
        if not response.immutable:
            if request.no_cache:
                return REVALIDATE, "request no-cache"
            if "max-age" in request.invalid:
                return REVALIDATE, "malformed request max-age"
            if request.max_age is not None and age > request.max_age:
                return REVALIDATE, "age exceeds request max-age"
        return STORE_FRESH, "response is fresh"
    swr = response.stale_while_revalidate
    if (
        swr is not None
        and not request.no_cache
        and not response.must_revalidate
        and age < lifetime + swr
    ):
        return SERVE_STALE, "stale within stale-while-revalidate window"
    return REVALIDATE, "response is stale"


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`evaluate`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int
    errors: tuple[str, ...] = ()


def evaluate(
    request_header: str | None,
    response_header: str | None,
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    expires: int | None = None,
    age_header: str | None = None,
    shared: bool = False,
    has_authorization: bool = False,
) -> CacheDecision:
    """Parse both headers and decide what a cache should do with the response.

    A malformed ``Age`` header is ignored and reported in ``errors``.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    errors = [f"request {e}" for e in request.errors]
    errors += [f"response {e}" for e in response.errors]
    age_value = 0
    if age_header is not None:
        parsed_age = parse_delta_seconds(age_header.strip())
        if parsed_age is None:
            errors.append(f"age: expected non-negative integer seconds, got {age_header!r}")
        else:
            age_value = parsed_age
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age_value=age_value,
    )
    action, reason = decide(
        request,
        response,
        lifetime=lifetime,
        age=age,
        shared=shared,
        has_authorization=has_authorization,
    )
    return CacheDecision(action, reason, lifetime, age, tuple(errors))
