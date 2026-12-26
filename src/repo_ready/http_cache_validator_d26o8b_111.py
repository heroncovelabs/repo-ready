"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, quoted arguments are unquoted, and the first occurrence of
a repeated directive wins (RFC 9111 section 4.2.1). Malformed delta-seconds
arguments (negative, non-integer, missing) never raise: the directive is left
unset, its name is added to ``CacheControl.invalid`` and a message is recorded
in ``CacheControl.errors``.

``evaluate`` combines both headers with the timing inputs of a stored response
and returns a :class:`CacheDecision` holding the freshness lifetime
(section 4.2.1), the current age (section 4.2.3) and one action:

- ``bypass``: the response must not be used from or stored in this cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the response must be validated with the origin first
  (``no-cache``, stale, too old for the request's ``max-age``, or invalid
  freshness information);
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating;
- ``store_fresh``: the response is fresh and may be served as-is.

Qualified ``no-cache="field"`` and ``private="field"`` forms are treated as
their unqualified, more conservative versions. Times are integer seconds
since the epoch, so identical inputs always yield identical decisions.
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
    "evaluate",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds beyond what a cache can represent are
# treated as 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`evaluate` for one stored response."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    errors: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value: str | None = None
        if sep:
            value = raw_value.strip()
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.add(name)
                errors.append(f"{name}: invalid delta-seconds {value!r}")
            elif name in deltas:
                errors.append(f"{name}: duplicate directive ignored")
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
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``; every cache then falls back to
    ``max-age`` and finally to ``Expires`` minus ``Date``. Without explicit
    information the lifetime is 0 (no heuristic freshness).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age: str | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    ``age`` is the raw ``Age`` header value; a malformed value is ignored.
    """
    age_value = _parse_delta_seconds(age.strip() if age is not None else None) or 0
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def evaluate(
    response_header: str | None,
    *,
    request_header: str | None = None,
    shared: bool = False,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    expires: int | None = None,
    age: str | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age_now = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=age,
    )

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, reason)

    if response.no_store or request.no_store:
        return decide(BYPASS, "no-store directive present")
    if shared and response.private:
        return decide(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache requires validation")
    freshness_directives = {"max-age", "s-maxage"} if shared else {"max-age"}
    if response.invalid & freshness_directives:
        # RFC 9111 section 4.2.1: invalid freshness information means stale.
        return decide(REVALIDATE, "invalid freshness information")

    fresh = age_now < lifetime
    if fresh and response.immutable:
        return decide(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decide(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age_now > request.max_age:
        return decide(REVALIDATE, "older than request max-age")
    if fresh:
        return decide(STORE_FRESH, "response is fresh")

    # s-maxage carries proxy-revalidate semantics for shared caches (5.2.2.10).
    may_serve_stale = not (shared and response.s_maxage is not None)
    window = response.stale_while_revalidate
    if may_serve_stale and window is not None and age_now < lifetime + window:
        return decide(SERVE_STALE, "within stale-while-revalidate window")
    return decide(REVALIDATE, "response is stale")
