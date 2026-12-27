"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively; malformed delta-seconds values (negative, fractional or
non-numeric) never raise, they are recorded in ``CacheControl.invalid`` and
the directive is treated as absent.

``freshness_lifetime`` (RFC 9111 section 4.2.1) and ``current_age`` (section
4.2.3) implement the standard calculations, and ``decide`` combines them into
one deterministic action:

- ``bypass``: the response must not be stored or served from cache
  (``no-store`` anywhere, or ``private`` in a shared cache);
- ``store_fresh``: the cached response is fresh and may be served as is;
- ``serve_stale``: the response is stale but within ``stale-while-revalidate``,
  so it may be served while revalidating in the background;
- ``revalidate``: the cache must validate with the origin before serving.

Only the Python standard library is used.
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
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than this are capped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-store", "immutable", "public")
_FIELD_LIST_DIRECTIVES = ("no-cache", "private")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to freshness decisions.

    ``no_cache`` and ``private`` are also set by their qualified forms
    (``no-cache="Set-Cookie"``), whose field names are kept, lower-cased, in
    ``no_cache_fields`` and ``private_fields``; like most caches this module
    then treats the whole response conservatively.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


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
    return [part.strip() for part in parts if part.strip()]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` when it is malformed."""
    if value is None:
        return None
    value = _unquote(value.strip())
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; never raises on bad input.

    When a delta-seconds directive appears more than once, the first valid
    occurrence wins (RFC 9111 section 4.2.1).  Unknown directives are ignored.
    """
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    fields: dict[str, list[str]] = {name: [] for name in _FIELD_LIST_DIRECTIVES}
    invalid: list[str] = []

    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if sep else None
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.append(directive)
            else:
                deltas.setdefault(name, seconds)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name in _FIELD_LIST_DIRECTIVES:
            flags.add(name)
            if value:
                fields[name].extend(
                    item.strip().lower()
                    for item in _unquote(value).split(",")
                    if item.strip()
                )

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_cache_fields=tuple(fields["no-cache"]),
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        private_fields=tuple(fields["private"]),
        public="public" in flags,
        invalid=tuple(invalid),
    )


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; malformed values yield ``None``."""
    return _parse_delta_seconds(value)


def _has_invalid(response: CacheControl, name: str) -> bool:
    return any(
        directive.partition("=")[0].strip().lower() == name
        for directive in response.invalid
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage``; then ``max-age``; then ``Expires``
    minus ``Date`` (both as epoch seconds).  A malformed ``max-age`` or
    (for shared caches) ``s-maxage`` that is not overridden by a valid one
    makes the response stale, as does the absence of any explicit lifetime:
    no heuristic freshness is applied.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if _has_invalid(response, "s-maxage"):
            return 0
    if response.max_age is not None:
        return response.max_age
    if _has_invalid(response, "max-age"):
        return 0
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
    """Current age in seconds (RFC 9111 section 4.2.3).

    A missing or malformed ``Age`` header counts as zero, and a missing
    ``Date`` falls back to ``response_time``.
    """
    age_value = parse_age(age_header) or 0
    date_value = response_time if date is None else date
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
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose the cache action for ``response`` of the given ``age``.

    ``age`` is the response's current age, as computed by :func:`current_age`.

    Precedence, first match wins: ``no-store`` (request or response), then
    ``private`` in a shared cache, then response ``no-cache``, then
    freshness.  A fresh response is served unless the request sends
    ``no-cache`` or a ``max-age`` it exceeds; ``immutable`` responses ignore
    those request directives while fresh (RFC 8246).  A stale response may be
    served within its ``stale-while-revalidate`` window, otherwise it must be
    revalidated.
    """
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store directive present")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response requires revalidation (no-cache)")

    if age < lifetime:
        if response.immutable:
            return result(STORE_FRESH, "fresh immutable response")
        if request.no_cache:
            return result(REVALIDATE, "request asks for revalidation (no-cache)")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "response older than request max-age")
        return result(STORE_FRESH, "response is fresh")

    staleness = age - lifetime
    swr = response.stale_while_revalidate
    if swr is not None and staleness <= swr and not request.no_cache:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
