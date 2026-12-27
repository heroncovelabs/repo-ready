"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted values may contain commas, and the first
occurrence of a repeated directive wins (RFC 9111 §4.2.1).  Delta-seconds
values that are negative, non-integer or empty never raise: the directive is
dropped and its name is recorded in ``CacheControl.invalid``.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 §4.2.1 and
§4.2.3.  ``decide`` combines them into one of four deterministic actions:

- ``bypass``: the response must not be stored or served from cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the cache must contact the origin before reuse;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while the cache
  revalidates in the background;
- ``store_fresh``: the response is fresh and may be served as is.

Only the Python standard library is used.
"""

from __future__ import annotations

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
    "current_age",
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

# RFC 9111 §1.2.2: delta-seconds too large to represent are capped here.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "immutable", "private", "public"})


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed.

    Only ``1*DIGIT`` is accepted (optionally wrapped in double quotes), so
    ``-1``, ``1.5``, ``+3`` and ``""`` are all rejected.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives relevant to freshness decisions."""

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
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored.  Malformed delta-seconds directives are
    left unset and listed in ``invalid`` instead of raising.
    """
    if not header:
        return CacheControl()
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    seen: set[str] = set()
    invalid: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if sep else None
            if seconds is None:
                invalid.add(name)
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
    )


def _coerce(cache_control: CacheControl | str | None) -> CacheControl:
    if isinstance(cache_control, CacheControl):
        return cache_control
    return parse_cache_control(cache_control)


def freshness_lifetime(
    response: CacheControl | str | None,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 §4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without either, ``expires - date`` is used when
    both timestamps are given.  A malformed directive that would have
    applied makes the response stale (lifetime ``0``), as §4.2.1 advises.
    No heuristic freshness is applied.
    """
    cc = _coerce(response)
    candidates = (("s-maxage", cc.s_maxage),) if shared else ()
    candidates += (("max-age", cc.max_age),)
    for name, value in candidates:
        if name in cc.invalid:
            return 0
        if value is not None:
            return value
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | None = None,
) -> int:
    """Return the current age of a stored response (RFC 9111 §4.2.3).

    ``age`` is the raw ``Age`` header; a malformed value is treated as absent.
    A missing ``date`` contributes no apparent age.
    """
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


@dataclass(frozen=True)
class CacheDecision:
    """The chosen cache action together with the values that produced it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def decide(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    shared: bool,
    age: int,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose the cache action for ``response`` given the request directives.

    Rules are checked in a fixed order so the outcome is deterministic:
    ``no-store`` always wins, then ``private`` in shared caches, then
    ``no-cache`` and request ``max-age``, then freshness and finally the
    ``stale-while-revalidate`` window.  A fresh ``immutable`` response is
    served without revalidation even if the request carries ``no-cache``
    (RFC 8246).  In a shared cache ``s-maxage`` implies ``proxy-revalidate``,
    so stale responses are never served without revalidation there.
    """
    req = _coerce(request)
    res = _coerce(response)
    lifetime = freshness_lifetime(res, shared=shared, date=date, expires=expires)
    age = max(0, age)
    fresh = lifetime > age

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store or res.no_store:
        return result(BYPASS, "no-store directive present")
    if shared and res.private:
        return result(BYPASS, "private response in a shared cache")
    if res.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    if req.no_cache and not (res.immutable and fresh):
        return result(REVALIDATE, "request no-cache requires revalidation")
    if "max-age" in req.invalid:
        return result(REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    proxy_revalidate = shared and res.s_maxage is not None
    window = res.stale_while_revalidate
    if window is not None and not proxy_revalidate and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
