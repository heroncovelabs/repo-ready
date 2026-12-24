"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value (request or
response) into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted arguments are accepted, and the first occurrence
of a repeated directive wins (RFC 9111 §4.2.1).  Delta-seconds arguments that
are negative, non-integer or missing are never raised as errors: the
directive is recorded in :attr:`CacheControl.invalid` and treated as absent,
which for ``max-age``/``s-maxage`` makes the response stale (RFC 9111 §4.2.1).

``freshness_lifetime`` and ``current_age`` implement RFC 9111 §4.2.1 and
§4.2.3, and ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response offered to a shared cache;
- ``revalidate``: ``no-cache``, a stale response that may not be served, or a
  fresh response the request's ``max-age``/``min-fresh`` rejects;
- ``store_fresh``: the stored response is fresh and may be reused as is;
- ``serve_stale``: the response is stale but ``stale-while-revalidate`` or the
  request's ``max-stale`` allows serving it, and no ``must-revalidate``,
  ``proxy-revalidate`` or ``s-maxage`` (shared caches) forbids it (§4.2.4).

Qualified ``no-cache="field"`` and ``private="field"`` forms are treated like
their unqualified forms, which is the conservative reading.  Only the Python
standard library is used.
"""

from __future__ import annotations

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
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 §1.2.2: larger delta-seconds values are clamped to 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "private",
        "public",
        "immutable",
        "must-revalidate",
        "proxy-revalidate",
    }
)


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed.

    Accepts ``int`` or a string of ASCII digits (optionally double-quoted);
    values above :data:`MAX_DELTA_SECONDS` are clamped to it.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``max_stale`` is ``MAX_DELTA_SECONDS`` when the request sends a bare
    ``max-stale`` (any staleness accepted).  ``invalid`` lists, in header
    order, directives whose argument was malformed and therefore ignored.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored; malformed delta-seconds arguments are
    reported in ``invalid`` instead of raising.
    """
    if not header:
        return CacheControl()
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    seen: set[str] = set()
    invalid: list[str] = []
    for token in _split_directives(header):
        name, sep, raw = token.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _FLAG_DIRECTIVES:
            flags.add(name)
        elif name in _DELTA_DIRECTIVES:
            if name == "max-stale" and not sep:
                deltas[name] = MAX_DELTA_SECONDS
                continue
            seconds = parse_delta_seconds(raw)
            if seconds is None:
                invalid.append(name)
            else:
                deltas[name] = seconds
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        max_stale=deltas.get("max-stale"),
        min_fresh=deltas.get("min-fresh"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 §4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``.  Missing or invalid
    freshness information yields ``0``, i.e. the response is stale.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: object = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 §4.2.3).

    Times are seconds since the epoch.  A malformed ``Age`` header value is
    ignored rather than raising.
    """
    age_value = parse_delta_seconds(age_header) if age_header is not None else None
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` with the figures that produced it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _stale_allowance(
    response: CacheControl, request: CacheControl, *, shared: bool
) -> int:
    """Return how many seconds past expiry the response may still be served."""
    if response.must_revalidate:
        return 0
    if shared and (response.proxy_revalidate or response.s_maxage is not None):
        return 0
    return max(response.stale_while_revalidate or 0, request.max_stale or 0)


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache handles a stored response of the given ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    # RFC 8246: an immutable response is not revalidated while fresh, even
    # when the request asks for it (e.g. a browser reload).
    if fresh and response.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if fresh:
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "response is older than request max-age")
        if request.min_fresh is not None and lifetime - age < request.min_fresh:
            return result(REVALIDATE, "response does not satisfy request min-fresh")
        return result(STORE_FRESH, "response is fresh")

    allowance = _stale_allowance(response, request, shared=shared)
    if allowance and age - lifetime <= allowance:
        return result(SERVE_STALE, "stale response may be served while revalidating")
    return result(REVALIDATE, "response is stale")
