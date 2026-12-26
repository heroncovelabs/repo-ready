"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

The module is pure standard library and never raises on bad header input:
malformed directives are recorded in :attr:`CacheControl.malformed` and then
treated conservatively as described below.

Parsing (:func:`parse_cache_control`)
    Directive names are matched case-insensitively.  Delta-second values
    (``max-age``, ``s-maxage``, ``stale-while-revalidate``, ``stale-if-error``)
    must consist only of the digits 0-9, optionally wrapped in double quotes.
    A missing, empty, negative or otherwise non-integer value is malformed.
    Values above ``2**31`` are clamped to ``2**31`` (RFC 9111, 1.2.2).  If the
    same age directive appears several times with different values it is
    malformed as well.

Freshness (:func:`freshness_lifetime`)
    For a private cache ``s-maxage`` is ignored, malformed or not.  For a
    shared cache a valid ``s-maxage`` wins over ``max-age``; a *malformed*
    ``s-maxage`` yields a lifetime of 0 (stale) and never falls back to
    ``max-age``.  A malformed ``max-age`` also yields 0.  Without any usable
    directive, ``Expires - Date`` is used when both are supplied, else 0.

Decisions (:func:`decide_cache_action`)
    Returns one of ``store_fresh``, ``revalidate``, ``serve_stale`` or
    ``bypass``.  Precedence: ``no-store`` (request or response) and, for
    shared caches, ``private`` always win and force ``bypass``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "MAX_DELTA_SECONDS",
    "compute_current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "no-transform",
        "must-revalidate",
        "proxy-revalidate",
        "public",
        "private",
        "immutable",
        "only-if-cached",
    }
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``max_age``, ``s_maxage``, ``stale_while_revalidate`` and ``stale_if_error``
    are ``None`` when absent or malformed; malformed names are listed in
    ``malformed``.  Boolean flags are ``True`` when present.  ``private`` is set
    for ``private`` with or without a field list, and ``no_cache`` likewise
    for ``no-cache`` (field lists are treated conservatively as whole-response).
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    stale_if_error: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    public: bool = False
    private: bool = False
    immutable: bool = False
    only_if_cached: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)
    unknown: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return a delta-seconds value, or ``None`` if the value is malformed.

    Accepts only ASCII digits, optionally surrounded by optional whitespace and
    double quotes.  The result is clamped to :data:`MAX_DELTA_SECONDS`.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not all("0" <= ch <= "9" for ch in text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[tuple[str, Optional[str]]]:
    """Split a Cache-Control value on commas that are outside quoted strings."""
    items: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == ",":
            items.append("".join(buf))
            buf = []
        else:
            if ch == '"':
                in_quotes = True
            buf.append(ch)
    items.append("".join(buf))

    result: list[tuple[str, Optional[str]]] = []
    for item in items:
        item = item.strip()
        if not item:
            continue
        name, sep, raw_value = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if not sep:
            result.append((name, None))
            continue
        value = raw_value.strip()
        result.append((name, value))
    return result


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value (``None`` or ``""`` means no directives).

    Multiple header lines should be joined with ``", "`` before calling.
    Never raises on malformed input.
    """
    if not header:
        return CacheControl()

    values: dict[str, Optional[int]] = {}
    flags: set[str] = set()
    malformed: set[str] = set()
    unknown: set[str] = set()

    for name, raw in _split_directives(header):
        if name in _DELTA_DIRECTIVES:
            parsed = parse_delta_seconds(raw)
            if parsed is None:
                malformed.add(name)
                continue
            if name in values and values[name] != parsed:
                malformed.add(name)
                continue
            values[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. private="Set-Cookie") are not parsed;
            # the directive is applied to the whole response.
            flags.add(name)
        else:
            unknown.add(name)

    # A duplicate that conflicted was marked malformed after being stored once.
    for name in malformed:
        values.pop(name, None)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        stale_if_error=values.get("stale-if-error"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        no_transform="no-transform" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        public="public" in flags,
        private="private" in flags,
        immutable="immutable" in flags,
        only_if_cached="only-if-cached" in flags,
        malformed=frozenset(malformed),
        unknown=frozenset(unknown),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: Optional[float] = None,
    expires: Optional[float] = None,
) -> int:
    """Return the freshness lifetime in whole seconds for a response.

    ``date`` and ``expires`` are epoch seconds already parsed by the caller and
    are only used when no ``max-age``/``s-maxage`` applies.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def compute_current_age(
    *,
    now: float,
    response_time: float,
    request_time: float,
    date: Optional[float] = None,
    age_value: Optional[str] = None,
) -> float:
    """Compute the current age of a stored response (RFC 9111, 4.2.3).

    ``age_value`` is the raw ``Age`` header; a malformed value is ignored (0).
    When ``date`` is ``None`` the apparent age is taken as 0.
    """
    age = parse_delta_seconds(age_value) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_age_value = age + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    current_age: float,
    date: Optional[float] = None,
    expires: Optional[float] = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response.

    ``shared`` selects shared-cache rules (``s-maxage``, ``private`` bypass,
    ``proxy-revalidate``).  The returned lifetime is informational.
    """
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, current_age)

    if request.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if response.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and response.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if request.no_cache:
        return result(ACTION_REVALIDATE, "request no-cache")
    if "max-age" in request.malformed:
        return result(ACTION_REVALIDATE, "malformed request max-age")
    if request.max_age is not None and current_age > request.max_age:
        return result(ACTION_REVALIDATE, "current age exceeds request max-age")
    if response.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")

    if current_age < lifetime:
        return result(ACTION_STORE_FRESH, "fresh")

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result(ACTION_REVALIDATE, "stale and must-revalidate")

    staleness = current_age - lifetime
    swr = response.stale_while_revalidate or 0
    if swr > 0 and staleness <= swr:
        return result(ACTION_SERVE_STALE, "within stale-while-revalidate window")
    return result(ACTION_REVALIDATE, "stale")
