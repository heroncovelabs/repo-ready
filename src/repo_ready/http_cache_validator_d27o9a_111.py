"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
(one string, or a list of header lines) into a :class:`CacheControl`.
Directive names are matched case-insensitively.

Delta-seconds values (``max-age``, ``s-maxage``, ``stale-while-revalidate``,
``min-fresh``, ``max-stale`` and the ``Age`` header) must consist only of the
digits ``0``-``9``, optionally wrapped in double quotes.  Anything else
(missing, negative, non-integer, empty) is malformed: the value is discarded
and the directive name is recorded in ``CacheControl.malformed``.  Values
above ``2**31`` are clamped to ``2**31`` (RFC 9111 section 1.2.2).

``evaluate_cache_action`` combines the parsed directives with the current age
to pick one of four deterministic actions:

* ``store_fresh``  - the response is fresh; store it and serve it directly.
* ``serve_stale``  - the response is stale but within its
  ``stale-while-revalidate`` window; serve it while revalidating.
* ``revalidate``   - the cached copy must be validated with the origin.
* ``bypass``       - the response must not be stored or served from cache.

Freshness rules (section 4.2.1): in a shared cache ``s-maxage`` overrides
``max-age``; a private cache ignores ``s-maxage``.  A malformed ``s-maxage``
in a shared cache yields a lifetime of 0 (stale), it does not fall back to
``max-age``.  A malformed ``max-age`` also yields a lifetime of 0.

Only the standard library is used.
"""

from __future__ import annotations

import email.utils
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "MAX_DELTA_SECONDS",
    "compute_current_age",
    "evaluate_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
    "parse_http_date",
]

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_SERVE_STALE = "serve_stale"
ACTION_REVALIDATE = "revalidate"
ACTION_BYPASS = "bypass"

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "min-fresh", "max-stale"}
)
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "private", "public", "immutable", "must-revalidate",
     "proxy-revalidate", "only-if-cached", "no-transform", "must-understand"}
)

HeaderValue = Union[str, Iterable[str], None]
Headers = Mapping[str, HeaderValue]


def parse_delta_seconds(raw: str | None) -> tuple[int | None, bool]:
    """Parse a delta-seconds value.

    Returns ``(value, ok)``.  ``ok`` is False for a malformed value, in which
    case ``value`` is None.  Surrounding whitespace and one pair of double
    quotes are allowed; the digits must be ASCII ``0``-``9`` only.
    """
    if raw is None:
        return None, False
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or any(ch not in "0123456789" for ch in text):
        return None, False
    if len(text) > 10:
        return MAX_DELTA_SECONDS, True
    return min(int(text), MAX_DELTA_SECONDS), True


def _split_directives(text: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for ch in text:
        if in_quotes:
            current.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == '"':
            in_quotes = True
            current.append(ch)
        elif ch == ",":
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


def _join_header(value: HeaderValue) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return ",".join(str(v) for v in value)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` holds the names of delta-seconds directives whose values
    were rejected; their numeric fields are None.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    min_fresh: int | None = None
    max_stale: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    only_if_cached: bool = False
    unknown: tuple[str, ...] = ()
    malformed: frozenset[str] = field(default_factory=frozenset)


def parse_cache_control(header: HeaderValue) -> CacheControl:
    """Parse a ``Cache-Control`` header value (or list of header lines).

    Never raises on bad input.  Directive names are case-insensitive.  A
    delta-seconds directive without a value, or with an invalid value, is
    recorded in ``malformed``.  If a delta-seconds directive appears more than
    once with different values, it is also treated as malformed.
    """
    text = _join_header(header)
    values: dict[str, list[tuple[int | None, bool]]] = {}
    flags: set[str] = set()
    unknown: list[str] = []
    malformed: set[str] = set()

    for token in _split_directives(text):
        name, sep, raw_value = token.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            if not sep:
                values.setdefault(name, []).append((None, False))
            else:
                parsed, ok = parse_delta_seconds(raw_value)
                values.setdefault(name, []).append((parsed, ok))
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        else:
            unknown.append(name)

    resolved: dict[str, int | None] = {}
    for name, entries in values.items():
        distinct = {v for v, ok in entries if ok}
        if not all(ok for _, ok in entries) or len(distinct) != 1:
            malformed.add(name)
            resolved[name] = None
        else:
            resolved[name] = next(iter(distinct))

    return CacheControl(
        max_age=resolved.get("max-age"),
        s_maxage=resolved.get("s-maxage"),
        stale_while_revalidate=resolved.get("stale-while-revalidate"),
        min_fresh=resolved.get("min-fresh"),
        max_stale=resolved.get("max-stale"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        only_if_cached="only-if-cached" in flags,
        unknown=tuple(unknown),
        malformed=frozenset(malformed),
    )


def parse_http_date(value: str | None) -> float | None:
    """Return the epoch seconds of an HTTP date, or None if it is unusable."""
    if not value:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds for a response with directives ``cc``."""
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed or cc.max_age is None:
        return 0
    return cc.max_age


def compute_current_age(
    *,
    age_header: str | None,
    date_epoch: float | None,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Current age per RFC 9111 section 4.2.3.

    A malformed or missing ``Age`` header contributes 0.  A missing or
    unusable ``Date`` is replaced by ``response_time``.  Negative elapsed
    times are clamped to 0.
    """
    if date_epoch is None:
        date_epoch = response_time
    age_value, ok = parse_delta_seconds(age_header)
    if not ok or age_value is None:
        age_value = 0
    apparent_age = max(0.0, response_time - date_epoch)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`evaluate_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def evaluate_cache_action(
    *,
    response_cache_control: HeaderValue,
    request_cache_control: HeaderValue = None,
    shared: bool,
    response_date: str | None = None,
    age_header: str | None = None,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache does with a stored response.

    ``shared`` selects shared-cache rules (``s-maxage`` applies, ``private``
    responses are not stored).  Times are epoch seconds.  The result is fully
    determined by the inputs.
    """
    resp = parse_cache_control(response_cache_control)
    req = parse_cache_control(request_cache_control)
    date_epoch = parse_http_date(response_date)
    age = compute_current_age(
        age_header=age_header,
        date_epoch=date_epoch,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )
    lifetime = freshness_lifetime(resp, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if resp.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and resp.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if resp.no_cache or req.no_cache:
        return result(ACTION_REVALIDATE, "no-cache")

    fresh = age < lifetime
    if fresh and req.max_age is not None and age > req.max_age:
        fresh = False
    if fresh and req.min_fresh is not None and lifetime - age < req.min_fresh:
        fresh = False
    if fresh:
        return result(ACTION_STORE_FRESH, "within freshness lifetime")

    swr = resp.stale_while_revalidate or 0
    stale_by = age - lifetime
    if (
        req.max_age is None
        and not resp.must_revalidate
        and not resp.proxy_revalidate
        and swr > 0
        and stale_by < swr
    ):
        return result(ACTION_SERVE_STALE, "within stale-while-revalidate window")
    return result(ACTION_REVALIDATE, "stale")
