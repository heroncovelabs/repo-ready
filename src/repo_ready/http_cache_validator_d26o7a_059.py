"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, quoted-string arguments are unquoted, and repeated
delta-seconds directives are treated as invalid (RFC 9111, 4.2.1).

Delta-seconds values must be made only of the ASCII digits ``0``-``9``, which
may be wrapped in double quotes.  Anything missing, negative, signed, fractional
or otherwise non-numeric is *malformed*: the directive is recorded in
``CacheControl.malformed`` and the response is treated as stale.  Values above
``2**31`` are clamped to ``2**31`` (RFC 9111, 1.2.2).

``freshness_lifetime``, ``current_age`` and ``decide_cache_action`` implement
the freshness model of RFC 9111 section 4.2 with the ``stale-while-revalidate``
extension of RFC 5861.  Shared caches honour ``s-maxage`` and refuse to store
``private`` responses; private caches ignore ``s-maxage``.  A malformed
``s-maxage`` in a shared cache yields a lifetime of 0 and never falls back to
``max-age``.  Times are epoch seconds (``int`` or ``float``), so every result is
deterministic.  Only the standard library is used.
"""

from __future__ import annotations

import email.utils
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = [
    "ACTIONS",
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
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
ACTIONS = (ACTION_STORE_FRESH, ACTION_REVALIDATE, ACTION_SERVE_STALE, ACTION_BYPASS)

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_OWS = " \t"

# Directives whose argument is a delta-seconds value.
_DELTA_DIRECTIVES = (
    "max-age",
    "s-maxage",
    "stale-while-revalidate",
    "min-fresh",
    "max-stale",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` lists the names of delta-seconds directives whose value was
    missing, invalid or repeated.  For those names the matching integer field is
    ``None``.
    """

    no_store: bool = False
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    only_if_cached: bool = False
    no_transform: bool = False
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    max_stale: Optional[int] = None
    min_fresh: Optional[int] = None
    malformed: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`.

    ``action`` is one of :data:`ACTIONS`; ``reason`` is a short fixed label
    explaining the choice.  ``freshness_lifetime`` and ``current_age`` are the
    values used to reach it, in whole seconds.
    """

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return re.sub(r"\\(.)", r"\1", raw[1:-1])
    return raw


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return the clamped integer for a delta-seconds value, or ``None``.

    ``None`` means the value is missing or malformed.  Only ASCII digits are
    accepted, optionally wrapped in double quotes.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        return None
    value = _unquote(raw)
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_elements(value: str) -> list[str]:
    """Split on commas that are outside quoted strings; drop empty items."""
    parts: list[str] = []
    buf: list[str] = []
    in_quote = False
    escaped = False
    for ch in value:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quote and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            in_quote = not in_quote
            buf.append(ch)
        elif ch == "," and not in_quote:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip(_OWS) for p in parts if p.strip(_OWS)]


def _field_names(arg: Optional[str]) -> tuple[str, ...]:
    if not arg:
        return ()
    names = [n.strip(_OWS).lower() for n in _unquote(arg).split(",")]
    return tuple(n for n in names if n)


def parse_cache_control(value: Any) -> CacheControl:
    """Parse a ``Cache-Control`` header value (or several values joined).

    ``value`` may be ``None``, a string, or an iterable of strings.  Unknown
    directives are ignored.  Parsing never raises on bad input.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        if isinstance(value, Iterable):
            value = ", ".join(str(item) for item in value)
        else:
            value = str(value)

    occurrences: dict[str, list[Optional[str]]] = {}
    for element in _split_elements(value):
        name, has_arg, raw_arg = element.partition("=")
        name = name.strip(_OWS).lower()
        if not name:
            continue
        occurrences.setdefault(name, []).append(raw_arg if has_arg else None)

    def first(name: str) -> Optional[str]:
        args = occurrences.get(name)
        return args[0] if args else None

    malformed: set[str] = set()
    delta: dict[str, Optional[int]] = {}
    for name in _DELTA_DIRECTIVES:
        if name not in occurrences:
            continue
        args = occurrences[name]
        if name == "max-stale" and args == [None]:
            # A bare max-stale means the client accepts any staleness.
            delta[name] = MAX_DELTA_SECONDS
            continue
        if len(args) != 1:
            # RFC 9111 4.2.1: more than one value makes the directive invalid.
            malformed.add(name)
            delta[name] = None
            continue
        parsed = parse_delta_seconds(args[0])
        if parsed is None:
            malformed.add(name)
        delta[name] = parsed

    return CacheControl(
        no_store="no-store" in occurrences,
        no_cache="no-cache" in occurrences,
        no_cache_fields=_field_names(first("no-cache")),
        private="private" in occurrences,
        private_fields=_field_names(first("private")),
        public="public" in occurrences,
        must_revalidate="must-revalidate" in occurrences,
        proxy_revalidate="proxy-revalidate" in occurrences,
        immutable="immutable" in occurrences,
        only_if_cached="only-if-cached" in occurrences,
        no_transform="no-transform" in occurrences,
        max_age=delta.get("max-age"),
        s_maxage=delta.get("s-maxage"),
        stale_while_revalidate=delta.get("stale-while-revalidate"),
        max_stale=delta.get("max-stale"),
        min_fresh=delta.get("min-fresh"),
        malformed=frozenset(malformed),
    )


def _normalize_headers(headers: Optional[Mapping[str, Any]]) -> dict[str, str]:
    """Return a lower-cased copy of ``headers`` with list values joined."""
    result: dict[str, str] = {}
    if not headers:
        return result
    for key, value in headers.items():
        if value is None:
            continue
        if not isinstance(value, str):
            if isinstance(value, Iterable):
                value = ", ".join(str(item) for item in value)
            else:
                value = str(value)
        name = str(key).strip().lower()
        result[name] = f"{result[name]}, {value}" if name in result else value
    return result


def _parse_http_date(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    try:
        parsed = email.utils.parsedate_tz(raw)
        if parsed is None:
            return None
        return int(email.utils.mktime_tz(parsed))
    except (TypeError, ValueError, OverflowError):
        return None


def _clamp_seconds(seconds: float) -> int:
    return int(min(max(math.floor(seconds), 0), MAX_DELTA_SECONDS))


def freshness_lifetime(
    headers: Mapping[str, Any],
    *,
    shared: bool,
    response_time: Optional[float] = None,
) -> int:
    """Return the freshness lifetime of a response in whole seconds.

    Precedence (RFC 9111, 4.2.1): ``s-maxage`` (shared caches only), then
    ``max-age``, then ``Expires`` minus ``Date``.  Any malformed freshness
    directive yields 0, so the response is stale.  ``Date`` defaults to
    ``response_time`` when it is missing or invalid.
    """
    normalized = _normalize_headers(headers)
    cc = parse_cache_control(normalized.get("cache-control"))

    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age

    expires = _parse_http_date(normalized.get("expires"))
    if expires is None:
        return 0
    date = _parse_http_date(normalized.get("date"))
    if date is None:
        if response_time is None:
            return 0
        date = response_time
    return _clamp_seconds(expires - date)


def current_age(
    headers: Mapping[str, Any],
    *,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age of a stored response in whole seconds (RFC 9111, 4.2.3).

    A malformed ``Age`` header is treated as the maximum age, which makes the
    response stale.
    """
    normalized = _normalize_headers(headers)
    date = _parse_http_date(normalized.get("date"))
    if date is None:
        date = response_time
    apparent_age = max(0.0, response_time - date)

    raw_age = normalized.get("age")
    if raw_age is None:
        age_value = 0.0
    else:
        parsed_age = parse_delta_seconds(raw_age)
        age_value = float(MAX_DELTA_SECONDS if parsed_age is None else parsed_age)

    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(math.floor(corrected_initial_age + resident_time))


def decide_cache_action(
    *,
    request_headers: Mapping[str, Any],
    response_headers: Mapping[str, Any],
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache should do with a stored response for a request.

    Checks run in this order:

    1. ``no-store`` on the request or response: ``bypass``.
    2. ``private`` response in a shared cache: ``bypass``.
    3. ``no-cache`` on the response or request, or a request ``max-age``
       smaller than the current age: ``revalidate``.
    4. Fresh response (age below lifetime): ``store_fresh``, unless the request
       ``min-fresh`` is not met, which gives ``revalidate``.
    5. Stale response: ``revalidate`` if ``must-revalidate`` (or
       ``proxy-revalidate`` in a shared cache) applies.  Otherwise
       ``serve_stale`` when the request ``max-stale`` allows it or the
       staleness is below ``stale-while-revalidate``.  Otherwise ``revalidate``.
    """
    req_headers = _normalize_headers(request_headers)
    res_headers = _normalize_headers(response_headers)
    req = parse_cache_control(req_headers.get("cache-control"))
    res = parse_cache_control(res_headers.get("cache-control"))

    lifetime = freshness_lifetime(res_headers, shared=shared, response_time=response_time)
    age = current_age(
        res_headers,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    def done(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if req.no_store:
        return done(ACTION_BYPASS, "request no-store")
    if res.no_store:
        return done(ACTION_BYPASS, "response no-store")
    if shared and res.private:
        return done(ACTION_BYPASS, "private response in shared cache")

    if res.no_cache:
        return done(ACTION_REVALIDATE, "response no-cache")
    if req.no_cache:
        return done(ACTION_REVALIDATE, "request no-cache")
    if req.max_age is not None and age > req.max_age:
        return done(ACTION_REVALIDATE, "request max-age exceeded")

    if age < lifetime:
        if req.min_fresh is not None and lifetime - age < req.min_fresh:
            return done(ACTION_REVALIDATE, "request min-fresh not met")
        return done(ACTION_STORE_FRESH, "fresh")

    if res.must_revalidate or (shared and res.proxy_revalidate):
        return done(ACTION_REVALIDATE, "must-revalidate")
    staleness = age - lifetime
    if req.max_stale is not None and staleness <= req.max_stale:
        return done(ACTION_SERVE_STALE, "request max-stale allows staleness")
    if res.stale_while_revalidate is not None and staleness < res.stale_while_revalidate:
        return done(ACTION_SERVE_STALE, "stale-while-revalidate window")
    return done(ACTION_REVALIDATE, "stale")
