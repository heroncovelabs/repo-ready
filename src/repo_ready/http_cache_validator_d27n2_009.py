"""RFC 9111 Cache-Control parsing and freshness / revalidation decisions.

The module is pure: callers pass header values and timestamps (seconds since
the epoch) and receive a :class:`CacheDecision`. Nothing touches the network
or a clock unless the caller omits explicit times.

Malformed delta-seconds (missing, negative, or containing anything other than
ASCII digits, optionally quoted) never raise. They are treated conservatively:

* a malformed ``max-age`` or ``s-maxage`` gives a freshness lifetime of 0,
* a malformed ``s-maxage`` in a shared cache does not fall back to ``max-age``,
* a private cache ignores ``s-maxage`` entirely, malformed or not,
* a malformed response ``Age`` header is treated as maximally old,
* a malformed request ``max-age`` forces revalidation,
* a malformed ``stale-while-revalidate`` is ignored (window of 0).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterable, Mapping, Optional, Union

__all__ = [
    "MAX_DELTA_SECONDS",
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "ParsedCacheControl",
    "CacheDecision",
    "parse_cache_control",
    "parse_delta_seconds",
    "compute_freshness_lifetime",
    "compute_current_age",
    "decide",
]

#: RFC 9111 section 1.2.2: delta-seconds above 2**31 count as 2**31.
MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DIGITS_RE = re.compile(r"[0-9]+")

HeaderValue = Union[str, Iterable[str], None]


def _join(value: HeaderValue) -> str:
    """Normalise a header value (single string, list of lines, or None)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return ", ".join(str(v) for v in value)


def _unquote(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        inner = raw[1:-1]
        # Resolve quoted-pair escapes (backslash-escaped characters).
        return re.sub(r"\\(.)", r"\1", inner)
    return raw


def _split_directives(text: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in text:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
            continue
        if ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


@dataclass(frozen=True)
class ParsedCacheControl:
    """Cache-Control directives keyed by lower-case name.

    A value of ``None`` means the directive was present without ``=value``.
    A conflicting duplicate is stored as ``""`` so that it parses as malformed.
    """

    directives: Mapping[str, Optional[str]] = field(default_factory=dict)

    def has(self, name: str) -> bool:
        return name.lower() in self.directives

    def get(self, name: str) -> Optional[str]:
        return self.directives.get(name.lower())

    @property
    def max_age(self) -> bool:
        return self.has("max-age")

    @property
    def s_maxage(self) -> bool:
        return self.has("s-maxage")

    @property
    def no_cache(self) -> bool:
        return self.has("no-cache")

    @property
    def no_store(self) -> bool:
        return self.has("no-store")

    @property
    def private(self) -> bool:
        return self.has("private")

    @property
    def public(self) -> bool:
        return self.has("public")

    @property
    def immutable(self) -> bool:
        return self.has("immutable")

    @property
    def stale_while_revalidate(self) -> bool:
        return self.has("stale-while-revalidate")


def parse_cache_control(value: HeaderValue) -> ParsedCacheControl:
    """Parse one or more Cache-Control header lines. Never raises."""
    directives: dict[str, Optional[str]] = {}
    for item in _split_directives(_join(value)):
        if "=" in item:
            name, _, raw = item.partition("=")
            name = name.strip().lower()
            arg: Optional[str] = _unquote(raw)
        else:
            name = item.strip().lower()
            arg = None
        if not name:
            continue
        if name in directives:
            if directives[name] != arg:
                # Conflicting duplicates: mark malformed rather than guess.
                directives[name] = ""
            continue
        directives[name] = arg
    return ParsedCacheControl(directives=directives)


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return the delta-seconds value, clamped to 2**31, or None if malformed."""
    if raw is None:
        return None
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _parse_http_date(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _header(headers: Optional[Mapping[str, HeaderValue]], name: str) -> HeaderValue:
    if not headers:
        return None
    lowered = name.lower()
    for key, val in headers.items():
        if key.lower() == lowered:
            return val
    return None


def compute_freshness_lifetime(
    response_headers: Optional[Mapping[str, HeaderValue]],
    *,
    shared: bool,
    response_time: Optional[float] = None,
) -> int:
    """Freshness lifetime in whole seconds (RFC 9111 section 4.2.1).

    Shared caches prefer a valid ``s-maxage``; a malformed ``s-maxage`` yields
    0 and never falls back to ``max-age``. Private caches ignore ``s-maxage``.
    Without ``max-age``/``s-maxage``, ``Expires`` minus ``Date`` is used when
    valid. No heuristic freshness is applied, so the default is 0.
    """
    cc = parse_cache_control(_header(response_headers, "Cache-Control"))

    if shared and cc.s_maxage:
        return parse_delta_seconds(cc.get("s-maxage")) or 0
    if cc.max_age:
        return parse_delta_seconds(cc.get("max-age")) or 0

    expires_raw = _header(response_headers, "Expires")
    if expires_raw is None:
        return 0
    expires = _parse_http_date(_join(expires_raw))
    if expires is None:
        return 0  # invalid Expires means "already expired" (RFC 9111 5.3)
    date = _parse_http_date(_join(_header(response_headers, "Date")))
    if date is None:
        date = response_time if response_time is not None else time.time()
    return max(0, int(expires - date))


def compute_current_age(
    response_headers: Optional[Mapping[str, HeaderValue]],
    *,
    response_time: float,
    now: Optional[float] = None,
    request_time: Optional[float] = None,
) -> int:
    """Current age in whole seconds (RFC 9111 section 4.2.3)."""
    if now is None:
        now = time.time()
    if request_time is None:
        request_time = response_time

    date = _parse_http_date(_join(_header(response_headers, "Date")))
    if date is None:
        date = response_time  # RFC 9111 4.2.3: assume Date equals arrival

    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)

    age_raw = _header(response_headers, "Age")
    if age_raw is None:
        age_value = 0
    else:
        parsed_age = parse_delta_seconds(_join(age_raw))
        # A malformed Age is treated as maximally old so the response is stale.
        age_value = MAX_DELTA_SECONDS if parsed_age is None else parsed_age

    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    storable: bool
    reason: str


def decide(
    request_headers: Optional[Mapping[str, HeaderValue]],
    response_headers: Optional[Mapping[str, HeaderValue]],
    *,
    shared: bool,
    response_time: float,
    now: Optional[float] = None,
    request_time: Optional[float] = None,
) -> CacheDecision:
    """Choose one cache action for a stored or incoming response.

    Actions:
      * ``bypass``: do not store or serve from the cache.
      * ``store_fresh``: response is fresh; store it and serve it.
      * ``serve_stale``: response is stale but inside its
        stale-while-revalidate window; serve it and revalidate in background.
      * ``revalidate``: must revalidate with the origin before use.
    """
    req_cc = parse_cache_control(_header(request_headers, "Cache-Control"))
    resp_cc = parse_cache_control(_header(response_headers, "Cache-Control"))

    lifetime = compute_freshness_lifetime(
        response_headers, shared=shared, response_time=response_time
    )
    age = compute_current_age(
        response_headers,
        response_time=response_time,
        now=now,
        request_time=request_time,
    )

    def done(action: str, storable: bool, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, storable, reason)

    if resp_cc.no_store:
        return done(ACTION_BYPASS, False, "response no-store")
    if req_cc.no_store:
        return done(ACTION_BYPASS, False, "request no-store")
    if shared and resp_cc.private:
        return done(ACTION_BYPASS, False, "private response in shared cache")

    if resp_cc.no_cache:
        return done(ACTION_REVALIDATE, True, "response no-cache")
    if req_cc.no_cache:
        return done(ACTION_REVALIDATE, True, "request no-cache")

    if req_cc.max_age:
        req_max = parse_delta_seconds(req_cc.get("max-age"))
        if req_max is None:
            return done(ACTION_REVALIDATE, True, "malformed request max-age")
        if age > req_max:
            return done(ACTION_REVALIDATE, True, "older than request max-age")

    if age < lifetime:
        return done(ACTION_STORE_FRESH, True, "fresh")

    swr = 0
    if resp_cc.stale_while_revalidate:
        swr = parse_delta_seconds(resp_cc.get("stale-while-revalidate")) or 0
    if swr and (age - lifetime) < swr:
        return done(ACTION_SERVE_STALE, True, "stale within stale-while-revalidate")
    return done(ACTION_REVALIDATE, True, "stale")
